"""Local browser tool for source-video event timeline annotation (87 clean dev sources).

Run with:
  .venv/bin/python -m script.streaming_data.timeline_annotator --port 8767
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from script.checks.output_guard import assert_safe_output_path
from script.data_split.exclusions import assert_training_ids_allowed, load_dev_exclusions

from .derive_labels import derive_streaming_target
from .init_timeline import build_timeline
from .extract_prefix import sample_causal_prefix
from .review import (
    AUX_MIGRATION_FIELDS,
    OVERRIDABLE_SOURCE_FIELDS,
    backfill_aux_fields,
    check_review,
    normalize_anomaly_records,
    records_from_spans,
    window_hidden,
)
from .timeline import merge_spans

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_TIMELINE_PATH = REPO_ROOT / "audits/phase1-timeline/dev-timeline-v2.json"
HTML_PATH = HERE / "timeline_annotator.html"


def _resolve_media_root(explicit_root: Path | None = None) -> Path:
    """Locate the directory containing data/roi/videos and data/videos (supports git worktrees)."""
    if explicit_root is not None:
        return Path(explicit_root).resolve()
    if (REPO_ROOT / "data/roi/videos").is_dir():
        return REPO_ROOT
    try:
        common = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = (REPO_ROOT / common_path).resolve()
        candidate = common_path.parent
        if (candidate / "data/roi/videos").is_dir():
            return candidate
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO_ROOT


def _priority_group(entry: dict) -> tuple[int, str]:
    flags = set(entry.get("audit_flags") or ())
    role = (entry.get("fold_assignment") or {}).get("fold_0", "")
    if entry.get("source_video_anomaly_unlocalized") or "pending_source_relabel" in flags:
        return 0, "unlocalized_anomaly"
    if entry.get("has_unclamped") is True and entry.get("unclamped_start_sec") is None:
        return 1, "unclamped_pending"
    if entry.get("is_composite") and not entry.get("delamination_reviewed"):
        return 2, "delamination_pending"
    if role == "val":
        return 3, "fold0_val"
    if flags or entry.get("source_video_anomaly_unknown"):
        return 4, "fold0_train_yellow"
    return 5, "fold0_train_green"


class AnomalyRecordPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start: float
    end: float
    type: Literal[
        "severe_occlusion",
        "upper_grip_hidden",
        "lower_grip_hidden",
        "blur_low_res",
        "frame_jump",
        "camera_shift",
        "other",
    ]
    severe: bool = False


class TimelineUpdatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source_state: Literal["未断裂", "发生断裂", "无法判断"] | None = None
    authoritative_mode: Literal["韧性断裂", "脆性断裂", "半脆半韧断裂", "无法判断"] | None = None
    authoritative_site: Literal["标距内", "标距外非根部", "夹持根部", "无法判断"] | None = None
    t_frac_pre: float | None = None
    t_frac_post: float | None = None
    fracture_frame_pre: int | None = None
    fracture_frame_post: int | None = None
    fracture_range_lower_sec: float | None = None
    fracture_range_upper_sec: float | None = None
    boundary_reviewed: bool = False
    necking_status: Literal["pending", "has_necking", "no_visible_necking", "unjudgeable"] = "pending"
    necking_site: Literal["标距内", "标距外非根部", "夹持根部", "无法判断"] | None = None
    t_necking_start: float | None = None
    delamination_reviewed: bool = False
    anomaly_reviewed: bool = False
    anomaly_records: list[AnomalyRecordPayload] | None = None
    state_unjudgeable_spans: list[tuple[float, float]] = Field(default_factory=list)
    qa_updated_at: str | None = None
    delamination_start_sec: float | None = None
    has_delamination: bool | None = None
    has_unclamped: bool | None = None
    unclamped_start_sec: float | None = None
    has_explosive_fracture: bool | None = None
    video_anomaly_spans: list[tuple[float, float]] = Field(default_factory=list)
    qa_status: Literal["pending", "reviewed"] = "pending"
    qa_note: str = ""


class TimelineStore:
    """Thread-safe atomic JSON store exposing only the 87 clean development sources."""

    def __init__(self, timeline_path: Path, *, data_dir: Path = DATA_DIR, media_root: Path | None = None):
        self.data_dir = Path(data_dir).resolve()
        self.timeline_path = assert_safe_output_path(
            Path(timeline_path), forbidden_roots=(self.data_dir, DATA_DIR)
        )
        self.media_root = _resolve_media_root(media_root)
        self._lock = Lock()
        media = json.loads((self.data_dir / "sub_video/manifest.json").read_text(encoding="utf-8"))
        self._pts = {s["video_id"]: s["roi_media"]["timestamps"] for s in media["sources"]}
        self._hashes = {(s["video_id"], kind): s[kind + "_sha256"]
                        for s in media["sources"] for kind in ("roi", "source")}
        self._verified_media = {}
        self._original_source_meta: dict[str, dict] = {}
        self._doc: dict = self._load_or_initialize()
        self._digest = hashlib.sha256(self.timeline_path.read_bytes()).digest()
        self._allowed_ids: set[str] = self._compute_allowed_dev_ids()

    def _compute_allowed_dev_ids(self) -> set[str]:
        test_ids = set(
            json.loads((self.data_dir / "splits/three-fold/test.json").read_text(encoding="utf-8"))["video_ids"]
        )
        exclusions = load_dev_exclusions()
        allowed: set[str] = set()
        for src in self._doc.get("sources", ()):
            sid = src["source_id"]
            role = (src.get("fold_assignment") or {}).get("fold_0")
            if role not in ("train", "val"):
                continue
            if sid in test_ids or exclusions.is_excluded(source_id=sid):
                continue
            assert_training_ids_allowed(sid)
            allowed.add(sid)
        return allowed

    def _load_or_initialize(self) -> dict:
        path = self.timeline_path
        base = build_timeline(self.data_dir)
        initializing = not path.is_file()
        doc = base if initializing else json.loads(path.read_text(encoding="utf-8"))
        source_map = {s["source_id"]: s for s in doc["sources"]}
        if len(source_map) != len(doc["sources"]):
            raise ValueError("时间轴含重复源")
        with (self.data_dir / "annotation-table-full.csv").open(encoding="utf-8-sig") as file:
            csv_rows = {r["id"]: r for r in csv.DictReader(file)}
        entries = []
        for original in base["sources"]:
            if original["fold_assignment"]["fold_0"] not in ("train", "val"):
                continue
            sid = original["source_id"]
            self._original_source_meta[sid] = {
                **{k: original[k] for k in OVERRIDABLE_SOURCE_FIELDS},
                "fracture_range_lower_sec": original.get("fracture_range_lower_sec"),
                "fracture_range_upper_sec": original.get("fracture_range_upper_sec"),
            }
            s = source_map[sid]
            override_orig = (s.get("source_label_override") or {}).get("original") if isinstance(s.get("source_label_override"), dict) else None
            if any(s.get(k) != original[k] for k in ("fold_assignment", "material_type", "duration_sec")):
                raise ValueError(f"{sid} 时间轴与当前源表或划分不符")
            for k in OVERRIDABLE_SOURCE_FIELDS:
                if s.get(k) != original[k]:
                    if isinstance(override_orig, dict) and k in override_orig and override_orig[k] == original[k]:
                        continue
                    raise ValueError(f"{sid} 时间轴与当前源表或划分不符")
            if initializing:
                s.update(review_version=2, qa_status="pending", boundary_reviewed=False,
                         necking_status="pending", necking_site=None, delamination_reviewed=False,
                         anomaly_reviewed=False, state_unjudgeable_spans=[])
                if not s["is_composite"]:
                    s["has_delamination"] = False
            elif s.get("review_version") != 2:
                raise ValueError(f"{sid} 仅支持 v2 时间轴格式（review_version=2）")
            missing_aux = any(field not in s for field in AUX_MIGRATION_FIELDS)
            s = backfill_aux_fields(s, original)
            if (
                missing_aux
                and s.get("qa_status") == "reviewed"
                and s.get("has_unclamped") is True
                and s.get("unclamped_start_sec") is None
            ):
                s["qa_status"] = "pending"
            if s.get("qa_status") != "reviewed" and not s.get("anomaly_reviewed"):
                raw_spans = s.get("video_anomaly_spans") or ()
                if s.get("qa_updated_at") is None or any(b > original["duration_sec"] for _, b in raw_spans):
                    s["video_anomaly_spans"] = [list(span) for span in original["video_anomaly_spans"]]
                    s["video_anomaly_unknown_spans"] = [list(span) for span in original["video_anomaly_unknown_spans"]]
            s["requires_anomaly_span"] = original["source_video_anomaly_unlocalized"]
            if "anomaly_records" not in s or s["anomaly_records"] is None:
                s["anomaly_records"] = records_from_spans(
                    s.get("video_anomaly_spans", []),
                    s.get("state_unjudgeable_spans", []),
                )
            if s.get("qa_status") == "reviewed":
                check_review(s, pts=self._pts[sid])
            s.setdefault("qa_note", "")
            s.setdefault("qa_updated_at", None)
            s["historical_necking"] = csv_rows[sid]["现象_颈缩"]
            s["historical_unclamped"] = csv_rows[sid]["异常_未夹紧"]
            s["historical_explosive"] = csv_rows[sid]["异常_爆炸性断裂"]
            s["historical_video_anomaly"] = (csv_rows[sid].get("异常_视频异常") or "").strip()
            s["source_note"] = (csv_rows[sid].get("标注备注") or "").strip()
            entries.append(s)
        result = {"version": 2, "sources": entries}
        if not path.exists():
            self._write_atomic(result)
        return result

    def _write_atomic(self, doc: dict) -> None:
        self.timeline_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.timeline_path.parent) as staging:
            temp = Path(staging) / "timeline.json"
            temp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(self.timeline_path)

    def _get_allowed_entry(self, source_id: str) -> dict:
        if source_id not in self._allowed_ids:
            raise HTTPException(403, f"source_id {source_id!r} is not an editable clean development source")
        for src in self._doc["sources"]:
            if src["source_id"] == source_id:
                return src
        raise HTTPException(404, f"source_id {source_id!r} not found")

    def video_file(self, source_id: str, variant: str = "roi") -> Path:
        if source_id not in self._allowed_ids:
            raise HTTPException(403, f"video for {source_id!r} is forbidden (test/excluded/unknown)")
        if variant not in ("roi", "source"):
            raise HTTPException(400, "variant must be 'roi' or 'source'")
        rel = Path("data/roi/videos" if variant == "roi" else "data/videos") / f"{source_id}.mp4"
        target = (self.media_root / rel).resolve()
        expected_dir = (self.media_root / rel.parent).resolve()
        if target != expected_dir / rel.name or not target.is_file():
            raise HTTPException(404, f"video file missing: {target}")
        stat = target.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self._verified_media.get(target) != key:
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != self._hashes[source_id, variant]:
                raise HTTPException(409, f"{source_id} 的 {variant} 视频与清单不一致")
            self._verified_media[target] = key
        return target

    def list_sources(self) -> dict:
        with self._lock:
            items = []
            for src in self._doc["sources"]:
                sid = src["source_id"]
                if sid not in self._allowed_ids:
                    continue
                rank, group = _priority_group(src)
                roi_ok = (self.media_root / "data/roi/videos" / f"{sid}.mp4").is_file()
                src_ok = (self.media_root / "data/videos" / f"{sid}.mp4").is_file()
                items.append(
                    {
                        **src,
                        "original_source_meta": self._original_source_meta[sid],
                        "priority_rank": rank,
                        "priority_group": group,
                        "has_roi_video": roi_ok,
                        "has_source_video": src_ok,
                    }
                )
            items.sort(key=lambda x: (x["priority_rank"], x["source_id"]))
            reviewed = sum(1 for x in items if x.get("qa_status") == "reviewed")
            return {
                "timeline_path": str(self.timeline_path),
                "media_root": str(self.media_root),
                "effective_total_real_videos": 108,
                "clean_dev_count": len(items),
                "reviewed_count": reviewed,
                "sources": items,
            }

    def timestamps(self, source_id):
        self._get_allowed_entry(source_id)
        return self._pts[source_id]

    def _edit(self, current, payload):
        changes = payload.model_dump(exclude_unset=True)
        if changes.pop("qa_updated_at", None) != current.get("qa_updated_at"):
            raise HTTPException(409, "记录已更新，请刷新页面后重新核对")
        entry = dict(current, **changes)
        sid = current["source_id"]
        pts_list = self._pts[sid]
        orig_meta = self._original_source_meta[sid]
        # Auto-resolve frame indices when t_frac_pre/t_frac_post are edited via UI.
        if "t_frac_pre" in changes or "t_frac_post" in changes:
            for side in ("pre", "post"):
                t_val = entry.get("t_frac_" + side)
                if t_val is None:
                    entry["fracture_frame_" + side] = None
                elif "fracture_frame_" + side not in changes or changes["fracture_frame_" + side] is None:
                    try:
                        entry["fracture_frame_" + side] = pts_list.index(t_val)
                    except ValueError as exc:
                        raise HTTPException(422, f"{t_val} 秒不是有效 ROI 帧，请重新逐帧打点") from exc
        changed_orig = {k: orig_meta[k] for k in OVERRIDABLE_SOURCE_FIELDS if entry.get(k) != orig_meta[k]}
        if changed_orig:
            entry["source_label_override"] = {"original": changed_orig}
        else:
            entry.pop("source_label_override", None)
        if payload.qa_status == "reviewed" and entry["source_state"] == "无法判断" and (
                "fracture_range_lower_sec" not in changes and not current["boundary_reviewed"]):
            raise HTTPException(422, "请显式标出下界，或选择全片不可判")
        if payload.qa_status == "reviewed" and current["is_composite"] and (
                "has_delamination" not in changes and not current["delamination_reviewed"]):
            raise HTTPException(422, "请选择有分层、确认无或无法判断")
        entry["qa_status"] = payload.qa_status
        try:
            if "anomaly_records" in changes and changes["anomaly_records"] is not None:
                records, ordinary, severe = normalize_anomaly_records(
                    changes["anomaly_records"], duration=entry["duration_sec"]
                )
                if "video_anomaly_spans" in changes:
                    given_ord = merge_spans(changes["video_anomaly_spans"])
                    if any(b > entry["duration_sec"] for _, b in given_ord):
                        raise ValueError("异常区间超出片长")
                    if given_ord != ordinary:
                        raise ValueError("异常区间与异常类型明细不一致")
                if "state_unjudgeable_spans" in changes:
                    given_sev = merge_spans(changes["state_unjudgeable_spans"])
                    if any(b > entry["duration_sec"] for _, b in given_sev):
                        raise ValueError("异常区间超出片长")
                    if given_sev != severe:
                        raise ValueError("严重遮挡区间与异常类型明细不一致")
                entry["anomaly_records"] = records
                entry["video_anomaly_spans"] = ordinary
                entry["state_unjudgeable_spans"] = severe
            else:
                severe = merge_spans(entry["state_unjudgeable_spans"])
                entry["state_unjudgeable_spans"] = severe
                entry["video_anomaly_spans"] = merge_spans([
                    *map(tuple, entry["video_anomaly_spans"]), *severe])
                if "video_anomaly_spans" in changes or "state_unjudgeable_spans" in changes:
                    entry["anomaly_records"] = records_from_spans(
                        entry["video_anomaly_spans"], entry["state_unjudgeable_spans"]
                    )
            entry["fracture_window_unjudgeable"] = window_hidden(entry)
            if entry["anomaly_reviewed"]:
                entry.update(source_video_anomaly_unknown=False, source_video_anomaly_unlocalized=False,
                             video_anomaly_unknown_spans=[])
            resolved = set()
            if entry["anomaly_reviewed"]:
                resolved.update(("video_anomaly_unknown", "pending_source_relabel"))
            if entry["delamination_reviewed"]:
                resolved.add("delamination_start_pending")
            entry["audit_flags"] = sorted(set(entry["audit_flags"]) - resolved)
            check_review(entry, pts=self._pts[current["source_id"]],
                         require_review=payload.qa_status == "reviewed")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return entry

    def update_source(self, source_id: str, payload: TimelineUpdatePayload) -> dict:
        with self._lock:
            current = self._get_allowed_entry(source_id)
            entry = self._edit(current, payload)
            if hashlib.sha256(self.timeline_path.read_bytes()).digest() != self._digest:
                raise HTTPException(409, "时间轴已由其他进程修改，请重新载入服务")
            entry["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
            doc = dict(self._doc, sources=[entry if s is current else s for s in self._doc["sources"]])
            self._write_atomic(doc)
            self._doc = doc
            self._digest = hashlib.sha256(self.timeline_path.read_bytes()).digest()
            rank, group = _priority_group(entry)
            return {
                **entry,
                "original_source_meta": self._original_source_meta[source_id],
                "priority_rank": rank,
                "priority_group": group,
            }

    def preview_streaming_at(
        self,
        source_id: str,
        t_end: float,
        *,
        total_k: int = 16,
        recent_k: int = 4,
        recent_window_sec: float = 2.0,
        payload: TimelineUpdatePayload | None = None,
    ) -> dict:
        with self._lock:
            entry = self._get_allowed_entry(source_id)
            if payload is not None:
                entry = self._edit(entry, payload)
            clamped_t = min(t_end, entry["duration_sec"])
            try:
                indices, timestamps = sample_causal_prefix(
                    self._pts[source_id], clamped_t, total_k=total_k,
                    recent_k=recent_k, recent_window_sec=recent_window_sec)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            target = derive_streaming_target(entry, clamped_t, timestamps)
            return {
                "source_id": source_id,
                "t_end": clamped_t,
                "t_observed": timestamps[-1],
                "total_k": total_k,
                "recent_k": recent_k,
                "recent_window_sec": recent_window_sec,
                "frame_indices": indices,
                "frame_timestamps": timestamps,
                "derived_target": target,
            }


def create_app(
    timeline_path: Path = DEFAULT_TIMELINE_PATH,
    *,
    data_dir: Path = DATA_DIR,
    media_root: Path | None = None,
) -> FastAPI:
    store = TimelineStore(timeline_path, data_dir=data_dir, media_root=media_root)
    api = FastAPI(title="TensileAgent Phase 1 Source Timeline Annotator")

    @api.get("/", response_class=HTMLResponse)
    def index():
        return HTML_PATH.read_text(encoding="utf-8")

    @api.get("/api/sources")
    def list_sources():
        return store.list_sources()

    @api.get("/api/video/{source_id}")
    def get_video(source_id: str, variant: str = Query(default="roi")):
        path = store.video_file(source_id, variant=variant)
        return FileResponse(path, media_type="video/mp4")

    @api.put("/api/sources/{source_id}")
    def update_source(source_id: str, payload: TimelineUpdatePayload):
        return store.update_source(source_id, payload)

    @api.get("/api/timestamps/{source_id}")
    def timestamps(source_id: str):
        return store.timestamps(source_id)

    @api.post("/api/preview_samples/{source_id}")
    def preview_edits(source_id: str, payload: TimelineUpdatePayload, t_end: float = Query(..., ge=0)):
        return store.preview_streaming_at(source_id, t_end, payload=payload)

    @api.get("/api/preview_samples/{source_id}")
    def preview_samples(
        source_id: str,
        t_end: float = Query(..., ge=0.0),
        total_k: int = Query(default=16, ge=2, le=16),
        recent_k: int = Query(default=4, ge=0, le=15),
        recent_window_sec: float = Query(default=2.0, ge=0.0),
    ):
        return store.preview_streaming_at(
            source_id, t_end, total_k=total_k, recent_k=recent_k, recent_window_sec=recent_window_sec
        )

    return api


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline-path", type=Path, default=DEFAULT_TIMELINE_PATH)
    parser.add_argument("--media-root", type=Path, default=None, help="Root directory containing data/roi/videos and data/videos")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost"):
        parser.error("timeline_annotator only binds to loopback (127.0.0.1 / localhost)")
    import uvicorn

    app = create_app(args.timeline_path, media_root=args.media_root)
    print(f"[timeline_annotator] Open http://{args.host}:{args.port}  (saving to {args.timeline_path.resolve()})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
