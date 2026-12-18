"""Local browser tool for source-video event timeline annotation (87 clean dev sources).

Run with:
  .venv/bin/python -m script.streaming_data.timeline_annotator --port 8766
"""
from __future__ import annotations

import argparse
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
from pydantic import BaseModel, Field

from script.checks.output_guard import assert_safe_output_path
from script.five_label_eval.exclusions import assert_training_ids_allowed, load_dev_exclusions

from .derive_labels import derive_streaming_target
from .init_timeline import build_timeline
from .sampler import sample_streaming_frame_indices
from .timeline import merge_spans

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_TIMELINE_PATH = REPO_ROOT / "audits/phase1-timeline/dev-timeline-87.json"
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
    if (entry.get("is_composite") and entry.get("has_delamination") is not False
            and entry.get("delamination_start_sec") is None) or "delamination_start_pending" in flags:
        return 1, "delamination_pending"
    if role == "val":
        return 2, "fold0_val"
    if flags or entry.get("source_video_anomaly_unknown"):
        return 3, "fold0_train_yellow"
    return 4, "fold0_train_green"


class TimelineUpdatePayload(BaseModel):
    t_necking_start: float | None = None
    delamination_start_sec: float | None = None
    has_delamination: bool | None = None
    video_anomaly_spans: list[tuple[float, float]] = Field(default_factory=list)
    source_video_anomaly_unlocalized: bool | None = None
    fracture_window_unjudgeable: bool = False
    qa_status: Literal["pending", "reviewed"] = "reviewed"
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
        self._doc: dict = self._load_or_initialize()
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
        if self.timeline_path.is_file():
            doc = json.loads(self.timeline_path.read_text(encoding="utf-8"))
        else:
            doc = build_timeline(self.data_dir)
        for src in doc.get("sources", ()):
            src.setdefault("qa_status", "pending")
            src.setdefault("qa_note", "")
            src.setdefault("qa_updated_at", None)
        if not self.timeline_path.is_file():
            self._write_atomic(doc)
        return doc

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
        if target.parent != expected_dir or not target.is_file():
            raise HTTPException(404, f"video file missing: {target}")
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

    def update_source(self, source_id: str, payload: TimelineUpdatePayload) -> dict:
        with self._lock:
            entry = self._get_allowed_entry(source_id)
            dur = float(entry["duration_sec"])
            tol = 1e-2

            if payload.t_necking_start is not None:
                t_n = float(payload.t_necking_start)
                if not isfinite(t_n) or not 0.0 <= t_n <= dur + tol:
                    raise HTTPException(422, f"t_necking_start {t_n} outside [0, {dur:.2f}]")
                t_post = entry.get("t_frac_post")
                if t_post is not None and t_n > float(t_post) + tol:
                    raise HTTPException(422, f"t_necking_start ({t_n:.2f}s) cannot be after fracture ({t_post:.2f}s)")
                t_n = round(min(t_n, dur), 3)
            else:
                t_n = None

            is_comp = bool(entry.get("is_composite"))
            if not is_comp:
                if payload.delamination_start_sec is not None:
                    raise HTTPException(422, "delamination_start_sec is only valid for composite (复材) sources")
                has_delam = False
                delam_sec = None
            else:
                if payload.delamination_start_sec is not None:
                    d_s = float(payload.delamination_start_sec)
                    if not isfinite(d_s) or not 0.0 <= d_s <= dur + tol:
                        raise HTTPException(422, f"delamination_start_sec {d_s} outside [0, {dur:.2f}]")
                    if payload.has_delamination is False:
                        raise HTTPException(422, "cannot set delamination_start_sec when has_delamination is false")
                    delam_sec = round(min(d_s, dur), 3)
                    has_delam = True
                else:
                    delam_sec = None
                    has_delam = payload.has_delamination

            raw_spans: list[tuple[float, float]] = []
            for start, stop in payload.video_anomaly_spans:
                s0, s1 = float(start), float(stop)
                if not (isfinite(s0) and isfinite(s1)) or not 0.0 <= s0 < s1 <= dur + tol:
                    raise HTTPException(422, f"invalid anomaly span [{s0}, {s1}) for duration {dur:.2f}s")
                raw_spans.append((round(max(0.0, s0), 3), round(min(dur, s1), 3)))
            try:
                merged = merge_spans(raw_spans)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

            unlocalized = (
                bool(payload.source_video_anomaly_unlocalized)
                if payload.source_video_anomaly_unlocalized is not None
                else bool(entry.get("source_video_anomaly_unlocalized"))
            )
            if merged:
                unlocalized = False

            entry["t_necking_start"] = t_n
            entry["delamination_start_sec"] = delam_sec
            entry["has_delamination"] = has_delam
            entry["video_anomaly_spans"] = [list(span) for span in merged]
            entry["source_video_anomaly_unlocalized"] = unlocalized
            entry["fracture_window_unjudgeable"] = bool(payload.fracture_window_unjudgeable)
            entry["qa_status"] = payload.qa_status
            entry["qa_note"] = payload.qa_note.strip()
            entry["qa_updated_at"] = datetime.now(timezone.utc).isoformat()

            self._write_atomic(self._doc)
            rank, group = _priority_group(entry)
            return {**entry, "priority_rank": rank, "priority_group": group}

    def preview_streaming_at(
        self,
        source_id: str,
        t_end: float,
        *,
        total_k: int = 16,
        recent_k: int = 4,
        recent_window_sec: float = 2.0,
    ) -> dict:
        with self._lock:
            entry = self._get_allowed_entry(source_id)
            dur = float(entry["duration_sec"])
            fps = float(entry["fps"])
            total_frames = int(entry["total_frames"])
            if not isfinite(t_end) or t_end < 0:
                raise HTTPException(422, "t_end must be finite and nonnegative")
            clamped_t = min(float(t_end), dur)
            end_frame = min(total_frames - 1, max(0, int(clamped_t * fps)))
            try:
                indices = sample_streaming_frame_indices(
                    end_frame, fps, total_k=total_k, recent_k=recent_k, recent_window_sec=recent_window_sec
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            timestamps = [min(clamped_t, round(i / fps, 6)) for i in indices]
            # Guarantee strict monotonicity if clamping hits the final frame.
            if len(timestamps) >= 2 and timestamps[-1] <= timestamps[-2]:
                timestamps = [round(i / fps, 6) for i in indices]
                clamped_t = max(clamped_t, timestamps[-1])
            target = derive_streaming_target(entry, clamped_t, timestamps)
            return {
                "source_id": source_id,
                "t_end": round(clamped_t, 3),
                "total_k": total_k,
                "recent_k": recent_k,
                "recent_window_sec": recent_window_sec,
                "frame_indices": indices,
                "frame_timestamps": [round(t, 3) for t in timestamps],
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
    parser.add_argument("--port", type=int, default=8766)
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
