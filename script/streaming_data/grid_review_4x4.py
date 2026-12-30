"""Review 4x4 grids offline or locally, and apply validated corrections to separate JSONL files.

Run with:
  .venv/bin/python -m script.streaming_data.grid_review_4x4 \
    --review-dir audits/phase1-review-fold0-r4 \
    --timeline audits/phase1-timeline/dev-timeline-v2.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import quote

from PIL import Image

from script.checks.output_guard import assert_safe_output_path

from .derive_labels import MODE_LABELS, SITE_LABELS, STATE_LABELS
from .init_timeline import build_timeline
from .qa_gate import classify_sample_bin
from .review import AUX_MIGRATION_FIELDS, backfill_aux_fields
from .timeline import fields_of

COLLAGE_BINS = ("val_all_review", "train_yellow_bin", "train_green_bin")

GROUP_ORDER = (
    "val_all_review",
    "train_yellow_high_risk",
    "train_green_bin",
    "train_yellow_audit_only",
)

GROUP_LABELS = {
    "val_all_review": "① 验证筐 (val_all_review)",
    "train_yellow_high_risk": "② 高风险训练黄筐 (train_yellow_high_risk)",
    "train_green_bin": "③ 绿筐 (train_green_bin)",
    "train_yellow_audit_only": "④ 历史标记平稳帧 (train_yellow_audit_only)",
}


def classify_review_group(sample: dict, entry: dict) -> str:
    """Partition a review sample deterministically into one of the 4 priority-ordered groups."""
    entry_fields = fields_of(entry)
    qa_bin = sample.get("qa_bin")
    if qa_bin == "val_all_review":
        return "val_all_review"
    if qa_bin == "train_green_bin":
        return "train_green_bin"
    if qa_bin == "train_yellow_bin":
        no_audit_entry = dict(entry_fields, audit_flags=[])
        without_audit = classify_sample_bin(sample, no_audit_entry)
        if without_audit == "train_yellow_bin" or bool(entry_fields.get("source_label_override")):
            return "train_yellow_high_risk"
        return "train_yellow_audit_only"
    raise ValueError(f"unsupported qa_bin {qa_bin!r} for review group classification")


def evaluate_green_bin_verdict(
    total_n: int,
    reviewed_n: int,
    error_count: int,
    primary_reviewed_n: int | None = None,
    expanded_reviewed_n: int | None = None,
) -> dict:
    """Evaluate small or full green-bin audit status with strict integer validation."""
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (total_n, reviewed_n, error_count)):
        raise ValueError("total_n, reviewed_n, and error_count must be plain integers")
    if total_n < 1 or not (0 <= error_count <= reviewed_n <= total_n):
        raise ValueError(
            f"invalid green-bin counts: total_n={total_n}, reviewed_n={reviewed_n}, error_count={error_count}"
        )
    if primary_reviewed_n is not None:
        if isinstance(primary_reviewed_n, bool) or not isinstance(primary_reviewed_n, int):
            raise ValueError("primary_reviewed_n must be a plain integer")
        if not (0 <= primary_reviewed_n <= min(59, total_n)):
            raise ValueError(f"invalid primary_reviewed_n={primary_reviewed_n} for total_n={total_n}")
    if expanded_reviewed_n is not None:
        if isinstance(expanded_reviewed_n, bool) or not isinstance(expanded_reviewed_n, int):
            raise ValueError("expanded_reviewed_n must be a plain integer")
        if not (0 <= expanded_reviewed_n <= min(118, total_n)):
            raise ValueError(f"invalid expanded_reviewed_n={expanded_reviewed_n} for total_n={total_n}")

    effective_primary = primary_reviewed_n if primary_reviewed_n is not None else min(59, reviewed_n)
    effective_expanded = expanded_reviewed_n if expanded_reviewed_n is not None else min(118, reviewed_n)

    if error_count >= 2:
        status = "FUSE_TRIPPED_FIX_TIMELINE"
    elif total_n < 59:
        if reviewed_n < total_n:
            status = "CONTINUE_FULL_AUDIT"
        elif error_count == 0:
            status = "PASS_FULL_AUDIT"
        else:
            status = "REVIEW_1_ERROR_FIX_REQUIRED"
    elif total_n < 118:
        if error_count == 0:
            status = "PASS" if effective_primary >= 59 else "CONTINUE_TO_59"
        else:
            status = "EXPAND_TO_118" if reviewed_n < total_n else "REVIEW_1_ERROR_FIX_REQUIRED"
    else:
        if error_count == 0:
            status = "PASS" if effective_primary >= 59 else "CONTINUE_TO_59"
        else:
            status = "EXPAND_TO_118" if effective_expanded < 118 else "PASS_EXPANDED"

    result = {
        "total_n": total_n,
        "reviewed_n": reviewed_n,
        "error_count": error_count,
        "status": status,
    }
    if primary_reviewed_n is not None:
        result["primary_reviewed_n"] = primary_reviewed_n
    if expanded_reviewed_n is not None:
        result["expanded_reviewed_n"] = expanded_reviewed_n
    return result


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _index_timeline_sources(timeline_path: Path) -> tuple[dict[str, dict], str]:
    raw_bytes = timeline_path.read_bytes()
    timeline_sha256 = _sha256_bytes(raw_bytes)
    doc = json.loads(raw_bytes.decode("utf-8"))
    raw_sources = doc.get("sources", doc) if isinstance(doc, dict) else doc
    if not isinstance(raw_sources, list):
        raise ValueError(f"invalid timeline structure in {timeline_path}")
    index: dict[str, dict] = {}
    for src in raw_sources:
        sid = src.get("source_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"timeline entry missing source_id in {timeline_path}")
        if sid in index:
            raise ValueError(f"duplicate timeline source_id {sid!r} in {timeline_path}")
        index[sid] = src
    return index, timeline_sha256


def load_review_items(
    review_dir: Path,
    timeline_path: Path,
    *,
    base_sources: dict | None = None,
    output_path: Path | None = None,
) -> dict:
    """Load, strictly validate, and pair JSONL review rows with 4x4 collages and timeline metadata."""
    review_dir = Path(review_dir)
    timeline_path = Path(timeline_path)
    out_path = Path(output_path) if output_path is not None else (review_dir / "grid_review_4x4.html")
    out_parent = out_path.resolve().parent

    jsonl_paths = [p for p in (review_dir / "train.jsonl", review_dir / "val.jsonl") if p.is_file()]
    if not jsonl_paths:
        raise FileNotFoundError(f"expected at least one of train.jsonl or val.jsonl under {review_dir}")

    timeline_index, timeline_sha256 = _index_timeline_sources(timeline_path)

    rows: list[dict] = []
    for path in jsonl_paths:
        rows.extend(_load_jsonl(path))
    if not rows:
        raise ValueError(f"no review rows loaded from {review_dir}")

    resolved_base_sources = base_sources
    needs_backfill = any(
        any(field not in timeline_index[row["source_id"]] for field in AUX_MIGRATION_FIELDS)
        for row in rows
        if row.get("source_id") in timeline_index
    )
    if needs_backfill and resolved_base_sources is None:
        resolved_base_sources = {s["source_id"]: s for s in build_timeline()["sources"]}

    schedule_path = review_dir / "schedule.json"
    schedule_sha256: str | None = None
    schedule_fold: int | None = None
    schedule_step: float | None = None
    schedule_sources_by_id: dict[str, dict] = {}
    if schedule_path.is_file():
        sched_bytes = schedule_path.read_bytes()
        schedule_sha256 = _sha256_bytes(sched_bytes)
        sched_doc = json.loads(sched_bytes.decode("utf-8"))
        if isinstance(sched_doc.get("fold"), int) and not isinstance(sched_doc.get("fold"), bool):
            schedule_fold = sched_doc["fold"]
        if isinstance(sched_doc.get("step"), (int, float)) and not isinstance(sched_doc.get("step"), bool):
            schedule_step = float(sched_doc["step"])
        for sched_src in sched_doc.get("sources") or ():
            if isinstance(sched_src, dict) and isinstance(sched_src.get("source_id"), str):
                schedule_sources_by_id[sched_src["source_id"]] = sched_src

    seen_keys: set[str] = set()
    verified_timeline_sources: set[str] = set()
    matched_collages: set[Path] = set()
    items: list[dict] = []
    collage_hashes: dict[str, str] = {}
    row_frames: dict[str, object] = {}
    folds_seen: set[str] = set()
    recent_ks_seen: set[int] = set()

    for row in rows:
        sid = row.get("source_id")
        if not isinstance(sid, str) or sid not in timeline_index:
            raise ValueError(f"sample references unknown source_id {sid!r}")

        entry = timeline_index[sid]
        if any(field not in entry for field in AUX_MIGRATION_FIELDS):
            if resolved_base_sources is None or sid not in resolved_base_sources:
                raise ValueError(f"timeline entry {sid!r} lacks aux migration fields and no base_sources match exists")
            entry = backfill_aux_fields(entry, resolved_base_sources[sid])

        if schedule_fold is not None:
            expected_sched_fold = f"fold_{schedule_fold}"
            if row.get("fold") != expected_sched_fold:
                raise ValueError(
                    f"fold mismatch for {sid!r}: row has {row.get('fold')!r} "
                    f"but schedule.json has {expected_sched_fold!r}"
                )
        sched_entry = schedule_sources_by_id.get(sid)
        if schedule_sources_by_id and sched_entry is None:
            raise ValueError(f"source {sid!r} not listed in schedule.json")
        if sched_entry is not None and isinstance(sched_entry.get("split"), str):
            if row.get("split") != sched_entry["split"]:
                raise ValueError(
                    f"split mismatch for {sid!r}: row has {row.get('split')!r} "
                    f"but schedule.json has {sched_entry['split']!r}"
                )

        if sid not in verified_timeline_sources:
            if sched_entry is not None and isinstance(sched_entry.get("timeline_sha256"), str):
                entry_line = json.dumps(entry, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
                actual_sha256 = hashlib.sha256(entry_line.encode("utf-8")).hexdigest()
                if actual_sha256 != sched_entry["timeline_sha256"]:
                    raise ValueError(
                        f"timeline_sha256 mismatch for source {sid!r}: timeline does not match schedule.json; "
                        "regenerate the review dataset before generating grid_review_4x4.html"
                    )
            verified_timeline_sources.add(sid)

        indices = row.get("frame_indices")
        if not isinstance(indices, list) or not indices or not all(
            isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in indices
        ):
            raise ValueError(f"invalid frame_indices for {sid!r}")
        last_frame_idx = indices[-1]
        key = f"{sid}:{last_frame_idx}"
        if key in seen_keys:
            raise ValueError(f"duplicate review item key {key!r}")
        seen_keys.add(key)

        expected_bin = classify_sample_bin(row, entry)
        qa_bin = row.get("qa_bin")
        if qa_bin != expected_bin:
            raise ValueError(f"{key} qa_bin {qa_bin!r} != classify_sample_bin {expected_bin!r}")
        if qa_bin not in COLLAGE_BINS:
            raise ValueError(f"{key} has unsupported qa_bin {qa_bin!r}")

        collage_path = review_dir / qa_bin / f"{sid}_{last_frame_idx:06d}.png"
        if (collage_path.parent != review_dir / qa_bin or collage_path.is_symlink()
                or collage_path.parent.is_symlink()):
            raise ValueError(f"unsafe collage path: {collage_path}")
        if not collage_path.is_file():
            raise FileNotFoundError(f"missing collage PNG for {key}: {collage_path}")
        collage_bytes = collage_path.read_bytes()
        if not collage_bytes:
            raise ValueError(f"empty collage PNG for {key}: {collage_path}")
        try:
            with Image.open(io.BytesIO(collage_bytes)) as img:
                img.verify()
        except (OSError, ValueError, EOFError, SyntaxError) as exc:
            raise ValueError(f"corrupt or invalid collage PNG for {key}: {collage_path}: {exc}") from exc
        collage_hashes[key] = _sha256_bytes(collage_bytes)
        row_frames[key] = row.get("frames")
        matched_collages.add(collage_path.resolve())

        group = classify_review_group(row, entry)
        rel_posix = Path(os.path.relpath(collage_path.resolve(), out_parent)).as_posix()
        img_src = quote(rel_posix, safe="/")

        if isinstance(row.get("fold"), str):
            folds_seen.add(row["fold"])
        if isinstance(row.get("recent_k"), int) and not isinstance(row.get("recent_k"), bool):
            recent_ks_seen.add(row["recent_k"])

        timestamps = row.get("frame_timestamps") or []
        targets = row.get("targets")
        if not isinstance(targets, dict):
            raise ValueError(f"{key} missing targets dict")

        items.append(
            {
                "key": key,
                "source_id": sid,
                "split": row.get("split"),
                "fold": row.get("fold"),
                "qa_bin": qa_bin,
                "group": group,
                "last_frame_idx": last_frame_idx,
                "t_end": float(row["t_end"]),
                "t_observed": float(row["t_observed"]) if row.get("t_observed") is not None else None,
                "material_type": row.get("material_type", entry.get("material_type")),
                "is_composite": bool(row.get("is_composite", entry.get("is_composite"))),
                "frame_count": len(indices),
                "frame_indices": indices,
                "frame_timestamps": timestamps,
                "img_src": img_src,
                "stage": row.get("stage"),
                "authoritative_mode": row.get("authoritative_mode"),
                "authoritative_site": entry.get("authoritative_site"),
                "t_frac_post": row.get("t_frac_post"),
                "reference": row.get("reference"),
                "targets": targets,
            }
        )

    for bin_dir_name in COLLAGE_BINS:
        bin_dir = review_dir / bin_dir_name
        if not bin_dir.is_dir():
            continue
        stray = sorted(
            p
            for p in bin_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".png" and p.resolve() not in matched_collages
        )
        if stray:
            raise ValueError(
                f"found {len(stray)} stray collage PNG(s) in {bin_dir} without matching JSONL row "
                f"(first: {stray[0].name})"
            )

    group_rank = {name: idx for idx, name in enumerate(GROUP_ORDER)}
    items.sort(key=lambda item: (group_rank[item["group"]], item["source_id"], item["last_frame_idx"]))

    fold_value: str | int | None = schedule_fold
    if fold_value is None and len(folds_seen) == 1:
        fold_value = next(iter(folds_seen))
    if len(recent_ks_seen) > 1:
        raise ValueError(f"inconsistent recent_k values across JSONL rows: {sorted(recent_ks_seen)}")
    recent_k_value = next(iter(recent_ks_seen)) if len(recent_ks_seen) == 1 else None

    item_digest_input = json.dumps(
        [
            {
                "key": item["key"],
                "qa_bin": item["qa_bin"],
                "group": item["group"],
                "t_end": item["t_end"],
                "t_observed": item["t_observed"],
                "img_src": item["img_src"],
                "collage_sha256": collage_hashes[item["key"]],
                "frame_indices": item["frame_indices"],
                "frame_timestamps": item["frame_timestamps"],
                "frames": row_frames[item["key"]],
                "stage": item["stage"],
                "authoritative_mode": item["authoritative_mode"],
                "authoritative_site": item["authoritative_site"],
                "t_frac_post": item["t_frac_post"],
                "reference": item["reference"],
                "targets": item["targets"],
            }
            for item in items
        ],
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    item_digest = _sha256_bytes(item_digest_input)
    fingerprint_seed = json.dumps(
        {
            "fold": fold_value,
            "recent_k": recent_k_value,
            "schedule_sha256": schedule_sha256,
            "timeline_sha256": timeline_sha256,
            "item_digest": item_digest,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    dataset_fingerprint = _sha256_bytes(fingerprint_seed)[:24]

    by_group: dict[str, list[dict]] = {name: [] for name in GROUP_ORDER}
    for item in items:
        by_group[item["group"]].append(item)

    green_items = by_group["train_green_bin"]
    if green_items:
        seed = int.from_bytes(hashlib.sha256(dataset_fingerprint.encode("utf-8")).digest()[:8], "big")
        random.Random(seed).shuffle(green_items)
        for slot_idx, item in enumerate(green_items, start=1):
            item["sample_slot"] = slot_idx

    green_keys = [item["key"] for item in green_items]
    n_green = len(green_keys)
    green_sample_plan = {
        "primary_n": min(59, n_green),
        "expand_n": min(118, n_green),
        "primary_keys": green_keys[: min(59, n_green)],
        "expand_keys": green_keys[: min(118, n_green)],
    }

    items = [item for name in GROUP_ORDER for item in by_group[name]]

    group_counts = {name: len(by_group[name]) for name in GROUP_ORDER}

    return {
        "schema": "tensile-blind-review-viewer/1",
        "fold": fold_value,
        "recent_k": recent_k_value,
        "step": schedule_step,
        "timeline_sha256": timeline_sha256,
        "schedule_sha256": schedule_sha256,
        "dataset_fingerprint": dataset_fingerprint,
        "total_items": len(items),
        "group_order": list(GROUP_ORDER),
        "group_labels": dict(GROUP_LABELS),
        "group_counts": group_counts,
        "green_sample_plan": green_sample_plan,
        "items": items,
    }


_LEDGER_FIELDS = ("dataset_fingerprint", "fold", "recent_k", "schedule_sha256")
_ITEM_FIELDS = ("source_id", "last_frame_idx", "split", "group")


def _validate_targets(item: dict, targets: dict) -> None:
    fields = {"head_state", "head_mode", "head_site", "head_aux", "aux_mask", "is_pre_fracture_warning"}
    if not isinstance(targets, dict) or set(targets) != fields:
        raise ValueError(f"{item['key']}: invalid targets fields")
    state, mode, site = targets["head_state"], targets["head_mode"], targets["head_site"]
    if state not in STATE_LABELS:
        raise ValueError("invalid head_state")
    for value, labels in ((mode, MODE_LABELS), (site, SITE_LABELS)):
        if value not in labels and not (type(value) is int and value == -100):
            raise ValueError("invalid head_mode or head_site")
    aux, mask = targets["head_aux"], targets["aux_mask"]
    for bits in (aux, mask):
        if not isinstance(bits, list) or len(bits) != 4 or any(type(b) is not int or b not in (0, 1) for b in bits):
            raise ValueError("head_aux and aux_mask must each contain four binary integers")
    if not item["is_composite"] and (aux[1] or mask[1]):
        raise ValueError("non-composite delamination must be masked and zero")
    warning = False
    if state == "未断裂":
        if aux[3] or not mask[3]:
            raise ValueError("unfractured samples require a supervised negative explosive label")
        if mode == "无法判断" and site == "无法判断":
            warning = False
        elif mode == "韧性断裂" and site in SITE_LABELS:
            warning = True
        elif mode == -100 and site == -100:
            warning = None
        else:
            raise ValueError("unfractured mode/site must be (无法判断, 无法判断), (韧性断裂, site), or (-100, -100)")
    elif state == "无法判断":
        if mode != "无法判断" or site != "无法判断":
            raise ValueError("unknown state requires unknown head_mode and head_site")
        if aux[3] or mask[3]:
            raise ValueError("unknown state requires masked zero explosive label")
    if targets["is_pre_fracture_warning"] is not warning:
        raise ValueError("inconsistent is_pre_fracture_warning")


def _decision(item: dict, body: dict, now: str) -> dict:
    if not isinstance(body, dict) or body.get("decision") not in ("pass", "error", "corrected"):
        raise ValueError("invalid decision")
    note = body.get("note", "")
    if not isinstance(note, str):
        raise ValueError("note must be a string")
    targets = body.get("targets", item["targets"])
    _validate_targets(item, targets)
    if (targets != item["targets"]) != (body["decision"] == "corrected"):
        raise ValueError("only corrected decisions must change targets")
    return {
        **{k: item[k] for k in _ITEM_FIELDS}, "decision": body["decision"],
        "original_targets": item["targets"], "targets": targets, "note": note, "updated_at": now,
    }


def _ledger(payload: dict, decisions: dict, drafts: dict, now: str) -> dict:
    counts = {"reviewed": 0, "pass": 0, "error": 0, "corrected": 0}
    summary = {**counts, "total": payload["total_items"], "groups": {
        name: {**counts, "total": total} for name, total in payload["group_counts"].items()
    }}
    for record in decisions.values():
        for bucket in (summary, summary["groups"][record["group"]]):
            bucket["reviewed"] += 1
            bucket[record["decision"]] += 1
    for bucket in (summary, *summary["groups"].values()):
        bucket["unreviewed"] = bucket["total"] - bucket["reviewed"]
    green = summary["groups"]["train_green_bin"]
    plan = payload["green_sample_plan"]
    verdict = evaluate_green_bin_verdict(
        green["total"], green["reviewed"], green["error"] + green["corrected"],
        sum(key in decisions for key in plan["primary_keys"]),
        sum(key in decisions for key in plan["expand_keys"]),
    ) if green["total"] else None
    return {
        "version": 2, **{k: payload[k] for k in _LEDGER_FIELDS}, "updated_at": now,
        "summary": summary, "green_bin_verdict": verdict, "decisions": decisions, "draft_notes": drafts,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_ledger(path: Path, payload: dict) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 2:
        raise ValueError("expected version 2 review ledger")
    for k in _LEDGER_FIELDS:
        if k not in data or data[k] != payload[k]:
            raise ValueError(f"{k} mismatch in {path}")
    items = {it["key"]: it for it in payload["items"]}
    decisions, drafts = data.get("decisions"), data.get("draft_notes", {})
    if not isinstance(decisions, dict) or not isinstance(drafts, dict):
        raise ValueError("invalid decisions or draft_notes")
    for key, rec in decisions.items():
        if key not in items or not isinstance(rec, dict) or not isinstance(rec.get("updated_at"), str):
            raise ValueError(f"invalid review record {key}")
        _validate_targets(items[key], rec.get("original_targets"))
        if rec != _decision(items[key], rec, rec["updated_at"]):
            raise ValueError(f"inconsistent review record {key}")
    if any(k not in items or k in decisions or not isinstance(v, str) for k, v in drafts.items()):
        raise ValueError("invalid draft_notes")
    if not isinstance(data.get("updated_at"), str):
        raise ValueError("missing ledger updated_at")
    return _ledger(payload, decisions, drafts, data["updated_at"])


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _safe_destination(path: Path, review_dir: Path, timeline: Path) -> Path:
    out = assert_safe_output_path(path)
    inputs = [review_dir / name for name in ("train.jsonl", "val.jsonl", "schedule.json")]
    if any(out.resolve() == p.resolve() or (out.exists() and p.exists() and out.samefile(p))
           for p in [timeline, *inputs]):
        raise ValueError(f"refusing to overwrite review input {out}")
    return out


def create_app(review_dir: Path, timeline_path: Path, decisions_path: Path | None = None):
    """One local writer per batch. Publish new state only after the atomic replace."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    path = _safe_destination(decisions_path or review_dir / "review_decisions.json", review_dir, timeline_path)
    payload = load_review_items(review_dir, timeline_path)
    items = {it["key"]: it for it in payload["items"]}
    images = {}
    for item in items.values():
        _validate_targets(item, item["targets"])
        filename = f"{item['source_id']}_{item['last_frame_idx']:06d}.png"
        images[item["qa_bin"], filename] = review_dir / item["qa_bin"] / filename
    state = _read_ledger(path, payload) if path.exists() else _ledger(payload, {}, {}, _now())
    lock = Lock()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def no_store(request, call_next):
        origin = request.headers.get("origin")
        fingerprint = request.headers.get("x-review-fingerprint")
        if request.method != "GET" and origin and origin != str(request.base_url).rstrip("/"):
            response = JSONResponse({"detail": "cross-origin write refused"}, status_code=403)
        elif fingerprint and fingerprint != payload["dataset_fingerprint"]:
            response = JSONResponse({"detail": "dataset_fingerprint mismatch"}, status_code=409)
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(OSError)
    async def storage_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=500)

    @app.get("/")
    @app.get("/grid_review_4x4.html")
    def viewer():
        snapshot = state
        return HTMLResponse(render_grid_review_4x4_html(dict(
            payload, server_mode=True, decisions=snapshot["decisions"], draft_notes=snapshot["draft_notes"],
        )))

    @app.get("/api/state")
    def current_state():
        return state

    @app.get("/{group}/{filename}.png")
    def collage(group: str, filename: str):
        image = images.get((group, filename + ".png"))
        if image is None or image.is_symlink() or image.parent.is_symlink() or not image.is_file():
            raise HTTPException(404)
        return FileResponse(image, media_type="image/png")

    def save(decisions, drafts):
        nonlocal state
        updated = _ledger(payload, decisions, drafts, _now())
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            temp = Path(staging) / "review_decisions.json"
            _write_json(temp, updated)
            temp.replace(path)
        state = updated

    def update(key, body):
        if key not in items:
            raise HTTPException(404, "unknown review key")
        with lock:
            decisions, drafts = state["decisions"].copy(), state["draft_notes"].copy()
            if body is None:
                decisions.pop(key, None)
                drafts.pop(key, None)
            elif set(body) == {"note"}:
                note = body["note"]
                if not isinstance(note, str):
                    raise ValueError("invalid note")
                if key in decisions:
                    decisions[key] = dict(decisions[key], note=note, updated_at=_now())
                elif note:
                    drafts[key] = note
                else:
                    drafts.pop(key, None)
            else:
                previous_note = drafts.pop(key, decisions.get(key, {}).get("note", ""))
                body.setdefault("note", previous_note)
                decisions[key] = _decision(items[key], body, _now())
            save(decisions, drafts)
            return {"key": key, "record": decisions.get(key)}

    @app.put("/api/decisions/{key}")
    def put(key: str, body: dict):
        return update(key, body)

    @app.delete("/api/decisions/{key}")
    def delete(key: str):
        return update(key, None)

    @app.post("/api/reset")
    def reset():
        with lock:
            save({}, {})
            return state

    @app.post("/api/sync_legacy")
    def sync(body: dict):
        if body.get("dataset_fingerprint", body.get("fingerprint")) != payload["dataset_fingerprint"]:
            raise ValueError("dataset_fingerprint mismatch")
        incoming, notes = body.get("decisions"), body.get("notes", {})
        if not isinstance(incoming, dict) or not isinstance(notes, dict):
            raise ValueError("invalid legacy data")
        with lock:
            decisions, drafts = state["decisions"].copy(), state["draft_notes"].copy()
            missing = (incoming.keys() | notes.keys()) - decisions.keys() - drafts.keys()
            for key in missing:
                if key not in items or not isinstance(notes.get(key, ""), str):
                    raise ValueError(f"invalid legacy key or note {key}")
                if key not in incoming:
                    drafts[key] = notes[key]
                    continue
                record = incoming[key]
                if isinstance(record, str):
                    record = {"decision": record}
                if isinstance(record, dict):
                    record.setdefault("note", notes.get(key, ""))
                decisions[key] = _decision(items[key], record, _now())
            if missing:
                save(decisions, drafts)
            return {"synced": len(missing), "decisions": decisions, "draft_notes": drafts}

    return app


def apply_decisions(review_dir: Path, timeline_path: Path, decisions_path: Path, output_dir: Path) -> dict:
    from script.jev_cls.train import load_rows

    out = assert_safe_output_path(output_dir).resolve()
    if out == review_dir.resolve() or (out.exists() and out.samefile(review_dir)):
        raise ValueError("refusing to overwrite review directory")
    names = ["train_reviewed.jsonl", "val_reviewed.jsonl", "review_report.json"]
    for name in names:
        target = _safe_destination(out / name, review_dir, timeline_path)
        if target.is_dir():
            raise IsADirectoryError(target)
        if target == decisions_path.resolve() or (target.exists() and target.samefile(decisions_path)):
            raise ValueError("output would overwrite decisions")
    payload = load_review_items(review_dir, timeline_path)
    ledger = _read_ledger(decisions_path, payload)
    fold = int(str(payload["fold"]).removeprefix("fold_"))
    report = {k: ledger[k] for k in (*_LEDGER_FIELDS, "summary", "green_bin_verdict")}
    report["validated_rows"] = {}
    items = {it["key"]: it for it in payload["items"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        folder = Path(staging)
        for split in ("train", "val"):
            dest = folder / f"{split}_reviewed.jsonl"
            with dest.open("w", encoding="utf-8") as stream:
                for row in _load_jsonl(review_dir / f"{split}.jsonl"):
                    key = f"{row['source_id']}:{row['frame_indices'][-1]}"
                    if row["split"] != split or row["fold"] != f"fold_{fold}":
                        raise ValueError(f"{key}: inconsistent split or fold")
                    rec = ledger["decisions"].get(key)
                    if rec and rec["decision"] == "corrected":
                        row.update(targets=rec["targets"], review_override=True)
                        if "is_pre_fracture_warning" in row:
                            row["is_pre_fracture_warning"] = rec["targets"]["is_pre_fracture_warning"]
                    _validate_targets(items[key], row["targets"])
                    row["frames"] = [os.path.relpath(review_dir / frame, out) for frame in row["frames"]]
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            report["validated_rows"][split] = len(load_rows(dest, fold, split))
        _write_json(folder / names[-1], report)
        out.mkdir(exist_ok=True)
        for name in names:
            (folder / name).replace(out / name)
    return report


def _safe_inline_json(payload: dict) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return (
        encoded.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_SERVER_JS = """
  // Keep writes ordered, including notes typed just before navigating or clearing.
  let saving = false, timer;
  function mergeServer(snapshot) {
    state.decisions = {};
    state.notes = {...snapshot.draft_notes};
    state.corrections = {};
    for (const [key, record] of Object.entries(snapshot.decisions)) {
      state.decisions[key] = record.decision;
      if (record.note) state.notes[key] = record.note;
      if (record.decision === "corrected") state.corrections[key] = record.targets;
    }
  }

  async function flush() {
    if (saving || !state.pending.length) return;
    saving = true;
    const status = $("saveStatus");
    status.className = "dim";
    status.textContent = "正在保存…";
    $("retry").hidden = true;
    try {
      while (state.pending.length) {
        const {method, path, body} = state.pending[0];
        const encoded = JSON.stringify(body);
        const response = await fetch("/api/" + path, {
          method, headers: {"Content-Type": "application/json", "X-Review-Fingerprint": PAYLOAD.dataset_fingerprint},
          body: encoded, keepalive: !encoded || encoded.length < 15000,
        });
        if (!response.ok) throw Error("HTTP " + response.status);
        const result = await response.json();
        state.pending.shift();
        if (path === "sync_legacy") {
          if (!state.pending.length) { mergeServer(result); render(); }
          $("syncStatus").textContent = "已自动同步 " + result.synced + " 条本地历史进度";
          setTimeout(() => { $("syncStatus").textContent = ""; }, 5000);
        }
        saveState();
      }
      status.textContent = "已落盘";
      status.className = "ok";
    } catch (err) {
      status.className = "error";
      status.textContent = "未落盘 · " + err.message;
      $("retry").hidden = false;
    } finally {
      saving = false;
    }
  }

  function enqueue(method, path, body, debounce = false) {
    clearTimeout(timer);
    const queue = state.pending;
    const last = queue[queue.length - 1];
    if (debounce && last?.path === path && last.debounce && (!saving || queue.length > 1)) queue.pop();
    queue.push({method, path, body, debounce});
    saveState();
    if (debounce) {
      $("saveStatus").textContent = "备注待保存";
      timer = setTimeout(flush, 300);
    } else flush();
  }

  function startServer() {
    const incoming = {}, notes = {};
    if (!state.server) {
      for (const key of new Set([...Object.keys(state.decisions), ...Object.keys(state.notes)])) {
        if (PAYLOAD.decisions[key] || key in PAYLOAD.draft_notes) continue;
        if (state.decisions[key]) incoming[key] = {
          decision: state.decisions[key], note: state.notes[key] || "",
          targets: state.corrections[key] || itemByKey.get(key).targets,
        };
        else notes[key] = state.notes[key];
      }
    }
    state.server = true;
    mergeServer(PAYLOAD);
    if (Object.keys(incoming).length || Object.keys(notes).length) {
      state.pending.push({method:"POST", path:"sync_legacy", body:{
        dataset_fingerprint: PAYLOAD.dataset_fingerprint, decisions:incoming, notes,
      }});
    }
    // On reload reapply only unacknowledged operations over the server snapshot.
    for (const {method, path, body} of state.pending) {
      if (path === "reset") mergeServer({decisions:{}});
      else if (path === "sync_legacy") {
        for (const [key, record] of Object.entries(body.decisions)) {
          if (state.decisions[key] || key in state.notes) continue;
          state.decisions[key] = record.decision;
          if (record.decision === "corrected") state.corrections[key] = record.targets;
          state.notes[key] = record.note;
        }
        for (const [key, text] of Object.entries(body.notes)) {
          if (!state.decisions[key] && !(key in state.notes)) state.notes[key] = text;
        }
      } else {
        const key = decodeURIComponent(path.split("/")[1]);
        if (method === "DELETE") {
          delete state.notes[key]; delete state.decisions[key]; delete state.corrections[key];
        } else {
          state.notes[key] = body.note;
          if (body.decision) {
            state.decisions[key] = body.decision;
            if (body.decision === "corrected") state.corrections[key] = body.targets;
            else delete state.corrections[key];
          }
        }
      }
    }
    $("retry").addEventListener("click", flush);
    window.addEventListener("pagehide", flush);
    $("saveStatus").textContent = "本机自动保存";
    saveState();
    flush();
  }
  startServer();
"""


_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>4×4 多框审查</title>
<style>
:root {
  color-scheme:dark; --base:#171819; --panel:#202223; --edge:#393c3e; --ink:#eceeef;
  --dim:#a7acaf; --green:#8cceae; --amber:#edbc73; --red:#ff9389;
}
* { box-sizing:border-box }
[hidden] { display:none !important }
body {
  margin:0; height:100vh; overflow:hidden; display:grid; grid-template:46px minmax(0,1fr) / minmax(0,1fr);
  background:var(--base); color:var(--ink); font:14px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
  font-variant-numeric:tabular-nums;
}
h1,h2,p { margin:0 }
h1,h2 { font-size:16px; font-weight:600 }
button,select,textarea { font:inherit; color:inherit; border:1px solid #45484a; border-radius:4px; background:#2c2e30 }
button,select { padding:5px 10px; cursor:pointer; white-space:nowrap }
button:hover:enabled,select:hover { background:#393c3e; border-color:#65696b }
button:active:enabled { transform:translateY(1px); filter:brightness(.88) }
button:disabled { opacity:.42; cursor:not-allowed }
:focus-visible { outline:2px solid #9bc7eb; outline-offset:-2px }
header,nav,.row,.bar { display:flex; align-items:center; gap:10px }
header,.bar { padding:0 16px; white-space:nowrap; border-bottom:1px solid var(--edge); background:var(--panel) }
header { background:#252728; overflow-x:auto; font-size:13px }
nav { height:100%; margin:0 auto 0 8px; gap:0 }
nav button { height:100%; border:0; border-radius:0; background:none; color:#c3c7c9 }
nav button[aria-pressed=true] { color:white; background:#323635; box-shadow:inset 0 -2px var(--green) }
nav span { color:var(--dim); margin-left:6px; font-size:12px }
main { display:grid; grid-template-columns:minmax(0,1fr) clamp(395px,32vw,465px); min-height:0 }
section,aside { display:flex; flex-direction:column; min-height:0; min-width:0 }
#btnPrev,#btnNext { font-weight:600; font-size:16px; padding:9px 18px; min-width:110px }
#resetConfirm { position:fixed; z-index:2; right:0; top:46px }
.bar { height:58px; flex:none; gap:8px }
#sampleInfo { overflow:hidden; text-overflow:ellipsis; margin-right:auto; color:#d9dddf }
#navPosition { margin-right:6px }
#viewer { flex:1; min-height:0; background:#0c0d0d; display:grid; place-items:center; position:relative }
#viewer img,#animCanvas { position:absolute; width:100%; height:100%; object-fit:contain }
#animBar { display:flex; align-items:center; gap:10px; padding:6px 16px; border-top:1px solid var(--edge); background:var(--panel); font-size:13px }
#animSlider { flex:1; accent-color:var(--green) }
#scopeHint { margin:0; padding:14px 0 0; border-top:1px solid var(--edge); font-size:13px; line-height:1.55; color:var(--dim) }
#imgFallback { max-width:85%; overflow-wrap:anywhere; text-align:center; font-size:16px }
aside { background:var(--panel); border-left:1px solid var(--edge) }
#greenBanner { padding:9px 18px; font-size:14px; border-bottom:1px solid var(--edge) }
.scroll { flex:1; min-height:0; overflow:auto; padding:0 20px; scrollbar-width:thin }
.heading { justify-content:space-between; height:46px }
#answerPanel { font-size:15px; color:#c1c6c8 }
#answerPanel > div { border-top:1px solid var(--edge); padding:7px 0 }
strong { font-size:17px; font-weight:600; color:var(--ink) }
#warning { padding:1px 6px; margin-left:10px; border-left:2px solid var(--amber); background:#41382b }
.choices { display:flex; gap:5px; flex-wrap:wrap; margin-top:4px }
.choices button { flex:1; font-size:16px; padding:4px 7px; background:transparent; color:#b9bfc2 }
.choices button[aria-pressed=true] { background:#31493f; border-color:#81bb9d; color:#cdffe2; font-weight:600; opacity:1 }
.aux { display:flex; align-items:center; justify-content:space-between; font-size:16px }
.aux button { min-width:58px }
#saveStatus,#syncStatus { font-size:13px }
#btnRestore { color:var(--amber) }
.dim,.quiet,summary { color:var(--dim) }
.dim { font-weight:400 }
.ok { color:var(--green) }
.warn { color:var(--amber) }
.error { color:var(--red) }
summary { cursor:pointer }
summary:hover { color:var(--ink) }
pre { font:13px/1.55 ui-monospace,Menlo,monospace; white-space:pre-wrap; overflow-wrap:anywhere; color:#c3c7c9 }
#resetConfirm { display:flex; align-items:center; gap:6px; padding:6px 14px; background:#2c2222; border-bottom:1px solid var(--edge); font-size:13px }
footer { border-top:1px solid var(--edge); padding:12px 20px 18px; background:var(--panel) }
footer .row { justify-content:space-between }
.quiet { padding:3px 6px; background:none; border-color:transparent }
textarea { display:block; width:100%; resize:none; background:var(--base); padding:7px 9px; margin:6px 0 12px; font-size:15px }
textarea:focus { outline:2px solid #9bc7eb }
.actions button { flex:1; padding:10px; font-size:17px; font-weight:600 }
kbd { margin-left:7px; font:14px ui-monospace,Menlo,monospace }
#btnPass { background:#87cda8; color:#10251b; border-color:#87cda8 }
#btnError { background:#703632; color:#ffdfdc; border-color:#b55e57 }
.actions button:hover:enabled { filter:brightness(1.13) }
@media (max-height:700px) {
  .choices button { padding-block:2px }
  footer { padding-block:6px 10px }
}
@media (max-width:1100px) {
  header,.bar { padding-inline:8px; gap:5px }
  button,select { padding-inline:6px }
  nav { overflow-x:auto; margin-left:0 }
}
</style>
</head>
<body>
<header>
  <h1>4×4 多框审查</h1>
  <nav id="groupTabs" aria-label="审查分组"></nav>
  <select id="filterSelect" aria-label="审查状态">
    <option value="all">全部</option><option value="unreviewed">未审</option>
    <option value="pass">通过</option><option value="error">标错</option><option value="corrected">已修改</option>
  </select>
  <button id="btnExport">导出报告</button>
  <button id="btnReset" class="quiet" title="清除本批全部审查进度">重置</button>
</header>
<div id="resetConfirm" hidden>
  <span class="warn">清除本批全部审查记录和备注？</span>
  <button id="btnResetNo">取消</button> <button id="btnResetYes" class="error">确认清除</button>
</div>
<main>
  <section aria-label="拼图">
    <div class="bar">
      <strong id="sampleInfo"></strong><span id="navPosition"></span>
      <button id="btnAnim" class="quiet" title="16 格原位动图预览（快捷键 P）" disabled>动图 <kbd>P</kbd></button>
      <button id="btnJumpUnreviewed" class="quiet">下一条未审</button>
      <button id="btnPrev">← 上一条</button><button id="btnNext">下一条 →</button>
    </div>
    <div id="viewer">
      <p id="imgFallback" role="status"></p>
      <canvas id="animCanvas" width="240" height="180" hidden></canvas>
    </div>
    <div id="animBar" hidden>
      <button id="btnAnimPause" class="quiet">暂停</button>
      <input id="animSlider" type="range" min="0" max="15" value="0" aria-label="帧序号">
      <span id="animFrameLabel">第 1 / 16 帧</span>
    </div>
  </section>
  <aside>
    <p id="greenBanner" role="status" hidden></p>
    <div class="scroll" id="inspector">
      <div class="heading row"><h2>预期标签</h2><button id="btnRestore" class="quiet" hidden>还原原标签</button><span id="decisionBadge" role="status"></span></div>
      <div id="answerPanel" hidden>
        <div>断裂状态<b id="warning" class="warn" hidden>断前预警</b><div id="headState" class="choices"></div></div>
        <div>断裂模式<div id="headMode" class="choices"></div></div>
        <div>断裂位置<div id="headSite" class="choices"></div></div>
        <div id="auxList"></div>
      </div>
      <p id="scopeHint">核对可见断点、遮挡与预警。断裂模式沿用权威源表，不凭缩略图重判伸长量。<br>Alt + ↑ / ↓ 随时翻页，非输入时也可用 W / S。</p>
    </div>
    <footer>
      <p id="editStatus" class="warn" hidden></p>
      <p id="syncStatus" class="ok" role="status"></p>
      <p id="storageWarn" class="warn" role="alert" hidden>本地存储不可用，刷新将丢失进度，请导出报告。</p>
      <div class="row"><label for="noteInput">备注</label><span id="saveStatus" role="status"></span><button id="retry" hidden>重试</button><button id="btnClearDecision" class="quiet" title="清除本条审查结果和备注">清除</button></div>
      <textarea id="noteInput" rows="2" placeholder="填写问题描述，按 Esc 退出输入"></textarea>
      <div class="row actions">
        <button id="btnPass" disabled>通过 <kbd>1</kbd></button>
        <button id="btnError">标错 <kbd>2</kbd></button>
      </div>
    </footer>
  </aside>
</main>
<script>
const PAYLOAD = __PAYLOAD_JSON__;
const AUX_NAMES = ["视频异常", "界面分离", "未夹紧", "爆炸性断裂"];
const STORAGE_PREFIX = "tensile-blind-review/v1:";

function evaluateGreenBinVerdict(
  totalN,
  reviewedN,
  errorCount,
  primaryReviewedN = null,
  expandedReviewedN = null,
) {
  if (
    !Number.isInteger(totalN) ||
    !Number.isInteger(reviewedN) ||
    !Number.isInteger(errorCount) ||
    totalN < 1 ||
    errorCount < 0 ||
    errorCount > reviewedN ||
    reviewedN > totalN
  ) {
    throw new Error("Invalid green-bin counts");
  }
  if (primaryReviewedN !== null && primaryReviewedN !== undefined) {
    if (
      !Number.isInteger(primaryReviewedN) ||
      primaryReviewedN < 0 ||
      primaryReviewedN > Math.min(59, totalN)
    ) {
      throw new Error("Invalid primaryReviewedN");
    }
  }
  if (expandedReviewedN !== null && expandedReviewedN !== undefined) {
    if (
      !Number.isInteger(expandedReviewedN) ||
      expandedReviewedN < 0 ||
      expandedReviewedN > Math.min(118, totalN)
    ) {
      throw new Error("Invalid expandedReviewedN");
    }
  }
  const effectivePrimary =
    primaryReviewedN !== null && primaryReviewedN !== undefined ? primaryReviewedN : Math.min(59, reviewedN);
  const effectiveExpanded =
    expandedReviewedN !== null && expandedReviewedN !== undefined ? expandedReviewedN : Math.min(118, reviewedN);

  let status;
  if (errorCount >= 2) {
    status = "FUSE_TRIPPED_FIX_TIMELINE";
  } else if (totalN < 59) {
    if (reviewedN < totalN) {
      status = "CONTINUE_FULL_AUDIT";
    } else if (errorCount === 0) {
      status = "PASS_FULL_AUDIT";
    } else {
      status = "REVIEW_1_ERROR_FIX_REQUIRED";
    }
  } else if (totalN < 118) {
    if (errorCount === 0) {
      status = effectivePrimary >= 59 ? "PASS" : "CONTINUE_TO_59";
    } else {
      status = reviewedN < totalN ? "EXPAND_TO_118" : "REVIEW_1_ERROR_FIX_REQUIRED";
    }
  } else {
    if (errorCount === 0) {
      status = effectivePrimary >= 59 ? "PASS" : "CONTINUE_TO_59";
    } else {
      status = effectiveExpanded < 118 ? "EXPAND_TO_118" : "PASS_EXPANDED";
    }
  }
  const result = { total_n: totalN, reviewed_n: reviewedN, error_count: errorCount, status };
  if (primaryReviewedN !== null && primaryReviewedN !== undefined) {
    result.primary_reviewed_n = primaryReviewedN;
  }
  if (expandedReviewedN !== null && expandedReviewedN !== undefined) {
    result.expanded_reviewed_n = expandedReviewedN;
  }
  return result;
}

(function initViewer() {
  const storageKey = STORAGE_PREFIX + PAYLOAD.dataset_fingerprint;
  let storageDegraded = false;

  const itemByKey = new Map();
  const groupItems = new Map();
  for (const g of PAYLOAD.group_order) {
    groupItems.set(g, []);
  }
  for (const item of PAYLOAD.items) {
    itemByKey.set(item.key, item);
    if (!groupItems.has(item.group)) {
      groupItems.set(item.group, []);
    }
    groupItems.get(item.group).push(item);
  }

  function defaultState() {
    const firstNonEmpty = PAYLOAD.group_order.find((g) => (groupItems.get(g) || []).length > 0) || PAYLOAD.group_order[0];
    const firstItem = (groupItems.get(firstNonEmpty) || [])[0];
    return {
      version: 1,
      fingerprint: PAYLOAD.dataset_fingerprint,
      activeGroup: firstNonEmpty,
      activeKey: firstItem ? firstItem.key : null,
      decisions: {},
      corrections: {}, edits: {}, pending: [], preferAnim: true,
      notes: {},
      revealed: {},
      updatedAt: null,
    };
  }

  function loadState() {
    const base = defaultState();
    try {
      const raw = window.localStorage.getItem(storageKey);
      if (!raw) return base;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || parsed.fingerprint !== PAYLOAD.dataset_fingerprint) {
        return base;
      }
      const cleanDecisions = {};
      if (parsed.decisions && typeof parsed.decisions === "object") {
        for (const [k, v] of Object.entries(parsed.decisions)) {
          if (itemByKey.has(k) && (v === "pass" || v === "error" || (v === "corrected" && parsed.corrections?.[k]))) {
            cleanDecisions[k] = v;
          }
        }
      }
      const cleanNotes = {};
      if (parsed.notes && typeof parsed.notes === "object") {
        for (const [k, v] of Object.entries(parsed.notes)) {
          if (itemByKey.has(k) && typeof v === "string" && v.length > 0) {
            cleanNotes[k] = v;
          }
        }
      }
      const cleanRevealed = {};
      if (parsed.revealed && typeof parsed.revealed === "object") {
        for (const [k, v] of Object.entries(parsed.revealed)) {
          if (itemByKey.has(k) && v === true) {
            cleanRevealed[k] = true;
          }
        }
      }
      const activeGroup = groupItems.has(parsed.activeGroup) && (groupItems.get(parsed.activeGroup) || []).length > 0
        ? parsed.activeGroup
        : base.activeGroup;
      const activeKey = itemByKey.has(parsed.activeKey) ? parsed.activeKey : base.activeKey;
      return {
        version: 1,
        fingerprint: PAYLOAD.dataset_fingerprint,
        activeGroup,
        activeKey,
        decisions: cleanDecisions,
        corrections: parsed.corrections || {}, edits: parsed.edits || {},
        preferAnim: parsed.preferAnim !== false,
        server: parsed.server === true && PAYLOAD.server_mode === true,
        pending: PAYLOAD.server_mode && Array.isArray(parsed.pending) ? parsed.pending : [],
        notes: cleanNotes,
        revealed: cleanRevealed,
        updatedAt: parsed.updatedAt || null,
      };
    } catch (err) {
      storageDegraded = true;
      return base;
    }
  }

  let state = loadState();
  let filterMode = "all";
  let pinnedKey = null;

  function saveState() {
    state.updatedAt = new Date().toISOString();
    try {
      window.localStorage.setItem(storageKey, JSON.stringify(state));
      storageDegraded = false;
    } catch (err) {
      storageDegraded = true;
    }
    $("storageWarn").hidden = !storageDegraded;
  }

  function filteredItemsForGroup(groupName) {
    const list = groupItems.get(groupName) || [];
    if (filterMode === "all") return list;
    const matches = (it) => (
      filterMode === "unreviewed"
        ? !state.decisions[it.key]
        : state.decisions[it.key] === filterMode
    );
    const pin = groupName === state.activeGroup ? pinnedKey : null;
    return list.filter((it) => matches(it) || (pin !== null && it.key === pin));
  }

  function currentItem(list = filteredItemsForGroup(state.activeGroup)) {
    if (list.length === 0) return null;
    const found = list.find((it) => it.key === state.activeKey);
    if (found) return found;
    state.activeKey = list[0].key;
    return list[0];
  }

  function computeSummary() {
    const groups = {};
    let totalReviewed = 0;
    let totalPass = 0;
    let totalError = 0, totalCorrected = 0;
    for (const g of PAYLOAD.group_order) {
      const list = groupItems.get(g) || [];
      let pass = 0;
      let error = 0, corrected = 0;
      for (const it of list) {
        const d = state.decisions[it.key];
        if (d === "pass") pass += 1;
        else if (d === "error") error += 1;
        else if (d === "corrected") corrected += 1;
      }
      const reviewed = pass + error + corrected;
      groups[g] = {
        total: list.length,
        reviewed,
        pass,
        error, corrected,
        unreviewed: list.length - reviewed,
      };
      totalReviewed += reviewed;
      totalPass += pass;
      totalError += error;
      totalCorrected += corrected;
    }
    const greenStats = groups.train_green_bin || { total: 0, reviewed: 0, pass: 0, error: 0 };
    const plan = PAYLOAD.green_sample_plan || {};
    const primaryKeys = Array.isArray(plan.primary_keys) ? plan.primary_keys : [];
    const expandKeys = Array.isArray(plan.expand_keys) ? plan.expand_keys : [];
    const primaryReviewedN = greenStats.total > 0
      ? primaryKeys.filter((k) => state.decisions[k]).length
      : null;
    const expandedReviewedN = greenStats.total > 0
      ? expandKeys.filter((k) => state.decisions[k]).length
      : null;
    const greenVerdict = greenStats.total > 0
      ? evaluateGreenBinVerdict(
          greenStats.total,
          greenStats.reviewed,
          greenStats.error + greenStats.corrected,
          primaryReviewedN,
          expandedReviewedN,
        )
      : null;
    return {
      total: PAYLOAD.total_items,
      reviewed: totalReviewed,
      pass: totalPass,
      error: totalError, corrected: totalCorrected,
      unreviewed: PAYLOAD.total_items - totalReviewed,
      groups,
      greenVerdict,
    };
  }

  const $ = id => document.getElementById(id);
  const note = $("noteInput");
  const pass = $("btnPass");
  const tabs = PAYLOAD.group_order.map((group, i) => {
    const button = document.createElement("button");
    button.textContent = ["① 验证筐", "② 高风险黄筐", "③ 绿筐", "④ 历史标记"][i];
    const count = button.appendChild(document.createElement("span"));
    button.addEventListener("click", () => {
      pinnedKey = null;
      state.activeGroup = group;
      const list = filteredItemsForGroup(group);
      if (!list.some(it => it.key === state.activeKey)) {
        state.activeKey = (list.find(it => !state.decisions[it.key]) || list[0])?.key ?? null;
      }
      renderAndSave();
    });
    $("groupTabs").appendChild(button);
    return {group, button, count};
  });

  function renderProgress() {
    const {groups, greenVerdict: v} = computeSummary();
    for (const {group, button, count} of tabs) {
      const stats = groups[group];
      button.setAttribute("aria-pressed", group === state.activeGroup);
      count.textContent = stats.reviewed + "/" + stats.total;
    }
    const banner = $("greenBanner");
    banner.hidden = state.activeGroup !== "train_green_bin" || !v;
    if (banner.hidden) return;
    const full = v.total_n < 59 || (v.error_count > 0 && v.total_n < 118);
    const expanded = !full && v.error_count === 1;
    const coverage = full ? "全审 " + v.reviewed_n + "/" + v.total_n
      : expanded ? "扩抽 " + v.expanded_reviewed_n + "/118" : "必审 " + v.primary_reviewed_n + "/59";
    const outside = !full && v.reviewed_n > (expanded ? v.expanded_reviewed_n : v.primary_reviewed_n);
    const status = {
      CONTINUE_FULL_AUDIT: v.error_count ? "再错即熔断" : "进行中",
      PASS_FULL_AUDIT: "全审通过",
      CONTINUE_TO_59: outside ? "非必审不计入覆盖" : "按抽样顺序审查",
      PASS: "验收通过",
      EXPAND_TO_118: full ? "须全审" : outside ? "扩抽外不计入覆盖" : "须扩抽",
      PASS_EXPANDED: "扩抽通过",
      REVIEW_1_ERROR_FIX_REQUIRED: "须修正时间轴",
      FUSE_TRIPPED_FIX_TIMELINE: "已熔断，请修正时间轴",
    }[v.status];
    banner.className = v.error_count >= 2 ? "error" : v.status.startsWith("PASS") ? "ok" : v.error_count ? "warn" : "";
    banner.textContent = (v.error_count >= 2 ? "已审 " + v.reviewed_n + "/" + v.total_n : coverage)
      + " · " + v.error_count + " 错 · " + status;
  }

  function displayedTargets(item) {
    return state.edits[item.key] || state.corrections[item.key] || item.targets;
  }

  function changed(item) {
    const t = displayedTargets(item);
    return Object.keys(item.targets).some(k => JSON.stringify(t[k]) !== JSON.stringify(item.targets[k]));
  }

  function edit(item, change) {
    const t = JSON.parse(JSON.stringify(displayedTargets(item)));
    change(t);
    if (!item.is_composite) { t.head_aux[1] = 0; t.aux_mask[1] = 0; }
    if (t.head_state === "未断裂") {
      t.head_aux[3] = 0;
      t.aux_mask[3] = 1;
      if (t.head_mode === -100) {
        t.head_site = -100;
      } else if (t.head_mode === "韧性断裂") {
        if (t.head_site === -100) t.head_site = "无法判断";
      } else {
        t.head_mode = "无法判断";
        t.head_site = "无法判断";
      }
      t.is_pre_fracture_warning = t.head_mode === -100 ? null : t.head_mode === "韧性断裂";
    } else if (t.head_state === "无法判断") {
      t.head_mode = "无法判断";
      t.head_site = "无法判断";
      t.head_aux[3] = 0;
      t.aux_mask[3] = 0;
      t.is_pre_fracture_warning = false;
    } else {
      t.is_pre_fracture_warning = false;
    }
    state.edits[item.key] = t;
    if (!changed(item) && !state.corrections[item.key]) delete state.edits[item.key];
    renderAndSave();
  }

  function choices(parent, values, selected, action, locked = false) {
    parent.textContent = "";
    const isDisabled = typeof locked === "function" ? locked : () => Boolean(locked);
    for (const value of values) {
      const btn = parent.appendChild(document.createElement("button"));
      btn.textContent = value === -100 ? "忽略损失" : value;
      btn.setAttribute("aria-pressed", value === selected);
      const dis = isDisabled(value);
      btn.disabled = dis;
      btn.addEventListener("click", () => { if (!dis) action(value); });
    }
  }

  function renderLabels(item) {
    const t = displayedTargets(item);
    $("warning").hidden = t.is_pre_fracture_warning !== true;
    const isIntact = t.head_state === "未断裂";
    const isUnknown = t.head_state === "无法判断";
    choices($("headState"), ["未断裂", "发生断裂", "无法判断"], t.head_state,
      value => edit(item, draft => { draft.head_state = value; }));
    choices($("headMode"), ["韧性断裂", "半脆半韧断裂", "脆性断裂", "无法判断", -100], t.head_mode,
      value => edit(item, draft => { draft.head_mode = value; }),
      value => isUnknown ? value !== "无法判断" : (isIntact && (value === "半脆半韧断裂" || value === "脆性断裂")));
    choices($("headSite"), ["标距内", "标距外非根部", "夹持根部", "无法判断", -100], t.head_site,
      value => edit(item, draft => { draft.head_site = value; }),
      value => {
        if (isUnknown) return value !== "无法判断";
        if (isIntact) {
          if (t.head_mode === -100) return value !== -100;
          if (t.head_mode === "韧性断裂") return value === -100;
          return value !== "无法判断";
        }
        return false;
      });
    $("auxList").textContent = "";
    AUX_NAMES.forEach((name, i) => {
      const row = $("auxList").appendChild(document.createElement("div"));
      row.className = "aux";
      row.textContent = name;
      const buttons = row.appendChild(document.createElement("div"));
      buttons.className = "choices";
      const selected = !t.aux_mask[i] ? "屏蔽" : t.head_aux[i] ? "是" : "否";
      const locked = (i === 1 && !item.is_composite) || (i === 3 && (isIntact || isUnknown));
      choices(buttons, ["是", "否", "屏蔽"], selected, value => edit(item, draft => {
        draft.head_aux[i] = Number(value === "是");
        draft.aux_mask[i] = Number(value !== "屏蔽");
      }), locked);
    });
  }

  let displayedItem;
  let image = null;
  let preferAnim = state.preferAnim !== false;
  let animMode = false;
  let animPaused = false;
  let animIdx = 0;
  let animTimer = null;

  function stopAnimTimer() {
    if (animTimer != null && typeof clearTimeout === "function") clearTimeout(animTimer);
    animTimer = null;
  }

  function drawAnimFrame(idx) {
    const item = displayedItem;
    const canvas = $("animCanvas");
    if (!item || !image || image.hidden && !animMode) return;
    const count = Math.max(1, Math.min(16, item.frame_count || 16));
    animIdx = ((idx % count) + count) % count;
    const slider = $("animSlider");
    slider.max = String(count - 1);
    slider.value = String(animIdx);
    const ts = item.frame_timestamps && item.frame_timestamps[animIdx];
    $("animFrameLabel").textContent = `第 ${animIdx + 1} / ${count} 帧` + (typeof ts === "number" ? ` · ${ts.toFixed(2)}s` : "");
    const ctx = canvas.getContext && canvas.getContext("2d");
    if (!ctx) return;
    const cellW = Math.round((image.naturalWidth || 960) / 4);
    const headerH = Math.max(0, (image.naturalHeight || 756) - Math.round((image.naturalWidth || 960) * 0.75));
    const cellH = Math.round(((image.naturalHeight || 756) - headerH) / 4);
    if (cellW <= 0 || cellH <= 0) return;
    if (canvas.width !== cellW || canvas.height !== cellH) { canvas.width = cellW; canvas.height = cellH; }
    ctx.clearRect(0, 0, cellW, cellH);
    ctx.drawImage(image, (animIdx % 4) * cellW, headerH + Math.floor(animIdx / 4) * cellH, cellW, cellH, 0, 0, cellW, cellH);
  }

  function setAnimMode(enabled) {
    animMode = Boolean(enabled && displayedItem && image && !$("btnAnim").disabled);
    stopAnimTimer();
    $("animCanvas").hidden = !animMode;
    $("animBar").hidden = !animMode;
    if (image && !$("btnAnim").disabled) image.hidden = animMode;
    $("btnAnim").textContent = animMode ? "拼图 P" : "动图 P";
    $("btnAnimPause").textContent = animPaused ? "播放" : "暂停";
    if (animMode) {
      drawAnimFrame(animIdx);
      if (!animPaused && typeof setTimeout === "function") {
        const tick = () => {
          const left = Math.min(16, displayedItem.frame_count) - animIdx;
          animTimer = setTimeout(() => {
            drawAnimFrame(animIdx + 1);
            tick();
          }, left === 1 ? 650 : left <= 4 ? 360 : 180);
        };
        tick();
      }
    }
  }

  function toggleAnim() {
    if ($("btnAnim").disabled) return;
    state.preferAnim = preferAnim = !animMode;
    setAnimMode(preferAnim);
    saveState();
  }

  function showItem(item) {
    if (item === displayedItem) return;
    displayedItem = item;
    animMode = false;
    animPaused = false;
    animIdx = 0;
    stopAnimTimer();
    $("animCanvas").hidden = true;
    $("animBar").hidden = true;
    $("btnAnim").disabled = true;
    $("btnAnim").textContent = "动图 P";
    $("inspector").scrollTop = 0;
    $("resetConfirm").hidden = true;
    $("answerPanel").hidden = !item;
    const fallback = $("imgFallback");
    fallback.hidden = false;
    fallback.className = "dim";
    pass.disabled = true;
    if (image) $("viewer").removeChild(image);
    image = null;
    if (!item) {
      fallback.textContent = "当前分组和筛选下没有样本";
      $("sampleInfo").textContent = $("sampleInfo").title = "";
      return;
    }
    const info = item.source_id + "　末帧 #" + item.last_frame_idx + "　" + item.t_end.toFixed(3) + " s　" + (item.material_type ?? "");
    $("sampleInfo").textContent = $("sampleInfo").title = info;
    fallback.textContent = "正在加载拼图…";
    // A late callback from another sample must never enable passing this one.
    const img = document.createElement("img");
    image = img;
    img.alt = info;
    img.hidden = true;
    img.onload = () => {
      if (image !== img) return;
      fallback.hidden = true;
      img.hidden = animMode;
      pass.disabled = changed(item);
      $("btnAnim").disabled = false;
      setAnimMode(preferAnim);
    };
    img.onerror = () => {
      if (image !== img) return;
      setAnimMode(false);
      $("btnAnim").disabled = true;
      pass.disabled = img.hidden = true;
      fallback.hidden = false;
      fallback.className = "error";
      fallback.textContent = "拼图加载失败，无法通过。请检查文件后重新打开：" + item.img_src;
    };
    $("viewer").appendChild(img);
    img.src = item.img_src;
  }

  function render() {
    renderProgress();
    const list = filteredItemsForGroup(state.activeGroup);
    const item = currentItem(list);
    const idx = list.indexOf(item);
    showItem(item);
    // Keep the v1 report field accurate, including after a reset on this item.
    if (item) state.revealed[item.key] = true;
    $("btnPrev").disabled = idx <= 0;
    $("btnNext").disabled = idx < 0 || idx >= list.length - 1;
    $("navPosition").textContent = (idx + 1) + " / " + list.length;
    const decision = item && state.decisions[item.key];
    const badge = $("decisionBadge");
    if (item) renderLabels(item);
    const modified = item && changed(item);
    pass.disabled = !item || $("btnAnim").disabled || modified;
    $("btnRestore").hidden = !modified;
    $("editStatus").hidden = !item || !state.edits[item.key];
    $("editStatus").textContent = modified ? "标签待保存，请按 2 确认" : "已还原，请重新确认通过或标错";
    $("btnError").textContent = modified ? "保存修改并下一条 2" : "标错 2";
    badge.textContent = !item ? "无样本" : modified ? "已修改（标错）" : state.edits[item.key] ? "待确认"
      : decision === "pass" ? "已通过" : decision === "error" ? "已标错" : "未审";
    badge.className = modified || decision === "error" ? "error" : decision === "pass" ? "ok" : "dim";
    note.value = item ? state.notes[item.key] || "" : "";
    note.disabled = $("btnError").disabled = !item;
    $("btnClearDecision").disabled = !decision && !note.value && !modified;
    $("storageWarn").hidden = !storageDegraded;
  }

  function renderAndSave() {
    render();
    saveState();
  }

  function stepRelative(delta) {
    const list = filteredItemsForGroup(state.activeGroup);
    const next = list[list.indexOf(currentItem(list)) + delta];
    if (!next) return;
    pinnedKey = null;
    state.activeKey = next.key;
    renderAndSave();
  }

  function recordDecision(item, decision) {
    const key = item.key;
    const targets = decision === "corrected" ? displayedTargets(item) : item.targets;
    state.decisions[key] = decision;
    if (decision === "corrected") state.corrections[key] = targets;
    else delete state.corrections[key];
    delete state.edits[key];
    if (PAYLOAD.server_mode) enqueue("PUT", "decisions/" + encodeURIComponent(key),
      {decision, targets, note: state.notes[key] || ""});
  }

  function advance(decision) {
    const list = filteredItemsForGroup(state.activeGroup);
    const idx = list.indexOf(currentItem(list));
    if (idx < 0) return;
    pinnedKey = null;
    recordDecision(list[idx], decision);
    const remaining = list.slice(idx + 1).concat(list.slice(0, idx));
    const next = remaining.find(it => !state.decisions[it.key]) || list[idx + 1];
    if (next) state.activeKey = next.key;
    else if (filterMode === "unreviewed") state.activeKey = null;
    renderAndSave();
  }

  function markPass() {
    if (!pass.disabled) advance("pass");
  }

  function markError() {
    const item = currentItem();
    if (!item) return;
    if (changed(item)) return advance("corrected");
    pinnedKey = item.key;
    recordDecision(item, "error");
    renderAndSave();
    note.focus();
  }

  function clearCurrentDecision() {
    const item = currentItem();
    if (!item) return;
    pinnedKey = null;
    for (const map of [state.decisions, state.corrections, state.edits, state.notes]) delete map[item.key];
    if (PAYLOAD.server_mode) enqueue("DELETE", "decisions/" + encodeURIComponent(item.key));
    renderAndSave();
  }

  function jumpNextUnreviewedAny() {
    const list = groupItems.get(state.activeGroup);
    const idx = list.findIndex(it => it.key === state.activeKey);
    const pending = it => !state.decisions[it.key];
    const next = list.slice(idx + 1).find(pending) || PAYLOAD.items.find(pending);
    if (!next) return;
    pinnedKey = null;
    filterMode = $("filterSelect").value = "all";
    state.activeGroup = next.group;
    state.activeKey = next.key;
    renderAndSave();
  }

  function exportReport() {
    const summary = computeSummary();
    const errors = [];
    const decisions = {};
    for (const item of PAYLOAD.items) {
      const dec = state.decisions[item.key] || null;
      const note = state.notes[item.key] || "";
      if (dec || note) {
        decisions[item.key] = {
          decision: dec,
          original_targets: item.targets,
          targets: state.corrections[item.key] || item.targets,
          note,
          revealed: state.revealed[item.key] === true,
          source_id: item.source_id,
          last_frame_idx: item.last_frame_idx,
          group: item.group,
        };
      }
      if (dec === "error" || dec === "corrected") {
        errors.push({
          key: item.key,
          source_id: item.source_id,
          last_frame_idx: item.last_frame_idx,
          t_end: item.t_end,
          t_observed: item.t_observed,
          group: item.group,
          qa_bin: item.qa_bin,
          stage: item.stage,
          original_targets: item.targets,
          targets: state.corrections[item.key] || item.targets,
          note,
        });
      }
    }
    const report = {
      schema: "tensile-blind-review-report/1",
      exported_at: new Date().toISOString(),
      dataset: {
        fold: PAYLOAD.fold,
        recent_k: PAYLOAD.recent_k,
        step: PAYLOAD.step,
        timeline_sha256: PAYLOAD.timeline_sha256,
        schedule_sha256: PAYLOAD.schedule_sha256,
        dataset_fingerprint: PAYLOAD.dataset_fingerprint,
        total_items: PAYLOAD.total_items,
      },
      summary: {
        total: summary.total,
        reviewed: summary.reviewed,
        pass: summary.pass,
        error: summary.error, corrected: summary.corrected,
        unreviewed: summary.unreviewed,
        groups: summary.groups,
      },
      green_bin_verdict: summary.greenVerdict,
      errors,
      decisions,
    };
    const blob = new Blob([JSON.stringify(report, null, 2) + "\\n"], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "audit-report.json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  $("btnPrev").addEventListener("click", () => stepRelative(-1));
  $("btnNext").addEventListener("click", () => stepRelative(1));
  $("btnAnim").addEventListener("click", toggleAnim);
  $("btnRestore").addEventListener("click", () => {
    const item = currentItem();
    if (!item) return;
    if (state.corrections[item.key]) state.edits[item.key] = item.targets;
    else delete state.edits[item.key];
    renderAndSave();
  });
  $("btnAnimPause").addEventListener("click", () => {
    animPaused = !animPaused;
    setAnimMode(animMode);
  });
  $("animSlider").addEventListener("input", ev => {
    animPaused = true;
    stopAnimTimer();
    $("btnAnimPause").textContent = "播放";
    drawAnimFrame(Number(ev.target.value));
  });
  pass.addEventListener("click", markPass);
  $("btnError").addEventListener("click", markError);
  $("btnClearDecision").addEventListener("click", clearCurrentDecision);
  $("btnJumpUnreviewed").addEventListener("click", jumpNextUnreviewedAny);
  $("btnExport").addEventListener("click", exportReport);
  $("filterSelect").addEventListener("change", ev => {
    pinnedKey = null;
    filterMode = ev.target.value;
    ev.target.blur();
    renderAndSave();
  });
  note.addEventListener("input", () => {
    const item = currentItem();
    if (!item) return;
    if (note.value) state.notes[item.key] = note.value;
    else delete state.notes[item.key];
    if (PAYLOAD.server_mode) enqueue("PUT", "decisions/" + encodeURIComponent(item.key), {note:note.value}, true);
    else saveState();
    $("btnClearDecision").disabled = !state.decisions[item.key] && !note.value && !changed(item);
  });
  $("btnReset").addEventListener("click", () => { $("resetConfirm").hidden = false; });
  $("btnResetNo").addEventListener("click", () => { $("resetConfirm").hidden = true; });
  $("btnResetYes").addEventListener("click", () => {
    $("resetConfirm").hidden = true;
    pinnedKey = null;
    try { window.localStorage.removeItem(storageKey); } catch { storageDegraded = true; }
    state = {...defaultState(), preferAnim, server: !!PAYLOAD.server_mode, pending:state.pending};
    if (PAYLOAD.server_mode) enqueue("POST", "reset");
    filterMode = $("filterSelect").value = "all";
    renderAndSave();
  });

  document.addEventListener("keydown", ev => {
    const active = document.activeElement;
    if (ev.repeat || ev.ctrlKey || ev.metaKey) return;
    if (ev.altKey && (ev.key === "ArrowUp" || ev.key === "ArrowDown")) {
      ev.preventDefault();
      stepRelative(ev.key === "ArrowUp" ? -1 : 1);
      return;
    }
    if (ev.altKey || ev.isComposing) return;
    if (active?.tagName === "INPUT" && active.type === "range") {
      if (ev.key === "Escape") { active.blur(); return; }
    } else if (["TEXTAREA", "INPUT", "SELECT"].includes(active?.tagName) || active?.isContentEditable) {
      if (ev.key === "Escape") active.blur();
      return;
    }
    const key = ev.key.toLowerCase();
    if (!["1", "2", "p", "w", "s"].includes(key)) return;
    ev.preventDefault();
    if (key === "1") markPass();
    else if (key === "2") markError();
    else if (key === "p") toggleAnim();
    else stepRelative(key === "w" ? -1 : 1);
  });

__SERVER_JS__
  render();
})();
</script>
</body>
</html>
"""


def render_grid_review_4x4_html(payload: dict) -> str:
    """Include the HTTP client only for the locally served viewer."""
    template = _HTML_TEMPLATE.replace("__SERVER_JS__", _SERVER_JS if payload.get("server_mode") else "")
    return template.replace("__PAYLOAD_JSON__", _safe_inline_json(payload))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True, help="Directory with JSONL files and 4x4 collages")
    parser.add_argument("--timeline", type=Path, required=True, help="Reviewed source timeline JSON")
    parser.add_argument("--output", type=Path, default=None, help="Output HTML path (default: <review-dir>/grid_review_4x4.html)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="Serve the viewer with automatic local persistence")
    mode.add_argument("--apply-decisions", type=Path, help="Apply a v2 review ledger")
    parser.add_argument("--apply-output-dir", type=Path)
    parser.add_argument("--decisions-path", type=Path, help="Server ledger path (default: review_decisions.json)")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args(argv)
    if bool(args.apply_decisions) != bool(args.apply_output_dir):
        parser.error("--apply-decisions and --apply-output-dir must be supplied together")
    if args.decisions_path and not args.serve:
        parser.error("--decisions-path requires --serve")
    if args.output and (args.serve or args.apply_decisions):
        parser.error("--output is for offline HTML only")
    if args.serve:
        import uvicorn

        app = create_app(args.review_dir, args.timeline, args.decisions_path)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    if args.apply_decisions:
        report = apply_decisions(args.review_dir, args.timeline, args.apply_decisions, args.apply_output_dir)
        print(json.dumps(report, ensure_ascii=False))
        return 0

    raw_output = args.output if args.output is not None else (args.review_dir / "grid_review_4x4.html")
    safe_output = _safe_destination(raw_output, args.review_dir, args.timeline)

    payload = load_review_items(args.review_dir, args.timeline, output_path=safe_output)
    html = render_grid_review_4x4_html(payload)

    safe_output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=safe_output.parent) as staging:
        tmp_path = Path(staging) / "grid_review_4x4.html"
        tmp_path.write_text(html, encoding="utf-8")
        tmp_path.replace(safe_output)

    counts = payload["group_counts"]
    print(
        f"Generated {safe_output} ({payload['total_items']} items: "
        f"val={counts['val_all_review']}, yellow_high={counts['train_yellow_high_risk']}, "
        f"green={counts['train_green_bin']}, yellow_audit={counts['train_yellow_audit_only']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
