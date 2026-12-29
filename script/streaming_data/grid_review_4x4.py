"""Generate a zero-backend, single-file offline HTML 4x4 grid review viewer (`grid_review_4x4.html`).

Run with:
  .venv/bin/python -m script.streaming_data.grid_review_4x4 \
    --review-dir audits/phase1-review-fold0-r4 \
    --timeline audits/phase1-timeline/dev-timeline-v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.parse import quote

from PIL import Image

from script.checks.output_guard import assert_safe_output_path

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


def _safe_inline_json(payload: dict) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return (
        encoded.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TensileAgent 4×4 多框审查台</title>
<style>
:root {
  color-scheme: dark;
  --bg: #131517;
  --panel: #1b1e21;
  --raised: #24282c;
  --edge: #32373d;
  --ink: #eceff2;
  --dim: #9aa3ad;
  --green: #69c99b;
  --amber: #e2b15b;
  --red: #ef7d75;
  --blue: #7ab8eb;
  --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body { height: 100%; margin: 0; }
body {
  display: grid;
  grid-template-rows: auto auto minmax(0, 1fr);
  background: var(--bg);
  color: var(--ink);
  font: 13px/1.45 -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
  font-variant-numeric: tabular-nums;
  overflow: hidden;
}
button, select, textarea, input {
  font: inherit;
  color: inherit;
  border: 1px solid var(--edge);
  border-radius: 6px;
}
button, select {
  background: var(--raised);
  padding: 5px 10px;
  cursor: pointer;
}
button:hover:not(:disabled), select:hover { background: #2e3338; border-color: #4b525a; }
button:disabled { opacity: 0.4; cursor: not-allowed; }
:focus-visible { outline: 2px solid var(--blue); outline-offset: 1px; }
textarea {
  width: 100%;
  min-height: 76px;
  resize: vertical;
  background: #121416;
  padding: 8px 10px;
  line-height: 1.45;
}
kbd {
  display: inline-block;
  padding: 1px 5px;
  border: 1px solid #484f57;
  border-radius: 4px;
  background: #16181a;
  font: 11px var(--mono);
  color: var(--dim);
}
.mono { font-family: var(--mono); }
.dim { color: var(--dim); }
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
  padding: 10px 16px;
  background: var(--panel);
  border-bottom: 1px solid var(--edge);
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-right: auto;
}
.brand h1 { margin: 0; font-size: 15px; font-weight: 650; }
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--edge);
  background: #151719;
  font-size: 12px;
}
.pill.ok { border-color: rgba(105,201,155,0.5); color: var(--green); }
.pill.warn { border-color: rgba(226,177,91,0.55); color: var(--amber); }
.pill.danger { border-color: rgba(239,125,117,0.7); color: var(--red); background: rgba(239,125,117,0.12); }
.header-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.btn-primary { background: #26483b; border-color: #3f7a62; color: #dcf7ea; font-weight: 600; }
.btn-primary:hover:not(:disabled) { background: #2e5949; }
.btn-pass { background: #204033; border-color: #3f7a62; color: var(--green); font-weight: 600; }
.btn-pass:hover:not(:disabled) { background: #285241; }
.btn-err { background: #442321; border-color: #82403c; color: var(--red); font-weight: 600; }
.btn-err:hover:not(:disabled) { background: #592b28; }
.btn-danger { background: #4d1f1d; border-color: #a54843; color: #ffd4d1; font-weight: 600; }
.tabs-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 16px;
  background: #171a1d;
  border-bottom: 1px solid var(--edge);
  overflow-x: auto;
}
.tabs { display: flex; gap: 6px; flex-wrap: wrap; }
.tab-btn {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 11px;
  background: #1d2024;
  border: 1px solid var(--edge);
  font-size: 12.5px;
}
.tab-btn[aria-selected="true"] {
  background: #2b333b;
  border-color: var(--blue);
  color: #ffffff;
  font-weight: 600;
}
.tab-count { font: 11.5px var(--mono); color: var(--dim); }
.tab-err { font: 11px var(--mono); color: var(--red); }
.filter-bar { display: flex; align-items: center; gap: 8px; flex: none; }
.workspace {
  min-height: 0;
  display: grid;
  grid-template-columns: minmax(0, 1fr) clamp(340px, 31vw, 460px);
  gap: 1px;
  background: var(--edge);
}
.stage-col {
  min-width: 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  background: #0e1012;
}
.banner {
  padding: 9px 14px;
  font-size: 12.5px;
  border-bottom: 1px solid var(--edge);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.banner.ok { background: rgba(105,201,155,0.12); color: #bff2d8; border-bottom-color: rgba(105,201,155,0.35); }
.banner.warn { background: rgba(226,177,91,0.14); color: #f7deb0; border-bottom-color: rgba(226,177,91,0.4); }
.banner.danger { background: rgba(239,125,117,0.16); color: #ffd4d1; border-bottom-color: rgba(239,125,117,0.5); }
.banner-errors { display: flex; flex-wrap: wrap; gap: 6px; }
.banner-link {
  padding: 2px 7px;
  font: 11.5px var(--mono);
  background: rgba(0,0,0,0.28);
  border-color: currentColor;
}
.canvas-wrap {
  flex: 1;
  min-height: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 12px;
  overflow: auto;
}
.canvas-wrap img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
  border: 1px solid #2b3036;
  border-radius: 4px;
  background: #181a1c;
}
.img-fallback {
  padding: 18px;
  border: 1px dashed var(--red);
  border-radius: 6px;
  color: var(--red);
  max-width: 560px;
}
.nav-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 9px 14px;
  background: var(--panel);
  border-top: 1px solid var(--edge);
}
.side-col {
  min-width: 0;
  min-height: 0;
  overflow: auto;
  background: var(--panel);
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.card {
  background: #16181b;
  border: 1px solid var(--edge);
  border-radius: 8px;
  padding: 11px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.card h2 {
  margin: 0;
  font-size: 12.5px;
  font-weight: 650;
  color: var(--dim);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.meta-grid {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 5px 12px;
  font-size: 12.5px;
}
.meta-grid dt { color: var(--dim); }
.meta-grid dd { margin: 0; word-break: break-word; }
.action-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.action-row .full { grid-column: 1 / -1; }
.status-badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 600;
}
.status-unreviewed { background: #262a2f; color: var(--dim); }
.status-pass { background: rgba(105,201,155,0.18); color: var(--green); }
.status-error { background: rgba(239,125,117,0.2); color: var(--red); }
.aux-list {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.aux-chip {
  padding: 5px 8px;
  border-radius: 5px;
  border: 1px solid var(--edge);
  background: #1d2024;
  font-size: 12px;
}
.aux-chip.pos { border-color: rgba(226,177,91,0.65); background: rgba(226,177,91,0.13); color: #f6d598; }
.aux-chip.masked { opacity: 0.65; border-style: dashed; }
.hotkeys { font-size: 11.5px; color: var(--dim); line-height: 1.7; }
.confirm-bar {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 6px;
  border: 1px solid rgba(239,125,117,0.6);
  border-radius: 6px;
  background: rgba(239,125,117,0.1);
}
@media (max-width: 960px) {
  body { overflow: auto; height: auto; }
  .workspace { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>TensileAgent 4×4 多框审查台</h1>
    <span id="metaPill" class="pill mono"></span>
    <span id="overallPill" class="pill mono"></span>
    <span id="greenPill" class="pill mono"></span>
    <span id="storageWarn" class="pill warn" hidden></span>
  </div>
  <div class="header-actions">
    <button id="btnExport" type="button" class="btn-primary">导出 audit-report.json</button>
    <button id="btnReset" type="button">重置进度</button>
    <span id="resetConfirm" class="confirm-bar" hidden>
      <span style="font-size:12px;color:var(--red)">确认清空所有标注与备注？</span>
      <button id="btnResetYes" type="button" class="btn-danger">确认清空</button>
      <button id="btnResetNo" type="button">取消</button>
    </span>
  </div>
</header>

<div class="tabs-bar">
  <div id="groupTabs" class="tabs" role="tablist"></div>
  <div class="filter-bar">
    <label for="filterSelect" class="dim" style="font-size:12px">筛选</label>
    <select id="filterSelect">
      <option value="all">全部</option>
      <option value="unreviewed">未审</option>
      <option value="pass">已通过</option>
      <option value="error">有误</option>
    </select>
    <button id="btnJumpUnreviewed" type="button">下一未审</button>
  </div>
</div>

<main class="workspace">
  <section class="stage-col">
    <div id="greenBanner" class="banner" hidden>
      <div id="greenBannerText"></div>
      <div id="greenBannerErrors" class="banner-errors"></div>
    </div>
    <div class="canvas-wrap">
      <img id="collageImg" alt="4×4 多框拼图">
      <div id="imgFallback" class="img-fallback" hidden></div>
    </div>
    <div class="nav-bar">
      <div style="display:flex;align-items:center;gap:8px">
        <button id="btnPrev" type="button">上一条 <kbd>←</kbd></button>
        <button id="btnNext" type="button">下一条 <kbd>→</kbd></button>
      </div>
      <div id="navPosition" class="mono dim"></div>
    </div>
  </section>

  <aside class="side-col">
    <section class="card">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
        <h2>揭晓前可见信息</h2>
        <span id="decisionBadge" class="status-badge status-unreviewed"></span>
      </div>
      <dl id="preMetaList" class="meta-grid"></dl>
    </section>

    <section class="card">
      <h2>审核操作</h2>
      <div class="action-row">
        <button id="btnReveal" type="button" class="full btn-primary">揭晓 4 头真值 <kbd>Space</kbd></button>
        <button id="btnPass" type="button" class="btn-pass">通过 <kbd>1</kbd></button>
        <button id="btnError" type="button" class="btn-err">有误并记备注 <kbd>2</kbd></button>
        <button id="btnClearDecision" type="button" class="full">清除当前判定</button>
      </div>
      <label for="noteInput" class="dim" style="font-size:12px">错误备注（实时写入本地缓存，Esc 退出输入恢复快捷键）</label>
      <textarea id="noteInput" placeholder="发现误标、漏标、边界帧偏移或异常未覆盖时在此记录原因…"></textarea>
    </section>

    <section id="answerPanel" class="card" hidden>
      <h2>揭晓后 Ground Truth（四头 + 阶段）</h2>
      <dl id="answerMetaList" class="meta-grid"></dl>
      <div id="auxList" class="aux-list"></div>
    </section>

    <section class="card">
      <h2>快捷键</h2>
      <div class="hotkeys">
        <div><kbd>Space</kbd> 揭晓当前样本 4 头真值与阶段</div>
        <div><kbd>1</kbd> 标记通过并自动跳转下一未审样本</div>
        <div><kbd>2</kbd> 标记有误并聚焦备注输入框</div>
        <div><kbd>←</kbd> / <kbd>→</kbd> 切换上一条 / 下一条</div>
        <div><kbd>Esc</kbd> 退出备注输入框以恢复快捷键</div>
      </div>
    </section>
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
  let memoryFallback = null;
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
          if (itemByKey.has(k) && (v === "pass" || v === "error")) {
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
        notes: cleanNotes,
        revealed: cleanRevealed,
        updatedAt: parsed.updatedAt || null,
      };
    } catch (err) {
      storageDegraded = true;
      return memoryFallback || base;
    }
  }

  let state = loadState();
  let filterMode = "all";
  let pinnedKey = null;

  function updateStorageWarning() {
    const warnEl = document.getElementById("storageWarn");
    if (storageDegraded) {
      warnEl.hidden = false;
      warnEl.textContent = "localStorage 不可用，暂存内存（刷新将丢失）";
    } else {
      warnEl.hidden = true;
      warnEl.textContent = "";
    }
  }

  function saveState() {
    state.updatedAt = new Date().toISOString();
    memoryFallback = state;
    try {
      window.localStorage.setItem(storageKey, JSON.stringify(state));
      storageDegraded = false;
    } catch (err) {
      storageDegraded = true;
    }
    updateStorageWarning();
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

  function currentItem() {
    const list = filteredItemsForGroup(state.activeGroup);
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
    let totalError = 0;
    for (const g of PAYLOAD.group_order) {
      const list = groupItems.get(g) || [];
      let pass = 0;
      let error = 0;
      for (const it of list) {
        const d = state.decisions[it.key];
        if (d === "pass") pass += 1;
        else if (d === "error") error += 1;
      }
      const reviewed = pass + error;
      groups[g] = {
        total: list.length,
        reviewed,
        pass,
        error,
        unreviewed: list.length - reviewed,
      };
      totalReviewed += reviewed;
      totalPass += pass;
      totalError += error;
    }
    const greenList = groupItems.get("train_green_bin") || [];
    const greenStats = groups.train_green_bin || { total: 0, reviewed: 0, pass: 0, error: 0 };
    const greenErrors = greenList.filter((it) => state.decisions[it.key] === "error");
    const plan = PAYLOAD.green_sample_plan || {};
    const primaryKeys = Array.isArray(plan.primary_keys) ? plan.primary_keys : [];
    const expandKeys = Array.isArray(plan.expand_keys) ? plan.expand_keys : [];
    const primaryReviewedN = greenStats.total > 0
      ? primaryKeys.filter((k) => state.decisions[k] === "pass" || state.decisions[k] === "error").length
      : null;
    const expandedReviewedN = greenStats.total > 0
      ? expandKeys.filter((k) => state.decisions[k] === "pass" || state.decisions[k] === "error").length
      : null;
    const greenVerdict = greenStats.total > 0
      ? evaluateGreenBinVerdict(
          greenStats.total,
          greenStats.reviewed,
          greenStats.error,
          primaryReviewedN,
          expandedReviewedN,
        )
      : null;
    const primaryTarget = typeof plan.primary_n === "number" ? plan.primary_n : Math.min(59, greenStats.total);
    const expandTarget = typeof plan.expand_n === "number" ? plan.expand_n : Math.min(118, greenStats.total);
    let nonSampleWarning = null;
    if (greenStats.total >= 59 && greenVerdict) {
      if (
        greenStats.error === 0 &&
        primaryReviewedN !== null &&
        primaryReviewedN < primaryTarget &&
        greenStats.reviewed > primaryReviewedN
      ) {
        nonSampleWarning =
          "注意：当前仅在指定随机必审前 " + primaryTarget + " 条中完成 " + primaryReviewedN + " 条，另有 " +
          (greenStats.reviewed - primaryReviewedN) + " 条非必审样本不能替代必审抽样。";
      } else if (
        greenStats.error === 1 &&
        greenStats.total >= 118 &&
        expandedReviewedN !== null &&
        expandedReviewedN < expandTarget &&
        greenStats.reviewed > expandedReviewedN
      ) {
        nonSampleWarning =
          "注意：当前仅在指定随机扩抽前 " + expandTarget + " 条中完成 " + expandedReviewedN + " 条，另有 " +
          (greenStats.reviewed - expandedReviewedN) + " 条非扩抽样本不能替代扩抽覆盖。";
      }
    }
    return {
      total: PAYLOAD.total_items,
      reviewed: totalReviewed,
      pass: totalPass,
      error: totalError,
      unreviewed: PAYLOAD.total_items - totalReviewed,
      groups,
      greenVerdict,
      greenErrors,
      nonSampleWarning,
    };
  }

  function appendMetaRow(dl, label, value) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    dl.appendChild(dt);
    dl.appendChild(dd);
  }

  function formatLabel(value) {
    if (value === -100) return "-100 (ignore)";
    if (value === null || value === undefined) return "null";
    if (typeof value === "boolean") return value ? "true" : "false";
    return String(value);
  }

  function formatTimestampSummary(item) {
    const ts = item.frame_timestamps || [];
    if (!ts.length) return String(item.frame_count) + " 帧";
    const first = Number(ts[0]).toFixed(3);
    const last = Number(ts[ts.length - 1]).toFixed(3);
    return item.frame_count + " 帧 · " + first + " s → " + last + " s";
  }

  function renderVerdictBanner(summary) {
    const greenPill = document.getElementById("greenPill");
    const banner = document.getElementById("greenBanner");
    const bannerText = document.getElementById("greenBannerText");
    const bannerErrors = document.getElementById("greenBannerErrors");
    bannerErrors.textContent = "";

    const v = summary.greenVerdict;
    if (!v) {
      greenPill.textContent = "绿筐: 无样本";
      greenPill.className = "pill mono";
      banner.hidden = true;
      return;
    }

    const status = v.status;
    const slotSuffix = v.total_n >= 59 && v.primary_reviewed_n != null
      ? " · 必审 " + v.primary_reviewed_n + "/" + Math.min(59, v.total_n) +
        (v.error_count === 1 && v.total_n >= 118 && v.expanded_reviewed_n != null
          ? " · 扩抽 " + v.expanded_reviewed_n + "/118"
          : "")
      : "";
    greenPill.textContent = "绿筐 " + v.reviewed_n + "/" + v.total_n + " (错 " + v.error_count + ")" + slotSuffix + " · " + status;

    let cls = "ok";
    let msg = "";
    if (status === "FUSE_TRIPPED_FIX_TIMELINE") {
      cls = "danger";
      msg = "熔断触发（绿筐错误 >= 2，当前 " + v.error_count + "/" + v.reviewed_n + "）：停止继续放行，请回到 timeline_annotator 修正时间轴并重生成。";
    } else if (status === "REVIEW_1_ERROR_FIX_REQUIRED") {
      cls = "warn";
      msg = "小绿筐全审完且有 1 条错误（" + v.reviewed_n + "/" + v.total_n + "，总样本 < 118 无法扩抽）：须先修正以下错误样本时间轴。";
    } else if (status === "PASS_FULL_AUDIT") {
      cls = "ok";
      msg = "小绿筐全审通过（" + v.reviewed_n + "/" + v.total_n + " 零错误 · PASS_FULL_AUDIT）。";
    } else if (status === "PASS" || status === "PASS_EXPANDED") {
      cls = "ok";
      msg = "绿筐验收通过（" + v.reviewed_n + "/" + v.total_n + slotSuffix + " · 错 " + v.error_count + " · " + status + "）。";
    } else if (status === "EXPAND_TO_118") {
      cls = "warn";
      msg = v.total_n < 118
        ? "绿筐发现 1 条错误，总样本不足 118 须全审且零新增错误（当前 " + v.reviewed_n + "/" + v.total_n + "）。"
        : "绿筐发现 1 条错误，需扩抽覆盖随机前 118 条且零新增错误（当前扩抽 " +
          (v.expanded_reviewed_n != null ? v.expanded_reviewed_n : v.reviewed_n) + "/118）。";
    } else if (status === "CONTINUE_FULL_AUDIT") {
      cls = v.error_count > 0 ? "warn" : "ok";
      msg = v.error_count > 0
        ? "小绿筐全审进行中（" + v.reviewed_n + "/" + v.total_n + "，已发现 1 条错误警告，再错 1 条即熔断）。"
        : "小绿筐全审进行中（" + v.reviewed_n + "/" + v.total_n + "，0 错误，目标全审通过）。";
    } else {
      cls = summary.nonSampleWarning ? "warn" : "ok";
      msg = "绿筐抽审进行中（必审 " + (v.primary_reviewed_n != null ? v.primary_reviewed_n : v.reviewed_n) +
        "/" + Math.min(59, v.total_n) + " · " + status + "）。";
    }
    if (summary.nonSampleWarning) {
      msg = msg + " " + summary.nonSampleWarning;
    }

    greenPill.className = "pill mono " + cls;
    const showBanner = state.activeGroup === "train_green_bin" || status === "FUSE_TRIPPED_FIX_TIMELINE" || status === "REVIEW_1_ERROR_FIX_REQUIRED" || v.error_count > 0 || Boolean(summary.nonSampleWarning);
    banner.hidden = !showBanner;
    banner.className = "banner " + cls;
    bannerText.textContent = msg;

    for (const errItem of summary.greenErrors) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "banner-link";
      btn.textContent = errItem.source_id + " #" + errItem.last_frame_idx;
      btn.addEventListener("click", () => {
        pinnedKey = null;
        filterMode = "all";
        document.getElementById("filterSelect").value = "all";
        state.activeGroup = errItem.group;
        state.activeKey = errItem.key;
        saveState();
        render();
      });
      bannerErrors.appendChild(btn);
    }
  }

  function renderTabs(summary) {
    const tabsEl = document.getElementById("groupTabs");
    tabsEl.textContent = "";
    for (const g of PAYLOAD.group_order) {
      const st = summary.groups[g];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tab-btn";
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", state.activeGroup === g ? "true" : "false");

      const title = document.createElement("span");
      title.textContent = PAYLOAD.group_labels[g] || g;
      const count = document.createElement("span");
      count.className = "tab-count";
      count.textContent = st.reviewed + "/" + st.total;
      btn.appendChild(title);
      btn.appendChild(count);

      if (st.error > 0) {
        const err = document.createElement("span");
        err.className = "tab-err";
        err.textContent = "错" + st.error;
        btn.appendChild(err);
      }

      btn.addEventListener("click", () => {
        pinnedKey = null;
        state.activeGroup = g;
        const nextList = filteredItemsForGroup(g);
        if (!nextList.some((it) => it.key === state.activeKey)) {
          const firstUnrev = nextList.find((it) => !state.decisions[it.key]);
          state.activeKey = (firstUnrev || nextList[0] || {}).key || null;
        }
        saveState();
        render();
      });
      tabsEl.appendChild(btn);
    }
  }

  function renderAnswerPanel(item, isRevealed) {
    const panel = document.getElementById("answerPanel");
    const dl = document.getElementById("answerMetaList");
    const auxList = document.getElementById("auxList");
    dl.textContent = "";
    auxList.textContent = "";
    if (!item || !isRevealed) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;
    const t = item.targets || {};
    appendMetaRow(dl, "stage", formatLabel(item.stage));
    appendMetaRow(dl, "pre_fracture_warning", formatLabel(t.is_pre_fracture_warning));
    appendMetaRow(dl, "head_state", formatLabel(t.head_state));
    appendMetaRow(dl, "head_mode", formatLabel(t.head_mode));
    appendMetaRow(dl, "head_site", formatLabel(t.head_site));
    appendMetaRow(dl, "authoritative_mode", formatLabel(item.authoritative_mode));
    if (item.authoritative_site !== undefined && item.authoritative_site !== null) {
      appendMetaRow(dl, "authoritative_site", formatLabel(item.authoritative_site));
    }
    appendMetaRow(dl, "t_frac_post", item.t_frac_post != null ? Number(item.t_frac_post).toFixed(3) + " s" : "null");
    appendMetaRow(dl, "reference", item.reference ? JSON.stringify(item.reference) : "null");

    const aux = Array.isArray(t.head_aux) ? t.head_aux : [];
    const mask = Array.isArray(t.aux_mask) ? t.aux_mask : [];
    for (let i = 0; i < AUX_NAMES.length; i += 1) {
      const chip = document.createElement("div");
      const val = aux[i];
      const m = mask[i];
      chip.className = "aux-chip" + (val === 1 ? " pos" : "") + (m === 0 ? " masked" : "");
      chip.textContent = AUX_NAMES[i] + ": " + formatLabel(val) + " (mask=" + formatLabel(m) + ")";
      auxList.appendChild(chip);
    }
  }

  function render() {
    updateStorageWarning();
    const summary = computeSummary();
    document.getElementById("metaPill").textContent =
      "Fold " + String(PAYLOAD.fold ?? "-") + " · recent_k=" + String(PAYLOAD.recent_k ?? "-");
    document.getElementById("overallPill").textContent =
      "总进度 " + summary.reviewed + "/" + summary.total + " (通过 " + summary.pass + " · 误 " + summary.error + ")";

    renderVerdictBanner(summary);
    renderTabs(summary);

    const list = filteredItemsForGroup(state.activeGroup);
    const item = currentItem();
    const idx = item ? list.findIndex((it) => it.key === item.key) : -1;

    const imgEl = document.getElementById("collageImg");
    const fallbackEl = document.getElementById("imgFallback");
    const preDl = document.getElementById("preMetaList");
    preDl.textContent = "";

    const badge = document.getElementById("decisionBadge");
    const noteEl = document.getElementById("noteInput");
    const btnReveal = document.getElementById("btnReveal");
    const btnPass = document.getElementById("btnPass");
    const btnError = document.getElementById("btnError");
    const btnClear = document.getElementById("btnClearDecision");

    document.getElementById("btnPrev").disabled = idx <= 0;
    document.getElementById("btnNext").disabled = idx < 0 || idx >= list.length - 1;
    document.getElementById("navPosition").textContent =
      item ? (idx + 1) + " / " + list.length + " · " + item.key : "当前筛选下无样本 (0 / 0)";

    if (!item) {
      imgEl.hidden = true;
      imgEl.removeAttribute("src");
      fallbackEl.hidden = false;
      fallbackEl.textContent = "当前分组与筛选条件下没有匹配样本，请切换筛选或分组。";
      badge.className = "status-badge status-unreviewed";
      badge.textContent = "无样本";
      noteEl.value = "";
      noteEl.disabled = true;
      btnReveal.disabled = true;
      btnPass.disabled = true;
      btnError.disabled = true;
      btnClear.disabled = true;
      renderAnswerPanel(null, false);
      return;
    }

    noteEl.disabled = false;
    btnReveal.disabled = false;
    btnPass.disabled = false;
    btnError.disabled = false;

    fallbackEl.hidden = true;
    fallbackEl.textContent = "";
    imgEl.hidden = false;
    imgEl.onerror = () => {
      imgEl.hidden = true;
      fallbackEl.hidden = false;
      fallbackEl.textContent = "拼图加载失败：" + item.img_src;
    };
    imgEl.onload = () => {
      fallbackEl.hidden = true;
      imgEl.hidden = false;
    };
    if (imgEl.getAttribute("src") !== item.img_src) {
      imgEl.src = item.img_src;
    }
    imgEl.alt = item.source_id + " frame #" + item.last_frame_idx;

    appendMetaRow(preDl, "分组", PAYLOAD.group_labels[item.group] || item.group);
    if (item.group === "train_green_bin" && item.sample_slot != null) {
      const gTotal = (summary.groups.train_green_bin || {}).total || 0;
      let slotText;
      if (gTotal < 59) {
        slotText = "全审 #" + item.sample_slot + "/" + gTotal;
      } else if (item.sample_slot <= 59) {
        slotText = "随机必审 #" + item.sample_slot + "/59";
      } else if (item.sample_slot <= 118) {
        slotText = gTotal < 118
          ? "扩抽全审 #" + item.sample_slot + "/" + gTotal
          : "扩抽 #" + item.sample_slot + "/118";
      } else {
        slotText = "非必审 #" + item.sample_slot + "/" + gTotal;
      }
      appendMetaRow(preDl, "绿筐抽样序", slotText);
    }
    appendMetaRow(preDl, "列表序号", (idx + 1) + " / " + list.length);
    appendMetaRow(preDl, "source_id", item.source_id);
    appendMetaRow(preDl, "last_frame_idx", "#" + item.last_frame_idx);
    appendMetaRow(preDl, "t_end / t_observed",
      Number(item.t_end).toFixed(3) + " s / " +
      (item.t_observed != null ? Number(item.t_observed).toFixed(3) + " s" : "-"));
    appendMetaRow(preDl, "材料类型", String(item.material_type) + " (is_composite=" + String(item.is_composite) + ")");
    appendMetaRow(preDl, "帧窗摘要", formatTimestampSummary(item));

    const dec = state.decisions[item.key] || null;
    if (dec === "pass") {
      badge.className = "status-badge status-pass";
      badge.textContent = "已标记：通过";
    } else if (dec === "error") {
      badge.className = "status-badge status-error";
      badge.textContent = "已标记：有误";
    } else {
      badge.className = "status-badge status-unreviewed";
      badge.textContent = "未审";
    }
    btnClear.disabled = !dec && !state.notes[item.key];

    const isRevealed = state.revealed[item.key] === true;
    btnReveal.textContent = isRevealed ? "已揭晓 4 头真值 (Space)" : "揭晓 4 头真值 (Space)";
    renderAnswerPanel(item, isRevealed);

    const savedNote = state.notes[item.key] || "";
    if (noteEl.value !== savedNote) {
      noteEl.value = savedNote;
    }
  }

  function stepRelative(delta) {
    const list = filteredItemsForGroup(state.activeGroup);
    const item = currentItem();
    if (!item || list.length === 0) return;
    const idx = list.findIndex((it) => it.key === item.key);
    const nextIdx = Math.max(0, Math.min(list.length - 1, idx + delta));
    if (nextIdx !== idx) {
      pinnedKey = null;
      state.activeKey = list[nextIdx].key;
      saveState();
      render();
    }
  }

  function advanceToNextUnreviewed(fromKey, preList, preIdx) {
    const list = Array.isArray(preList) ? preList : filteredItemsForGroup(state.activeGroup);
    if (!list.length) {
      state.activeKey = null;
      return;
    }
    const idx = typeof preIdx === "number" && preIdx >= 0
      ? preIdx
      : Math.max(0, list.findIndex((it) => it.key === fromKey));
    for (let i = idx + 1; i < list.length; i += 1) {
      if (!state.decisions[list[i].key]) {
        state.activeKey = list[i].key;
        return;
      }
    }
    for (let i = 0; i < idx; i += 1) {
      if (!state.decisions[list[i].key]) {
        state.activeKey = list[i].key;
        return;
      }
    }
    if (filterMode === "unreviewed") {
      state.activeKey = null;
    } else if (idx + 1 < list.length) {
      state.activeKey = list[idx + 1].key;
    }
  }

  function doReveal() {
    const item = currentItem();
    if (!item) return;
    state.revealed[item.key] = true;
    saveState();
    render();
  }

  function markPass() {
    const preList = filteredItemsForGroup(state.activeGroup);
    const item = currentItem();
    if (!item) return;
    const key = item.key;
    const preIdx = preList.findIndex((it) => it.key === key);
    pinnedKey = null;
    state.decisions[key] = "pass";
    advanceToNextUnreviewed(key, preList, preIdx);
    saveState();
    render();
  }

  function markError() {
    const item = currentItem();
    if (!item) return;
    pinnedKey = item.key;
    state.decisions[item.key] = "error";
    saveState();
    render();
    document.getElementById("noteInput").focus();
  }

  function clearCurrentDecision() {
    const item = currentItem();
    if (!item) return;
    pinnedKey = null;
    delete state.decisions[item.key];
    delete state.notes[item.key];
    saveState();
    render();
  }

  function jumpNextUnreviewedAny() {
    const currentList = groupItems.get(state.activeGroup) || [];
    const curIdx = Math.max(-1, currentList.findIndex((it) => it.key === state.activeKey));
    for (let i = curIdx + 1; i < currentList.length; i += 1) {
      if (!state.decisions[currentList[i].key]) {
        pinnedKey = null;
        filterMode = "all";
        document.getElementById("filterSelect").value = "all";
        state.activeKey = currentList[i].key;
        saveState();
        render();
        return;
      }
    }
    for (const g of PAYLOAD.group_order) {
      const list = groupItems.get(g) || [];
      const hit = list.find((it) => !state.decisions[it.key]);
      if (hit) {
        pinnedKey = null;
        filterMode = "all";
        document.getElementById("filterSelect").value = "all";
        state.activeGroup = g;
        state.activeKey = hit.key;
        saveState();
        render();
        return;
      }
    }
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
          note,
          revealed: state.revealed[item.key] === true,
          source_id: item.source_id,
          last_frame_idx: item.last_frame_idx,
          group: item.group,
        };
      }
      if (dec === "error") {
        errors.push({
          key: item.key,
          source_id: item.source_id,
          last_frame_idx: item.last_frame_idx,
          t_end: item.t_end,
          t_observed: item.t_observed,
          group: item.group,
          qa_bin: item.qa_bin,
          stage: item.stage,
          targets: item.targets,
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
        error: summary.error,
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

  document.getElementById("btnPrev").addEventListener("click", () => stepRelative(-1));
  document.getElementById("btnNext").addEventListener("click", () => stepRelative(1));
  document.getElementById("btnReveal").addEventListener("click", doReveal);
  document.getElementById("btnPass").addEventListener("click", markPass);
  document.getElementById("btnError").addEventListener("click", markError);
  document.getElementById("btnClearDecision").addEventListener("click", clearCurrentDecision);
  document.getElementById("btnJumpUnreviewed").addEventListener("click", jumpNextUnreviewedAny);
  document.getElementById("btnExport").addEventListener("click", exportReport);

  document.getElementById("filterSelect").addEventListener("change", (ev) => {
    pinnedKey = null;
    filterMode = ev.target.value;
    render();
  });

  document.getElementById("noteInput").addEventListener("input", (ev) => {
    const item = currentItem();
    if (!item) return;
    const val = ev.target.value;
    if (val) {
      state.notes[item.key] = val;
    } else {
      delete state.notes[item.key];
    }
    saveState();
    document.getElementById("btnClearDecision").disabled = !state.decisions[item.key] && !val;
  });

  const btnReset = document.getElementById("btnReset");
  const resetConfirm = document.getElementById("resetConfirm");
  btnReset.addEventListener("click", () => {
    resetConfirm.hidden = false;
  });
  document.getElementById("btnResetNo").addEventListener("click", () => {
    resetConfirm.hidden = true;
  });
  document.getElementById("btnResetYes").addEventListener("click", () => {
    resetConfirm.hidden = true;
    pinnedKey = null;
    try {
      window.localStorage.removeItem(storageKey);
    } catch (err) {
      storageDegraded = true;
    }
    memoryFallback = null;
    state = defaultState();
    filterMode = "all";
    document.getElementById("filterSelect").value = "all";
    saveState();
    render();
  });

  document.addEventListener("keydown", (ev) => {
    const active = document.activeElement;
    const tag = active ? active.tagName : "";
    const editing = tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT" || (active && active.isContentEditable);
    if (ev.key === "Escape") {
      if (editing && active && typeof active.blur === "function") {
        active.blur();
      }
      return;
    }
    if (ev.repeat || editing || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.key === " " || ev.code === "Space") {
      ev.preventDefault();
      doReveal();
    } else if (ev.key === "1") {
      ev.preventDefault();
      markPass();
    } else if (ev.key === "2") {
      ev.preventDefault();
      markError();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stepRelative(-1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stepRelative(1);
    }
  });

  render();
})();
</script>
</body>
</html>
"""


def render_grid_review_4x4_html(payload: dict) -> str:
    """Render a zero-backend, zero-external-dep single-file 4x4 grid review HTML document."""
    return _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", _safe_inline_json(payload))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True, help="Directory with JSONL files and 4x4 collages")
    parser.add_argument("--timeline", type=Path, required=True, help="Reviewed source timeline JSON")
    parser.add_argument("--output", type=Path, default=None, help="Output HTML path (default: <review-dir>/grid_review_4x4.html)")
    args = parser.parse_args(argv)

    raw_output = args.output if args.output is not None else (args.review_dir / "grid_review_4x4.html")
    safe_output = assert_safe_output_path(raw_output)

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
