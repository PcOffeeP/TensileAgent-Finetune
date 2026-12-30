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
main { display:grid; grid-template-columns:minmax(0,1fr) clamp(360px,30vw,420px); min-height:0 }
section,aside { display:flex; flex-direction:column; min-height:0; min-width:0 }
.bar { height:46px; flex:none; gap:8px }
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
#answerPanel { font-size:15px }
.state,.pair,#auxList { border-top:1px solid var(--edge); padding:18px 0 }
.state,.pair,.aux { color:#c1c6c8 }
.state strong { font-size:18px; margin-left:8px }
strong { font-size:17px; font-weight:600; color:var(--ink) }
#warning { padding:1px 6px; border-left:2px solid var(--amber); background:#41382b; font-size:14px }
.pair,#auxList { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px 24px }
.pair strong { display:block; margin-top:6px }
.aux { display:flex; align-items:center; justify-content:space-between }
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
  .state,.pair,#auxList { padding:11px 0 }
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
    <option value="pass">通过</option><option value="error">标错</option>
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
      <div class="heading row"><h2>预期标签</h2><span id="decisionBadge" role="status"></span></div>
      <div id="answerPanel" hidden>
        <div class="state row">断裂状态<strong id="headState"></strong><b id="warning" class="warn" hidden>断前预警</b></div>
        <div class="pair">
          <div>断裂模式<strong id="headMode"></strong></div>
          <div>断裂位置<strong id="headSite"></strong></div>
        </div>
        <div id="auxList"></div>
      </div>
      <p id="scopeHint">审查重点：核对当前前缀实帧是否具备对应状态应有的视觉证据、有无严重遮挡，以及状态、预警、界面分离、视频异常是否一致；断裂模式沿用权威源表，不凭缩略图重判伸长量。</p>
    </div>
    <footer>
      <p id="storageWarn" class="warn" role="alert" hidden>本地存储不可用，刷新将丢失进度，请导出报告。</p>
      <div class="row"><label for="noteInput">备注</label><button id="btnClearDecision" class="quiet" title="清除本条审查结果和备注">清除</button></div>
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
    const greenStats = groups.train_green_bin || { total: 0, reviewed: 0, pass: 0, error: 0 };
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
    return {
      total: PAYLOAD.total_items,
      reviewed: totalReviewed,
      pass: totalPass,
      error: totalError,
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

  function renderLabels(item) {
    const t = item.targets;
    $("headState").textContent = t.head_state ?? "缺失";
    $("warning").hidden = t.is_pre_fracture_warning !== true;
    for (const [id, value] of [["headMode", t.head_mode], ["headSite", t.head_site]]) {
      $(id).className = value === -100 ? "dim" : "";
      $(id).textContent = value === -100 ? "忽略损失" : value ?? "缺失";
    }
    $("auxList").textContent = "";
    AUX_NAMES.forEach((name, i) => {
      const row = document.createElement("div");
      row.className = "aux";
      row.textContent = name;
      const label = row.appendChild(document.createElement("strong"));
      const mask = t.aux_mask?.[i], value = t.head_aux?.[i];
      label.textContent = mask === 0 ? "屏蔽" : mask !== 1 ? "缺失" : value === 1 ? "是" : value === 0 ? "否" : "缺失";
      label.className = mask === 0 ? "dim" : label.textContent === "否" ? "" : "warn";
      $("auxList").appendChild(row);
    });
  }

  let displayedItem;
  let image = null;
  let animMode = false;
  let animPaused = false;
  let animIdx = 0;
  let animTimer = null;

  function stopAnimTimer() {
    if (animTimer != null && typeof clearInterval === "function") clearInterval(animTimer);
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
    animMode = Boolean(enabled && displayedItem && image && !pass.disabled);
    stopAnimTimer();
    $("animCanvas").hidden = !animMode;
    $("animBar").hidden = !animMode;
    if (image && !pass.disabled) image.hidden = animMode;
    $("btnAnim").textContent = animMode ? "拼图 P" : "动图 P";
    $("btnAnimPause").textContent = animPaused ? "播放" : "暂停";
    if (animMode) {
      drawAnimFrame(animIdx);
      if (!animPaused && typeof setInterval === "function") {
        animTimer = setInterval(() => drawAnimFrame(animIdx + 1), 260);
      }
    }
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
    renderLabels(item);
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
      pass.disabled = false;
      $("btnAnim").disabled = false;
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
    badge.textContent = !item ? "无样本" : decision === "pass" ? "已通过" : decision === "error" ? "已标错" : "未审";
    badge.className = decision === "pass" ? "ok" : decision === "error" ? "error" : "dim";
    note.value = item ? state.notes[item.key] || "" : "";
    note.disabled = $("btnError").disabled = !item;
    $("btnClearDecision").disabled = !decision && !note.value;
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

  function markPass() {
    if (pass.disabled) return;
    // Capture the order before the decision removes this item from the filter.
    const list = filteredItemsForGroup(state.activeGroup);
    const idx = list.indexOf(currentItem(list));
    if (idx < 0) return;
    pinnedKey = null;
    state.decisions[list[idx].key] = "pass";
    const remaining = list.slice(idx + 1).concat(list.slice(0, idx));
    const next = remaining.find(it => !state.decisions[it.key]) || list[idx + 1];
    if (next) state.activeKey = next.key;
    else if (filterMode === "unreviewed") state.activeKey = null;
    renderAndSave();
  }

  function markError() {
    const item = currentItem();
    if (!item) return;
    pinnedKey = item.key;
    state.decisions[item.key] = "error";
    renderAndSave();
    note.focus();
  }

  function clearCurrentDecision() {
    const item = currentItem();
    if (!item) return;
    pinnedKey = null;
    delete state.decisions[item.key];
    delete state.notes[item.key];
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

  $("btnPrev").addEventListener("click", () => stepRelative(-1));
  $("btnNext").addEventListener("click", () => stepRelative(1));
  $("btnAnim").addEventListener("click", () => setAnimMode(!animMode));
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
    saveState();
    $("btnClearDecision").disabled = !state.decisions[item.key] && !note.value;
  });
  $("btnReset").addEventListener("click", () => { $("resetConfirm").hidden = false; });
  $("btnResetNo").addEventListener("click", () => { $("resetConfirm").hidden = true; });
  $("btnResetYes").addEventListener("click", () => {
    $("resetConfirm").hidden = true;
    pinnedKey = null;
    try { window.localStorage.removeItem(storageKey); } catch { storageDegraded = true; }
    state = defaultState();
    filterMode = $("filterSelect").value = "all";
    renderAndSave();
  });

  document.addEventListener("keydown", ev => {
    const active = document.activeElement;
    if (ev.isComposing || ev.repeat || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (active?.tagName === "INPUT" && active.type === "range") {
      if (ev.key === "Escape") { active.blur(); return; }
      if (ev.key === "p" || ev.key === "P") { ev.preventDefault(); if (!$("btnAnim").disabled) setAnimMode(!animMode); return; }
      return;
    }
    if (["TEXTAREA", "INPUT", "SELECT"].includes(active?.tagName) || active?.isContentEditable) {
      if (ev.key === "Escape") active.blur();
      return;
    }
    if (!["1", "2", "p", "P", "ArrowLeft", "ArrowRight"].includes(ev.key)) return;
    ev.preventDefault();
    if (ev.key === "1") markPass();
    else if (ev.key === "2") markError();
    else if (ev.key === "p" || ev.key === "P") { if (!$("btnAnim").disabled) setAnimMode(!animMode); }
    else stepRelative(ev.key === "ArrowLeft" ? -1 : 1);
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
