"""Automated three-width-band breakdown & multi-run comparison report CLI.

Strictly enforces ``docs/eval/eval-subset.md`` §1, §3, and §4:
- Partitions scored samples strictly by ``media.size_bucket`` (via
  ``script.five_label.five_label_eval.frames.size_bucket``: ``w_le_200``, ``w_200_400``,
  ``w_gt_400``) and keeps ``real`` and ``virtual`` source types separate.
- Reuses ``script.five_label.five_label_eval.score.aggregate`` directly on each band's
  sample subset without modifying ``score.py`` semantics.
- NEVER pools any label metric across width bands.
- Suppresses ratios when a band has ``sources < 3`` or ``clips == 0`` (reporting
  counts and individual candidate IDs instead).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

from .errors import InputError
from .frames import SIZE_BUCKET_SOURCE, size_bucket
from .score import FIELDS, STATUS as PREDICTION_STATUSES, aggregate, read_json

REPORT_SCHEMA = "five-label-width-band-report/1"
WIDTH_BANDS = ("w_le_200", "w_200_400", "w_gt_400")
WIDTH_BAND_RANGES = {
    "w_le_200": "宽 ≤ 200",
    "w_200_400": "200 < 宽 < 400",
    "w_gt_400": "宽 ≥ 400",
}
SMALL_SAMPLE_MIN_SOURCES = 3
SMALL_SAMPLE_REASON = "来源数 < 3 或片段数为 0，按 eval-subset.md §3 只报计数与个案、不报比例"
SUPPORTED_BASES = ("full_clip", "actual_input")
SOURCE_TYPES = ("real", "virtual")
CLIP_IDENTITY_FIELDS = ("clip_sha256", "source_id", "manifest_sha256")
_SHA256_RE = re.compile(r"[a-f0-9]{64}")
DEFAULT_SUBVIDEO_MANIFEST = Path(__file__).resolve().parents[3] / "data/sub_video/manifest.json"


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _is_valid_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _extract_clip_identity(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "clip_sha256": sample.get("clip_sha256"),
        "source_id": sample.get("source_id"),
        "manifest_sha256": sample.get("manifest_sha256"),
    }


def _is_valid_clip_identity(identity: Any) -> bool:
    if not isinstance(identity, dict):
        return False
    return (
        _is_valid_sha256(identity.get("clip_sha256"))
        and _is_valid_nonempty_str(identity.get("source_id"))
        and _is_valid_sha256(identity.get("manifest_sha256"))
    )


def _clip_identities_match(base_identity: Any, cand_identity: Any) -> bool:
    if not (_is_valid_clip_identity(base_identity) and _is_valid_clip_identity(cand_identity)):
        return False
    return all(base_identity[key] == cand_identity[key] for key in CLIP_IDENTITY_FIELDS)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write_text(path: Path, text: str, *, overwrite: bool = False) -> None:
    if path.is_symlink():
        raise InputError(f"refusing to write through symlink output path: {path}")
    if not path.parent.exists():
        raise InputError(f"output parent directory does not exist: {path.parent}")
    if path.parent.is_symlink():
        raise InputError(f"refusing to write inside symlink parent directory: {path.parent}")
    mode = "w" if overwrite else "x"
    try:
        with path.open(mode, encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError as exc:
        raise InputError(f"output file already exists (pass --overwrite to replace): {path}") from exc


def strip_cross_band_groups(scored_results: dict[str, Any]) -> dict[str, Any]:
    """Return per-sample scored archive without ``score.py`` cross-width-band pooled ``groups``."""
    if not isinstance(scored_results, dict) or not isinstance(scored_results.get("samples"), list):
        raise InputError("scored results must be an object containing a samples array")
    archived = {k: v for k, v in scored_results.items() if k != "groups"}
    archived["groups_omitted_policy"] = (
        "DEC-008 §1 / eval-subset.md §3: cross-width-band pooled groups omitted; "
        "compute per-width-band metrics via script.five_label.five_label_eval.width_band_report"
    )
    return archived


def write_per_sample_results_archive(
    src_results_path: Path | str,
    dst_results_path: Path | str,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Read a ``score.py`` ``results.json`` and write a per-sample-only archive (no ``groups``) safely."""
    archived = strip_cross_band_groups(read_json(src_results_path))
    _safe_write_text(
        Path(dst_results_path),
        json.dumps(archived, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        overwrite=overwrite,
    )
    return archived


def load_width_buckets(subvideo_manifest_path: Path | str) -> dict[str, dict[str, Any]]:
    """Build ``candidate_id -> {width, height, size_bucket, clip_sha256}`` from ``data/sub_video/manifest.json``."""
    manifest_path = Path(subvideo_manifest_path)
    if not manifest_path.is_file():
        raise InputError(f"sub-video manifest not found: {manifest_path}")
    raw = read_json(manifest_path)
    candidates = raw.get("candidates") if isinstance(raw, dict) else None
    if not isinstance(candidates, list) or not candidates:
        raise InputError(f"sub-video manifest missing non-empty candidates array: {manifest_path}")

    width_map: dict[str, dict[str, Any]] = {}
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            raise InputError(f"{manifest_path}: candidates[{idx}] must be an object")
        cid = cand.get("candidate_id")
        if not isinstance(cid, str) or not cid.strip():
            raise InputError(f"{manifest_path}: candidates[{idx}] missing candidate_id")
        if cid in width_map:
            raise InputError(f"{manifest_path}: duplicate candidate_id {cid!r}")
        output = cand.get("output") if isinstance(cand.get("output"), dict) else {}
        media = output.get("media") if isinstance(output.get("media"), dict) else {}
        width = media.get("width")
        height = media.get("height")
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise InputError(f"{manifest_path}: {cid} missing positive integer output.media.width (got {width!r})")
        clip_sha256 = output.get("sha256")
        if not _is_valid_sha256(clip_sha256):
            raise InputError(
                f"{manifest_path}: {cid} missing valid lowercase SHA256 output.sha256 (got {clip_sha256!r})"
            )
        width_map[cid] = {
            "width": width,
            "height": height if isinstance(height, int) and not isinstance(height, bool) else None,
            "size_bucket": size_bucket(width),
            "clip_sha256": clip_sha256,
        }
    return width_map


def parse_run_spec(spec: str) -> tuple[str | None, Path]:
    """Parse ``[LABEL=]PATH`` into ``(optional_label, path)``."""
    if not isinstance(spec, str) or not spec.strip():
        raise InputError(f"run spec must be non-empty, got {spec!r}")
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        label = label.strip()
        raw_path = raw_path.strip()
        if not label or not raw_path:
            raise InputError(f"invalid LABEL=PATH run spec: {spec!r}")
        return label, Path(raw_path)
    return None, Path(spec.strip())


def _resolve_results_and_meta_paths(
    run_path: Path,
    *,
    explicit_run_meta: Path | None = None,
    explicit_pred_meta: Path | None = None,
) -> tuple[Path, Path | None, Path | None]:
    if run_path.is_dir():
        results_path = run_path / "results.json"
        base_dir = run_path
    else:
        results_path = run_path
        base_dir = run_path.parent
    if not results_path.is_file():
        raise InputError(f"results.json not found at {results_path}")

    run_meta_path = explicit_run_meta
    if run_meta_path is None:
        candidate = base_dir / "run_meta.json"
        if candidate.is_file():
            run_meta_path = candidate
    elif not run_meta_path.is_file():
        raise InputError(f"run_meta.json not found at {run_meta_path}")

    pred_meta_path = explicit_pred_meta
    if pred_meta_path is None:
        candidate = base_dir / "predictions.jsonl.meta.json"
        if candidate.is_file():
            pred_meta_path = candidate
    elif not pred_meta_path.is_file():
        raise InputError(f"predictions.jsonl.meta.json not found at {pred_meta_path}")

    return results_path, run_meta_path, pred_meta_path


def _extract_run_provenance(
    *,
    label: str | None,
    results_path: Path,
    results_obj: dict[str, Any],
    run_meta_path: Path | None,
    run_meta: dict[str, Any] | None,
    pred_meta_path: Path | None,
    pred_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    rm = run_meta if isinstance(run_meta, dict) else {}
    pm = pred_meta if isinstance(pred_meta, dict) else {}
    backend_id = pm.get("backend_identity") if isinstance(pm.get("backend_identity"), dict) else {}

    first_pred: dict[str, Any] = {}
    for row in results_obj.get("samples", []):
        if isinstance(row, dict) and isinstance(row.get("prediction"), dict):
            first_pred = row["prediction"]
            break

    run_id = rm.get("run_id") or pm.get("run_id") or first_pred.get("run_id") or results_path.parent.name
    model_id = rm.get("model_id") or pm.get("model_id") or first_pred.get("model_id") or "unknown"
    resolved_label = label or str(run_id)

    sampling_policy = pm.get("sampling_policy") or backend_id.get("sampling_policy")
    num_frames = pm.get("num_frames") or backend_id.get("num_frames")
    if num_frames is None and isinstance(sampling_policy, dict):
        num_frames = sampling_policy.get("target_frame_count")

    no_image = pm.get("no_image")
    if no_image is None:
        no_image = backend_id.get("no_image")
    if no_image is None and isinstance(rm.get("modality"), str):
        no_image = rm.get("modality") == "text_only"

    modality = pm.get("modality") or backend_id.get("modality") or rm.get("modality")
    input_modality = pm.get("input_modality") or backend_id.get("input_modality") or rm.get("input_modality")
    payload_format = pm.get("payload_format") or backend_id.get("payload_format")

    max_pixels = backend_id.get("max_pixels")
    if max_pixels is None and "max_pixels" in rm:
        max_pixels = rm.get("max_pixels")

    effective_video_processor = (
        rm.get("effective_video_processor")
        if isinstance(rm.get("effective_video_processor"), dict)
        else None
    )
    snapshot_identity_candidate = results_path.parent / "snapshot_identity.json"
    snapshot_identity_path = snapshot_identity_candidate if snapshot_identity_candidate.is_file() else None

    return {
        "label": resolved_label,
        "run_id": run_id,
        "model_id": model_id,
        "eval_subset_id": rm.get("eval_subset_id") or pm.get("eval_subset_id") or first_pred.get("eval_subset_id"),
        "manifest_version": results_obj.get("manifest_version"),
        "scoring_version": results_obj.get("scoring_version"),
        "backend": rm.get("backend") or backend_id.get("backend"),
        "serving_engine": rm.get("serving_engine"),
        "no_image": no_image,
        "modality": modality,
        "input_modality": input_modality,
        "num_frames": num_frames,
        "payload_format": payload_format,
        "max_pixels": max_pixels,
        "effective_video_processor": effective_video_processor,
        "decode_config": pm.get("decode_config") or rm.get("decode_config") or backend_id.get("decode_config"),
        "mm_processor_kwargs": rm.get("mm_processor_kwargs"),
        "vllm_serve_args": rm.get("vllm_serve_args"),
        "sampling_policy": sampling_policy,
        "artifacts": {
            "results_json": str(results_path),
            "results_sha256": _sha256_file(results_path),
            "run_meta_json": str(run_meta_path) if run_meta_path is not None else None,
            "predictions_meta_json": str(pred_meta_path) if pred_meta_path is not None else None,
            "snapshot_identity_json": str(snapshot_identity_path) if snapshot_identity_path is not None else None,
        },
    }


def _guard_ratio(metric: dict[str, Any], *, small_sample_guard: bool) -> dict[str, Any]:
    """Preserve raw numerator/denominator while enforcing eval-subset.md §3 small-sample ratio suppression."""
    if small_sample_guard:
        return {
            "numerator": metric["numerator"],
            "denominator": metric["denominator"],
            "value": None,
            "reason": SMALL_SAMPLE_REASON,
            "suppressed_by_small_sample_guard": True,
        }
    return {
        "numerator": metric["numerator"],
        "denominator": metric["denominator"],
        "value": metric["value"],
        "reason": metric.get("reason"),
        "suppressed_by_small_sample_guard": False,
    }


def summarize_run_by_width_band(
    results_obj: dict[str, Any],
    width_map: dict[str, dict[str, Any]],
    *,
    provenance: dict[str, Any],
    basis: str = "full_clip",
    source_types: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Aggregate one run strictly per ``(source_type, width_band)`` via ``score.aggregate``."""
    if basis not in SUPPORTED_BASES:
        raise InputError(f"unsupported basis {basis!r}; supported: {list(SUPPORTED_BASES)}")
    samples = results_obj.get("samples") if isinstance(results_obj, dict) else None
    if not isinstance(samples, list):
        raise InputError(f"{provenance['label']}: results.json missing samples array")

    truth_key = "truth" if basis == "full_clip" else "input_truth"
    review_status_key = "review_status" if basis == "full_clip" else "input_review_status"
    by_source_type: dict[str, list[dict[str, Any]]] = {st: [] for st in SOURCE_TYPES}
    seen_cids: set[str] = set()
    for idx, row in enumerate(samples):
        if not isinstance(row, dict) or not isinstance(row.get("sample"), dict):
            raise InputError(f"{provenance['label']}: samples[{idx}] malformed (missing sample dict)")
        cid = row["sample"].get("candidate_id")
        if not isinstance(cid, str) or not cid.strip():
            raise InputError(f"{provenance['label']}: samples[{idx}] missing candidate_id")
        if cid in seen_cids:
            raise InputError(f"{provenance['label']}: duplicate candidate_id in results.json: {cid!r}")
        seen_cids.add(cid)
        st = row["sample"].get("source_type")
        if st not in by_source_type:
            raise InputError(f"{provenance['label']}: samples[{idx}] has invalid source_type {st!r}")
        pred_status = row.get("prediction_status")
        if pred_status not in PREDICTION_STATUSES:
            raise InputError(
                f"{provenance['label']}: samples[{idx}] ({cid}) has invalid prediction_status {pred_status!r}"
            )
        by_source_type[st].append(row)

    if source_types is None:
        selected_source_types = tuple(st for st in SOURCE_TYPES if by_source_type[st]) or ("real",)
    else:
        for st in source_types:
            if st not in SOURCE_TYPES:
                raise InputError(f"unsupported source_type {st!r}; supported: {list(SOURCE_TYPES)}")
        selected_source_types = source_types

    source_type_sections: dict[str, Any] = {}
    for st in selected_source_types:
        rows = by_source_type[st]
        rows_by_band: dict[str, list[dict[str, Any]]] = {band: [] for band in WIDTH_BANDS}
        for row in rows:
            cid = row["sample"].get("candidate_id")
            if not isinstance(cid, str) or cid not in width_map:
                raise InputError(
                    f"{provenance['label']}: candidate_id {cid!r} not found in sub-video manifest width map"
                )
            manifest_entry = width_map[cid]
            expected_clip_sha = manifest_entry.get("clip_sha256")
            if not _is_valid_sha256(expected_clip_sha):
                raise InputError(
                    f"{provenance['label']}: sub-video manifest width map entry for {cid!r} "
                    f"missing valid lowercase SHA256 clip_sha256 (got {expected_clip_sha!r})"
                )
            sample_clip_sha = row["sample"].get("clip_sha256")
            if not _is_valid_sha256(sample_clip_sha):
                raise InputError(
                    f"{provenance['label']}: candidate {cid!r} missing valid lowercase SHA256 "
                    f"sample.clip_sha256 (got {sample_clip_sha!r})"
                )
            if sample_clip_sha != expected_clip_sha:
                raise InputError(
                    f"{provenance['label']}: candidate {cid!r} sample.clip_sha256 ({sample_clip_sha}) "
                    f"does not match sub-video manifest output.sha256 ({expected_clip_sha}); "
                    "refusing to bucket width against a mismatched clip version"
                )
            band = manifest_entry["size_bucket"]
            rows_by_band[band].append(row)

        bands_out: dict[str, Any] = {}
        for band in WIDTH_BANDS:
            band_rows = rows_by_band[band]
            agg = aggregate(band_rows, truth_key)
            req_counts = agg["request_status_counts"]
            small_sample_guard = agg["clips"] == 0 or agg["sources"] < SMALL_SAMPLE_MIN_SOURCES

            fields_out: dict[str, Any] = {}
            for field in FIELDS:
                fm = agg["fields"][field]
                field_entry: dict[str, Any] = {
                    "accuracy": _guard_ratio(fm["accuracy"], small_sample_guard=small_sample_guard),
                    "uncertain_rate": {
                        "model": _guard_ratio(fm["uncertain_rate"]["model"], small_sample_guard=small_sample_guard),
                        "human": _guard_ratio(fm["uncertain_rate"]["human"], small_sample_guard=small_sample_guard),
                    },
                }
                if "over_uncertain_rate" in fm:
                    field_entry["over_uncertain_rate"] = _guard_ratio(
                        fm["over_uncertain_rate"], small_sample_guard=small_sample_guard
                    )
                if "layered" in fm:
                    field_entry["layered"] = {
                        "fracture_states": list(fm["layered"]["fracture_states"]),
                        "denominator": fm["layered"]["denominator"],
                        "excluded_clips": fm["layered"]["excluded_clips"],
                    }
                fields_out[field] = field_entry

            sorted_band_rows = sorted(band_rows, key=lambda item: item["sample"]["candidate_id"])
            clip_identities = {
                r["sample"]["candidate_id"]: _extract_clip_identity(r["sample"])
                for r in sorted_band_rows
            }
            if all(_is_valid_clip_identity(ident) for ident in clip_identities.values()):
                clip_identity_rows = [
                    {"candidate_id": cid, **ident}
                    for cid, ident in clip_identities.items()
                ]
                clip_identity_digest: str | None = hashlib.sha256(
                    json.dumps(clip_identity_rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
            else:
                clip_identity_digest = None

            truth_fingerprint_rows = [
                {
                    "candidate_id": r["sample"]["candidate_id"],
                    "clip_sha256": r["sample"].get("clip_sha256"),
                    "source_id": r["sample"].get("source_id"),
                    "manifest_sha256": r["sample"].get("manifest_sha256"),
                    "review_id": r["sample"].get("review_id"),
                    "review_status": r.get(review_status_key),
                    "truth": r.get(truth_key),
                }
                for r in sorted_band_rows
            ]
            truth_digest = hashlib.sha256(
                json.dumps(truth_fingerprint_rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()

            bands_out[band] = {
                "band": band,
                "width_range": WIDTH_BAND_RANGES[band],
                "sources": agg["sources"],
                "clips": agg["clips"],
                "ratio_reportable": not small_sample_guard,
                "small_sample_guard": small_sample_guard,
                "clip_identity_sha256": clip_identity_digest,
                "clip_identities": clip_identities,
                "truth_sha256": truth_digest,
                "source_ids": sorted({
                    r["sample"]["source_id"]
                    for r in band_rows
                    if _is_valid_nonempty_str(r["sample"].get("source_id"))
                }),
                "candidate_ids": sorted(r["sample"]["candidate_id"] for r in band_rows),
                "attempted_candidate_ids": sorted(
                    r["sample"]["candidate_id"]
                    for r in band_rows
                    if r.get("prediction_status") != "unprocessed"
                ),
                "unprocessed_candidate_ids": sorted(
                    r["sample"]["candidate_id"]
                    for r in band_rows
                    if r.get("prediction_status") == "unprocessed"
                ),
                "request_status_counts": {
                    "success": req_counts.get("success", 0),
                    "failed": req_counts.get("request_failed", 0),
                    "timeout": req_counts.get("timeout", 0),
                    "unprocessed": req_counts.get("unprocessed", 0),
                },
                "strict_format_valid": _guard_ratio(
                    agg["strict_format_valid"], small_sample_guard=small_sample_guard
                ),
                "all_five_correct_supplement": _guard_ratio(
                    agg["all_five_correct_supplement"], small_sample_guard=small_sample_guard
                ),
                "prediction_combination_conflicts": agg["prediction_combination_conflicts"],
                "human_combination_conflicts": agg["human_combination_conflicts"],
                "fields": fields_out,
            }

        source_type_sections[st] = {
            "source_type": st,
            "basis": basis,
            "bands": bands_out,
        }

    return {
        "provenance": provenance,
        "basis": basis,
        "source_types": source_type_sections,
    }


def _compute_delta_pp(base_ratio: dict[str, Any], cand_ratio: dict[str, Any]) -> dict[str, Any]:
    base_val = base_ratio.get("value")
    cand_val = cand_ratio.get("value")
    if base_val is None or cand_val is None:
        return {
            "base": base_val,
            "candidate": cand_val,
            "delta": None,
            "delta_pp": None,
        }
    delta = cand_val - base_val
    return {
        "base": base_val,
        "candidate": cand_val,
        "delta": delta,
        "delta_pp": round(delta * 100.0, 4),
    }


def compare_runs_by_width_band(
    base_run: dict[str, Any],
    candidate_run: dict[str, Any],
    *,
    require_paired: bool = False,
) -> dict[str, Any]:
    """Compare ``candidate_run - base_run`` strictly per ``(source_type, width_band)`` (never pooled)."""
    base_label = base_run["provenance"]["label"]
    cand_label = candidate_run["provenance"]["label"]
    base_source_types = set(base_run["source_types"])
    cand_source_types = set(candidate_run["source_types"])
    if require_paired and base_source_types != cand_source_types:
        raise InputError(
            f"comparison {cand_label!r} vs {base_label!r} is not strictly paired: "
            f"source_types mismatch (base={sorted(base_source_types)}, candidate={sorted(cand_source_types)})"
        )
    shared_source_types = tuple(
        st for st in SOURCE_TYPES if st in base_source_types and st in cand_source_types
    )
    if not shared_source_types:
        raise InputError(f"cannot compare {cand_label!r} vs {base_label!r}: no shared source_types")

    by_source_type: dict[str, Any] = {}
    for st in shared_source_types:
        base_bands = base_run["source_types"][st]["bands"]
        cand_bands = candidate_run["source_types"][st]["bands"]
        band_deltas: dict[str, Any] = {}
        for band in WIDTH_BANDS:
            b_band = base_bands[band]
            c_band = cand_bands[band]
            b_cids = set(b_band["candidate_ids"])
            c_cids = set(c_band["candidate_ids"])
            candidate_ids_exact = b_cids == c_cids
            shared_cids = sorted(b_cids & c_cids)
            b_identities = b_band.get("clip_identities") if isinstance(b_band.get("clip_identities"), dict) else {}
            c_identities = c_band.get("clip_identities") if isinstance(c_band.get("clip_identities"), dict) else {}
            mismatched_cids = [
                cid
                for cid in shared_cids
                if not _clip_identities_match(b_identities.get(cid), c_identities.get(cid))
            ]
            b_clip_digest = b_band.get("clip_identity_sha256")
            c_clip_digest = c_band.get("clip_identity_sha256")
            clip_identity_aligned = (
                candidate_ids_exact
                and not mismatched_cids
                and _is_valid_sha256(b_clip_digest)
                and b_clip_digest == c_clip_digest
            )
            b_attempted_raw = b_band.get("attempted_candidate_ids")
            c_attempted_raw = c_band.get("attempted_candidate_ids")
            attempted_meta_present = (
                isinstance(b_attempted_raw, list)
                and isinstance(c_attempted_raw, list)
                and all(isinstance(x, str) for x in b_attempted_raw)
                and all(isinstance(x, str) for x in c_attempted_raw)
            )
            b_attempted = set(b_attempted_raw) if attempted_meta_present else set()
            c_attempted = set(c_attempted_raw) if attempted_meta_present else set()
            base_only_attempted = sorted(b_attempted - c_attempted)
            cand_only_attempted = sorted(c_attempted - b_attempted)
            attempted_mismatch_cids = (
                sorted(b_attempted ^ c_attempted) if attempted_meta_present else sorted(b_cids | c_cids)
            )
            attempted_aligned = candidate_ids_exact and attempted_meta_present and (b_attempted == c_attempted)
            b_truth_digest = b_band.get("truth_sha256")
            c_truth_digest = c_band.get("truth_sha256")
            truth_aligned = (
                candidate_ids_exact
                and clip_identity_aligned
                and attempted_aligned
                and _is_valid_sha256(b_truth_digest)
                and b_truth_digest == c_truth_digest
            )
            paired_exact = candidate_ids_exact and clip_identity_aligned and attempted_aligned and truth_aligned
            if require_paired and not candidate_ids_exact:
                raise InputError(
                    f"comparison {cand_label!r} vs {base_label!r} ({st}/{band}) is not strictly paired: "
                    f"base_only={len(b_cids - c_cids)}, candidate_only={len(c_cids - b_cids)}"
                )
            if require_paired and not clip_identity_aligned:
                preview = ", ".join(mismatched_cids[:5])
                if len(mismatched_cids) > 5:
                    preview += f", ... (+{len(mismatched_cids) - 5} more)"
                detail = (
                    f"mismatched/missing clip identity for {len(mismatched_cids)} candidate(s): {preview}"
                    if mismatched_cids
                    else "clip_identity_sha256 mismatch or missing"
                )
                raise InputError(
                    f"comparison {cand_label!r} vs {base_label!r} ({st}/{band}) is not strictly paired: "
                    f"{detail} (clip_sha256/source_id/manifest_sha256 must match across runs)"
                )
            if require_paired and not attempted_aligned:
                if not attempted_meta_present:
                    detail = "attempted_candidate_ids metadata missing"
                else:
                    preview = ", ".join(attempted_mismatch_cids[:5])
                    if len(attempted_mismatch_cids) > 5:
                        preview += f", ... (+{len(attempted_mismatch_cids) - 5} more)"
                    detail = (
                        f"attempted candidate set mismatch "
                        f"(base_attempted={len(b_attempted)}, candidate_attempted={len(c_attempted)}, "
                        f"base_only_attempted={len(base_only_attempted)}, "
                        f"candidate_only_attempted={len(cand_only_attempted)}; "
                        f"unprocessed skew on: {preview})"
                    )
                raise InputError(
                    f"comparison {cand_label!r} vs {base_label!r} ({st}/{band}) is not strictly paired: {detail}"
                )
            if require_paired and not truth_aligned:
                raise InputError(
                    f"comparison {cand_label!r} vs {base_label!r} ({st}/{band}) has mismatched ground truth "
                    f"(review_id/review_status/truth snapshot differs across runs)"
                )
            small_sample_guard = bool(b_band["small_sample_guard"] or c_band["small_sample_guard"])
            field_deltas: dict[str, Any] = {}
            for field in FIELDS:
                bf = b_band["fields"][field]
                cf = c_band["fields"][field]
                field_deltas[field] = {
                    "accuracy": _compute_delta_pp(bf["accuracy"], cf["accuracy"]),
                    "model_uncertain_rate": _compute_delta_pp(
                        bf["uncertain_rate"]["model"], cf["uncertain_rate"]["model"]
                    ),
                }
            band_deltas[band] = {
                "band": band,
                "width_range": WIDTH_BAND_RANGES[band],
                "paired_exact": paired_exact,
                "clip_identity_aligned": clip_identity_aligned,
                "clip_identity_mismatch": len(mismatched_cids),
                "clip_identity_mismatch_candidates": mismatched_cids,
                "attempted_aligned": attempted_aligned,
                "attempted_mismatch": len(attempted_mismatch_cids),
                "attempted_mismatch_candidates": attempted_mismatch_cids,
                "truth_aligned": truth_aligned,
                "shared_candidates": len(shared_cids) - len(mismatched_cids),
                "base_clips": b_band["clips"],
                "candidate_clips": c_band["clips"],
                "base_sources": b_band["sources"],
                "candidate_sources": c_band["sources"],
                "small_sample_guard": small_sample_guard,
                "strict_format_valid": _compute_delta_pp(
                    b_band["strict_format_valid"], c_band["strict_format_valid"]
                ),
                "all_five_correct_supplement": _compute_delta_pp(
                    b_band["all_five_correct_supplement"], c_band["all_five_correct_supplement"]
                ),
                "fields": field_deltas,
            }
        by_source_type[st] = {"source_type": st, "bands": band_deltas}

    return {
        "base_label": base_label,
        "base_run_id": base_run["provenance"]["run_id"],
        "candidate_label": cand_label,
        "candidate_run_id": candidate_run["provenance"]["run_id"],
        "source_types": by_source_type,
    }


def _fmt_ratio(metric: dict[str, Any]) -> str:
    num = metric["numerator"]
    den = metric["denominator"]
    if metric.get("suppressed_by_small_sample_guard"):
        return f"{num}/{den}（来源<3不报比例）" if den > 0 else "0/0（空档）"
    val = metric.get("value")
    if val is None:
        return f"{num}/{den} (N/A)"
    return f"{num}/{den} ({val * 100.0:.2f}%)"


def _fmt_delta_pp(delta_entry: dict[str, Any]) -> str:
    dpp = delta_entry.get("delta_pp")
    if dpp is None:
        return "N/A"
    return f"{dpp:+.2f} pp"


def render_markdown(payload: dict[str, Any]) -> str:
    """Render machine-checked three-width-band breakdown & optional per-band delta tables as Markdown."""
    policy = payload["policy"]
    lines: list[str] = [
        "# 三画幅档完整必报项分档报告",
        "",
        (
            "> 本报告由 `script/five_label/five_label_eval/width_band_report.py` 自动生成，严格遵循 "
            "`docs/eval/eval-subset.md` §1、§3、§4 契约：按三画幅档（`w_le_200` / `w_200_400` / `w_gt_400`）"
            "与来源类型（`real` / `virtual`）独立调用 `script.five_label.five_label_eval.score.aggregate` 汇总，"
            "**绝不跨档合并任何标签指标**；某档来源数 < 3 或片段数为 0 时只报计数与个案、不报比例。"
        ),
        "",
        (
            f"**失效条件：** 当评测子集成员、`script/five_label/five_label_eval/score.py`、三画幅档判据"
            f"（`{policy['size_bucket_source']}`：`width <= 200` / `200 < width < 400` / `width >= 400`）"
            f"或输入归档 `results.json` 变更时，须重新生成本报告。"
        ),
        "",
    ]

    for run in payload["runs"]:
        prov = run["provenance"]
        label = prov["label"]
        run_id = prov["run_id"]
        model_id = prov["model_id"]
        heading = f"## {label}（`{model_id}`）" if label == run_id else f"## {label}（`{model_id}` / `{run_id}`）"
        lines.append(heading)
        lines.append("")

        mod_str = prov.get("modality") or "未记录"
        in_mod_str = prov.get("input_modality") or "未记录"
        nf_str = str(prov.get("num_frames")) if prov.get("num_frames") is not None else "未记录"
        pf_str = prov.get("payload_format") or "未记录"
        evp = prov.get("effective_video_processor")
        if prov.get("max_pixels") is not None:
            pixel_budget_str = f"`max_pixels={prov['max_pixels']}`"
        elif isinstance(evp, dict) and (
            evp.get("size_shortest_edge_total_pixels") is not None
            or evp.get("size_longest_edge_total_pixels") is not None
        ):
            lo_px = evp.get("size_shortest_edge_total_pixels")
            hi_px = evp.get("size_longest_edge_total_pixels")
            cap_str = (
                str(evp["cap_pixels_per_frame"]).lower()
                if isinstance(evp.get("cap_pixels_per_frame"), bool)
                else str(evp.get("cap_pixels_per_frame"))
            )
            pixel_budget_str = f"`video_total_pixels=[{lo_px},{hi_px}]` · `cap_pixels_per_frame={cap_str}`"
        else:
            pixel_budget_str = "`max_pixels=null/未记录`"
        subset_str = prov.get("eval_subset_id") or prov.get("manifest_version") or "未记录"
        lines.append(
            f"- **运行身份**：`run_id={run_id}` · `model_id={model_id}` · `subset={subset_str}` · "
            f"`backend={prov.get('backend') or '未记录'}` · `modality={mod_str}` · "
            f"`input_modality={in_mod_str}` · `num_frames={nf_str}` · `payload_format={pf_str}` · "
            f"{pixel_budget_str}"
        )
        snap_path = prov.get("artifacts", {}).get("snapshot_identity_json")
        if snap_path:
            lines.append(f"- **评分产物**：`{prov['artifacts']['results_json']}` · **快照身份**：`{snap_path}`")
        else:
            lines.append(f"- **评分产物**：`{prov['artifacts']['results_json']}`")
        lines.append("")

        for st, st_data in run["source_types"].items():
            bands = st_data["bands"]
            basis = st_data["basis"]
            lines.extend([
                f"### 分档总览（含来源数与请求状态三分列）（`{st} / {basis}`）",
                "",
                "| 档位 | 宽度区间 | 来源数 | 片段数 | 请求成功 | 请求失败 (`failed`) | 请求超时 (`timeout`) | 未处理 (`unprocessed`) | 格式严格合法 | 五类全对（补充） |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ])
            small_sample_notes: list[str] = []
            for band in WIDTH_BANDS:
                b = bands[band]
                rc = b["request_status_counts"]
                lines.append(
                    f"| `{band}` | {b['width_range']} | {b['sources']} | {b['clips']} | "
                    f"{rc['success']} | {rc['failed']} | {rc['timeout']} | {rc['unprocessed']} | "
                    f"{_fmt_ratio(b['strict_format_valid'])} | {_fmt_ratio(b['all_five_correct_supplement'])} |"
                )
                if b["small_sample_guard"]:
                    cases = ", ".join(b["candidate_ids"]) if b["candidate_ids"] else "（无片段）"
                    small_sample_notes.append(
                        f"- `{band}`（来源数 {b['sources']} < {SMALL_SAMPLE_MIN_SOURCES}，片段数 {b['clips']}）："
                        f"按 `eval-subset.md` §3 只报计数与个案，不报比例；个案：{cases}"
                    )
            lines.append("")
            if small_sample_notes:
                lines.extend(small_sample_notes)
                lines.append("")

            layered_denoms = [
                f"`{band}`: {bands[band]['fields']['断裂模式']['accuracy']['denominator']}"
                for band in WIDTH_BANDS
            ]
            unc_denoms = " / ".join(
                str(bands[band]["fields"]["断裂状态"]["uncertain_rate"]["model"]["denominator"])
                for band in WIDTH_BANDS
            )
            lines.extend([
                f"### 全 11 叶字段分档准确率与 `无法判断` 比例（`{st} / {basis}`）",
                "",
                (
                    f"> 注：`断裂模式` 与 `断裂位置` 的准确率分母为该档内真值 `断裂状态 ∈ {{发生断裂, 已断裂}}` "
                    f"的已尝试有效片段数（{'，'.join(layered_denoms)}）；`无法判断` 比例分母为各字段该档内已尝试且人工有效片段数"
                    f"（以 `断裂状态` 为例：{unc_denoms}）。"
                ),
                "",
                "| 叶字段 | `w_le_200` 准确率 | `w_le_200` 模型 `unc`（人工 `unc`） | `w_200_400` 准确率 | `w_200_400` 模型 `unc`（人工 `unc`） | `w_gt_400` 准确率 | `w_gt_400` 模型 `unc`（人工 `unc`） |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ])
            for field in FIELDS:
                cells: list[str] = [field]
                for band in WIDTH_BANDS:
                    fm = bands[band]["fields"][field]
                    acc_str = _fmt_ratio(fm["accuracy"])
                    mod_unc = _fmt_ratio(fm["uncertain_rate"]["model"])
                    hum_unc = _fmt_ratio(fm["uncertain_rate"]["human"])
                    cells.append(acc_str)
                    cells.append(f"{mod_unc}（人工 {hum_unc}）")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    if payload["comparisons"]:
        lines.append("# 分档配对/基线对照增量（`candidate - base`，按画幅档独立列示）")
        lines.append("")
        for comp in payload["comparisons"]:
            lines.append(f"## `{comp['candidate_label']}` vs `{comp['base_label']}`")
            lines.append("")
            for st, st_data in comp["source_types"].items():
                bands = st_data["bands"]
                lines.extend([
                    f"### 分档总览增量（`{st}`）",
                    "",
                    "| 档位 | 宽度区间 | 严格配对 | 共享片段数 | 格式严格合法 Δ | 五类全对 Δ |",
                    "| --- | --- | --- | ---: | ---: | ---: |",
                ])
                mismatch_notes: list[str] = []
                for band in WIDTH_BANDS:
                    bd = bands[band]
                    lines.append(
                        f"| `{band}` | {bd['width_range']} | {'是' if bd['paired_exact'] else '否'} | "
                        f"{bd['shared_candidates']} | {_fmt_delta_pp(bd['strict_format_valid'])} | "
                        f"{_fmt_delta_pp(bd['all_five_correct_supplement'])} |"
                    )
                    if bd.get("clip_identity_mismatch", 0) > 0:
                        cands = bd.get("clip_identity_mismatch_candidates") or []
                        preview = ", ".join(cands[:5])
                        if len(cands) > 5:
                            preview += f", ... (+{len(cands) - 5} more)"
                        mismatch_notes.append(
                            f"- `{band}` 存在 {bd['clip_identity_mismatch']} 条片段身份不一致或缺失"
                            f"（`clip_sha256` / `source_id` / `manifest_sha256`）：{preview}"
                        )
                    if bd.get("attempted_mismatch", 0) > 0:
                        cands = bd.get("attempted_mismatch_candidates") or []
                        preview = ", ".join(cands[:5])
                        if len(cands) > 5:
                            preview += f", ... (+{len(cands) - 5} more)"
                        mismatch_notes.append(
                            f"- `{band}` 存在 {bd['attempted_mismatch']} 条已尝试样本集合不一致"
                            f"（`unprocessed` 分母偏移）：{preview}"
                        )
                    if (
                        bd.get("clip_identity_aligned", False)
                        and bd.get("attempted_aligned", False)
                        and not bd.get("truth_aligned", True)
                    ):
                        mismatch_notes.append(
                            f"- `{band}` 人审真值快照不一致（`review_id` / `review_status` / `truth` 存在差异），不构成严格配对"
                        )
                lines.append("")
                if mismatch_notes:
                    lines.extend(mismatch_notes)
                    lines.append("")
                lines.extend([
                    f"### 全 11 叶字段分档增量（`{st}`）",
                    "",
                    "| 叶字段 | `w_le_200` 准确率 Δ | `w_le_200` 模型 `unc` Δ | `w_200_400` 准确率 Δ | `w_200_400` 模型 `unc` Δ | `w_gt_400` 准确率 Δ | `w_gt_400` 模型 `unc` Δ |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ])
                for field in FIELDS:
                    cells = [field]
                    for band in WIDTH_BANDS:
                        fd = bands[band]["fields"][field]
                        cells.append(_fmt_delta_pp(fd["accuracy"]))
                        cells.append(_fmt_delta_pp(fd["model_uncertain_rate"]))
                    lines.append("| " + " | ".join(cells) + " |")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_width_band_report(
    run_specs: list[str],
    *,
    subvideo_manifest_path: Path | str = DEFAULT_SUBVIDEO_MANIFEST,
    basis: str = "full_clip",
    source_types: tuple[str, ...] | None = None,
    compare_pairs: list[str] | None = None,
    baseline: str | None = None,
    require_paired: bool = False,
) -> dict[str, Any]:
    """Load one or more archived runs, aggregate strictly per width band, and compute optional per-band deltas."""
    if not run_specs:
        raise InputError("at least one --run is required")
    manifest_path = Path(subvideo_manifest_path)
    width_map = load_width_buckets(manifest_path)

    runs_out: list[dict[str, Any]] = []
    by_label: dict[str, dict[str, Any]] = {}
    by_run_id: dict[str, list[dict[str, Any]]] = {}
    for spec in run_specs:
        explicit_label, run_path = parse_run_spec(spec)
        results_path, run_meta_path, pred_meta_path = _resolve_results_and_meta_paths(run_path)
        results_obj = read_json(results_path)
        run_meta = read_json(run_meta_path) if run_meta_path is not None else None
        pred_meta = read_json(pred_meta_path) if pred_meta_path is not None else None
        prov = _extract_run_provenance(
            label=explicit_label,
            results_path=results_path,
            results_obj=results_obj,
            run_meta_path=run_meta_path,
            run_meta=run_meta,
            pred_meta_path=pred_meta_path,
            pred_meta=pred_meta,
        )
        label = prov["label"]
        if label in by_label:
            raise InputError(f"duplicate run label {label!r}; pass explicit LABEL=PATH specs to disambiguate")
        summary = summarize_run_by_width_band(
            results_obj,
            width_map,
            provenance=prov,
            basis=basis,
            source_types=source_types,
        )
        runs_out.append(summary)
        by_label[label] = summary
        by_run_id.setdefault(str(prov["run_id"]), []).append(summary)

    def _resolve_ref(token: str) -> dict[str, Any]:
        key = token.strip()
        if key in by_label:
            return by_label[key]
        if key in by_run_id:
            matches = by_run_id[key]
            if len(matches) > 1:
                matching_labels = [m["provenance"]["label"] for m in matches]
                raise InputError(
                    f"ambiguous run_id reference {token!r} matches multiple runs {matching_labels}; "
                    "use an explicit run label or 0-based index instead"
                )
            return matches[0]
        if key.isdigit():
            idx = int(key)
            if 0 <= idx < len(runs_out):
                return runs_out[idx]
        raise InputError(f"unknown comparison run reference {token!r}; available labels: {list(by_label)}")

    requested_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_pair_keys: set[tuple[str, str]] = set()
    if baseline is not None:
        base_run = _resolve_ref(baseline)
        base_lbl = base_run["provenance"]["label"]
        for cand_run in runs_out:
            cand_lbl = cand_run["provenance"]["label"]
            if cand_lbl == base_lbl:
                continue
            pair_key = (base_lbl, cand_lbl)
            if pair_key not in seen_pair_keys:
                seen_pair_keys.add(pair_key)
                requested_pairs.append((base_run, cand_run))

    for pair_spec in compare_pairs or []:
        if ":" not in pair_spec:
            raise InputError(f"--compare must use BASE:CANDIDATE format, got {pair_spec!r}")
        base_ref, cand_ref = pair_spec.split(":", 1)
        base_run = _resolve_ref(base_ref)
        cand_run = _resolve_ref(cand_ref)
        pair_key = (base_run["provenance"]["label"], cand_run["provenance"]["label"])
        if pair_key not in seen_pair_keys:
            seen_pair_keys.add(pair_key)
            requested_pairs.append((base_run, cand_run))

    comparisons_out = [
        compare_runs_by_width_band(base_run, cand_run, require_paired=require_paired)
        for base_run, cand_run in requested_pairs
    ]

    return {
        "schema": REPORT_SCHEMA,
        "policy": {
            "pooled_cross_band_metrics": False,
            "size_bucket_source": SIZE_BUCKET_SOURCE,
            "width_bands": list(WIDTH_BANDS),
            "small_sample_min_sources": SMALL_SAMPLE_MIN_SOURCES,
            "basis": basis,
            "subvideo_manifest": str(manifest_path),
            "subvideo_manifest_sha256": _sha256_file(manifest_path),
        },
        "runs": runs_out,
        "comparisons": comparisons_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        dest="runs",
        help="Archived run directory or results.json path (optional LABEL=PATH prefix; repeatable)",
    )
    parser.add_argument(
        "--subvideo-manifest",
        default=str(DEFAULT_SUBVIDEO_MANIFEST),
        help="Sub-video manifest JSON with output.media.width (default: data/sub_video/manifest.json)",
    )
    parser.add_argument(
        "--basis",
        default="full_clip",
        choices=SUPPORTED_BASES,
        help="Scoring truth basis: full_clip (default) or actual_input",
    )
    parser.add_argument(
        "--source-type",
        action="append",
        dest="source_types",
        choices=SOURCE_TYPES,
        help="Optional filter for source_type (real / virtual); defaults to all non-empty types reported separately",
    )
    parser.add_argument(
        "--baseline",
        help="Run label, run_id, or 0-based index used as baseline to compare every other run against per width band",
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Explicit BASE:CANDIDATE comparison pair (label, run_id, or 0-based index; repeatable)",
    )
    parser.add_argument(
        "--require-paired",
        action="store_true",
        help=(
            "Fail closed if compared runs do not match on source_types, candidate_ids, "
            "clip identity (clip_sha256/source_id/manifest_sha256), attempted candidate sets "
            "(no unprocessed denominator skew), and ground-truth snapshot in each width band"
        ),
    )
    parser.add_argument("--json-out", help="Write machine-readable JSON report to this path")
    parser.add_argument("--md-out", help="Write Markdown report to this path")
    parser.add_argument(
        "--format",
        default="markdown",
        choices=("markdown", "json"),
        help="Stdout output format when neither --json-out nor --md-out is given (default: markdown)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing --json-out / --md-out")
    args = parser.parse_args(argv)
    try:
        source_types = tuple(dict.fromkeys(args.source_types)) if args.source_types else None
        payload = build_width_band_report(
            args.runs,
            subvideo_manifest_path=args.subvideo_manifest,
            basis=args.basis,
            source_types=source_types,
            compare_pairs=args.compare,
            baseline=args.baseline,
            require_paired=args.require_paired,
        )
        json_text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        md_text = render_markdown(payload)

        if args.json_out:
            _safe_write_text(Path(args.json_out), json_text, overwrite=args.overwrite)
        if args.md_out:
            _safe_write_text(Path(args.md_out), md_text, overwrite=args.overwrite)
        if not args.json_out and not args.md_out:
            sys.stdout.write(json_text if args.format == "json" else md_text)
        else:
            targets = [p for p in (args.json_out, args.md_out) if p]
            print(f"Wrote width-band report ({len(payload['runs'])} runs, {len(payload['comparisons'])} comparisons) to {', '.join(targets)}")
        return 0
    except (InputError, OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
