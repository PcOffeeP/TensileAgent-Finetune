"""Read-only validator and safe loader for ``tensile-virtual-dataset/2`` bundles.

Validates cross-repo virtual dataset packages exported by ``BlenderTensileVideo``
against the pinned JSON contract ``config/contracts/tensile_virtual_dataset_v2.json``
without relaxing any real-source guards in ``script/streaming_data/review.py``.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from script.data_split.exclusions import assert_training_ids_allowed, load_dev_exclusions
from script.streaming_data.timeline import bounds, merge_spans

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT_PATH = REPO_ROOT / "config" / "contracts" / "tensile_virtual_dataset_v2.json"
DEFAULT_SPLITS_DIR = REPO_ROOT / "data" / "splits" / "three-fold"
CONTRACT_VERSION = "tensile-virtual-dataset/2"
EXPECTED_CONTRACT_HASH = "1b8471a936ac689df1ef4807d2979495fb6865b024593178b77c9edc277b37e6"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_MODEL_KEYS = frozenset({"heads", "disabled_slots", "schema_version", "schema_sha256"})
_NON_TRAIN_SPLITS = ("validation", "test", "curves")


class VirtualDatasetError(ValueError):
    """Raised when a virtual dataset contract or package fails fail-closed validation."""


def _reject_constant(token: str) -> Any:
    raise VirtualDatasetError(f"non-standard JSON constant forbidden: {token!r}")


def _loads_strict_json(text: str, label: str) -> Any:
    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise VirtualDatasetError(f"{label}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except VirtualDatasetError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise VirtualDatasetError(f"{label}: invalid JSON ({exc})") from exc


def _load_json_file(path: Path) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise VirtualDatasetError(f"cannot read {path}: {exc}") from exc
    return _loads_strict_json(raw, str(path))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_contract_bytes(contract: dict[str, Any]) -> bytes:
    """Serialize contract deterministically excluding ``contract_hash``."""
    normalized = dict(contract)
    normalized.pop("contract_hash", None)
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_pts_sha256(timestamp_sec: list[float]) -> str:
    """Compute canonical SHA-256 over ``timestamp_sec`` list."""
    raw = json.dumps(timestamp_sec, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=4)
def load_contract(path: Path = DEFAULT_CONTRACT_PATH) -> dict[str, Any]:
    """Load and fingerprint-verify the pinned ``tensile-virtual-dataset/2`` contract JSON."""
    contract_path = Path(path).resolve()
    obj = _load_json_file(contract_path)
    if not isinstance(obj, dict):
        raise VirtualDatasetError(f"{contract_path}: contract must be a JSON object")
    if obj.get("contract_version") != CONTRACT_VERSION:
        raise VirtualDatasetError(
            f"{contract_path}: unsupported contract_version {obj.get('contract_version')!r}, expected {CONTRACT_VERSION!r}"
        )
    actual_hash = hashlib.sha256(canonical_contract_bytes(obj)).hexdigest()
    recorded_hash = obj.get("contract_hash")
    if recorded_hash != actual_hash:
        raise VirtualDatasetError(
            f"{contract_path}: contract_hash mismatch (recorded={recorded_hash!r}, actual={actual_hash!r})"
        )
    if contract_path == DEFAULT_CONTRACT_PATH.resolve() and actual_hash != EXPECTED_CONTRACT_HASH:
        raise VirtualDatasetError(
            f"{contract_path}: pinned contract hash drifted (expected={EXPECTED_CONTRACT_HASH}, actual={actual_hash})"
        )
    return obj


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _resolve_safe_relpath(base_dir: Path, root_dir: Path, rel: Any, *, label: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise VirtualDatasetError(f"{label}: expected non-empty relative path string, got {rel!r}")
    if "\\" in rel or rel.startswith("/"):
        raise VirtualDatasetError(f"{label}: path must be POSIX relative, got {rel!r}")
    posix = PurePosixPath(rel)
    if posix.is_absolute() or any(part in ("..", "") for part in posix.parts):
        raise VirtualDatasetError(f"{label}: path traversal forbidden: {rel!r}")
    root_resolved = root_dir.resolve()
    candidate = base_dir / Path(*posix.parts)
    # Reject symlinks anywhere along the relative segment chain that escape root_dir.
    cur = base_dir
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            target = cur.resolve()
            if target != root_resolved and not target.is_relative_to(root_resolved):
                raise VirtualDatasetError(f"{label}: symlink escapes dataset root: {rel!r}")
    resolved = candidate.resolve()
    if resolved != root_resolved and not resolved.is_relative_to(root_resolved):
        raise VirtualDatasetError(f"{label}: resolved path escapes dataset root: {rel!r}")
    if not resolved.exists():
        raise VirtualDatasetError(f"{label}: referenced path missing: {rel!r}")
    return resolved


def _assert_no_model_coupling(obj: dict[str, Any], label: str) -> None:
    overlap = sorted(_FORBIDDEN_MODEL_KEYS & set(obj.keys()))
    if overlap:
        raise VirtualDatasetError(f"{label}: forbidden model-layer keys in dataset manifest: {overlap}")
    raw_text = json.dumps(obj, ensure_ascii=False)
    if "tensile-jev-4head" in raw_text:
        raise VirtualDatasetError(f"{label}: dataset manifest must not bind model contract 'tensile-jev-4head'")


def _load_real_source_ids(splits_dir: Path = DEFAULT_SPLITS_DIR) -> set[str]:
    ids: set[str] = set()
    if not splits_dir.is_dir():
        return ids
    for name in ("test.json", "fold_0_train.json", "fold_0_val.json", "fold_1_train.json", "fold_1_val.json",
                 "fold_2_train.json", "fold_2_val.json"):
        path = splits_dir / name
        if path.is_file():
            data = _load_json_file(path)
            ids.update(data.get("video_ids", ()))
    return ids


def _validate_acceptance(acc: Any, *, contract: dict[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(acc, dict):
        raise VirtualDatasetError(f"{label}: acceptance must be an object")
    required = {"status", "method", "sampled_n", "error_count", "reviewed_at", "notes"}
    missing = sorted(required - set(acc.keys()))
    if missing:
        raise VirtualDatasetError(f"{label}: acceptance missing fields {missing}")
    status = acc["status"]
    method = acc["method"]
    statuses = set(contract["acceptance"]["statuses"])
    methods = set(contract["acceptance"]["methods"])
    if status not in statuses:
        raise VirtualDatasetError(f"{label}: invalid acceptance.status {status!r}")
    if method not in methods:
        raise VirtualDatasetError(f"{label}: invalid acceptance.method {method!r}")
    allowed_methods = set(contract["acceptance"]["status_methods"][status])
    if method not in allowed_methods:
        raise VirtualDatasetError(f"{label}: acceptance.method {method!r} invalid for status {status!r}")
    sampled_n = acc["sampled_n"]
    error_count = acc["error_count"]
    if not _is_real_int(sampled_n) or sampled_n < 0:
        raise VirtualDatasetError(f"{label}: acceptance.sampled_n must be a nonnegative int")
    if not _is_real_int(error_count) or error_count < 0 or error_count > sampled_n:
        raise VirtualDatasetError(f"{label}: acceptance.error_count invalid ({error_count!r}/{sampled_n!r})")
    reviewed_at = acc["reviewed_at"]
    if reviewed_at is not None and (not isinstance(reviewed_at, str) or not reviewed_at.strip()):
        raise VirtualDatasetError(f"{label}: acceptance.reviewed_at must be non-empty string or null")
    if not isinstance(acc["notes"], str):
        raise VirtualDatasetError(f"{label}: acceptance.notes must be a string")
    if status == "sampled_accepted":
        if sampled_n <= 0 or not reviewed_at:
            raise VirtualDatasetError(f"{label}: sampled_accepted requires sampled_n > 0 and non-empty reviewed_at")
    elif status == "human_accepted":
        if not reviewed_at:
            raise VirtualDatasetError(f"{label}: human_accepted requires non-empty reviewed_at")
    return acc


def validate_virtual_timeline_entry(
    entry: dict[str, Any],
    *,
    pts: list[float],
    split: str,
    contract: dict[str, Any] | None = None,
    require_reviewed: bool = False,
) -> None:
    """Validate one virtual source timeline record against ``tensile-virtual-dataset/2``."""
    cfg = contract or load_contract()
    if split not in cfg["splits"]:
        raise VirtualDatasetError(f"unknown split {split!r}")
    if not isinstance(entry, dict):
        raise VirtualDatasetError("timeline entry must be an object")

    sid = entry.get("source_id")
    if not isinstance(sid, str) or not sid.strip():
        raise VirtualDatasetError("timeline entry missing source_id")
    label = f"{split}/timeline_v2:{sid}"

    vocabs = cfg["vocabularies"]
    expected_role = cfg["splits"][split]["fold_role"]
    fold_key = cfg["timeline"]["fold_key"]
    forbidden_fold_prefixes = tuple(cfg["timeline"]["forbidden_fold_prefixes"])

    fa = entry.get("fold_assignment")
    if not isinstance(fa, dict) or fa != {fold_key: expected_role}:
        raise VirtualDatasetError(f"{label}: fold_assignment must be {{{fold_key!r}: {expected_role!r}}}, got {fa!r}")
    if any(isinstance(k, str) and k.startswith(forbidden_fold_prefixes) for k in fa):
        raise VirtualDatasetError(f"{label}: real fold keys forbidden in virtual timeline: {fa!r}")

    qa_status = entry.get("qa_status")
    if qa_status not in vocabs["qa_statuses"]:
        raise VirtualDatasetError(f"{label}: invalid qa_status {qa_status!r}")
    if require_reviewed and qa_status != "reviewed":
        raise VirtualDatasetError(f"{label}: expected qa_status='reviewed', got {qa_status!r}")
    is_reviewed = qa_status == "reviewed"

    mat = entry.get("material_type")
    if mat not in vocabs["materials"]:
        raise VirtualDatasetError(f"{label}: invalid material_type {mat!r}")
    if entry.get("is_composite") is not (mat == "复材"):
        raise VirtualDatasetError(f"{label}: is_composite inconsistent with material_type {mat!r}")

    total_frames = entry.get("total_frames")
    duration = entry.get("duration_sec")
    fps = entry.get("fps")
    if not _is_real_int(total_frames) or total_frames != len(pts) or total_frames < 2:
        raise VirtualDatasetError(f"{label}: total_frames {total_frames!r} != len(pts) {len(pts)}")
    if not _is_finite_number(duration) or duration <= 0 or pts[-1] >= duration:
        raise VirtualDatasetError(
            f"{label}: invalid duration_sec {duration!r} (must be finite and > last frame pts {pts[-1]!r})"
        )
    if not _is_finite_number(fps) or fps <= 0:
        raise VirtualDatasetError(f"{label}: invalid fps {fps!r}")

    pts_set = set(pts)
    state = entry.get("source_state")
    if state not in vocabs["source_states"]:
        raise VirtualDatasetError(f"{label}: invalid source_state {state!r}")

    low, high = bounds(entry)
    precise = entry.get("t_frac_pre") is not None
    if precise != (entry.get("t_frac_post") is not None):
        raise VirtualDatasetError(f"{label}: t_frac_pre and t_frac_post must both be set or null")
    if precise and any(entry.get(k) is not None for k in ("fracture_range_lower_sec", "fracture_range_upper_sec")):
        raise VirtualDatasetError(f"{label}: precise fracture bounds conflict with range bounds")

    if state == "发生断裂":
        if low is None or high is None or not low < high:
            raise VirtualDatasetError(f"{label}: fractured source requires low < high bounds")
        if entry.get("authoritative_mode") not in vocabs["fracture_modes"]:
            raise VirtualDatasetError(f"{label}: invalid authoritative_mode {entry.get('authoritative_mode')!r}")
        if entry.get("authoritative_site") not in vocabs["fracture_sites"]:
            raise VirtualDatasetError(f"{label}: invalid authoritative_site {entry.get('authoritative_site')!r}")
        if is_reviewed and not precise and entry.get("boundary_reviewed") is not True:
            raise VirtualDatasetError(f"{label}: reviewed range fracture requires boundary_reviewed=True")
    elif state == "未断裂":
        if low is not None or high is not None:
            raise VirtualDatasetError(f"{label}: unfractured source cannot have fracture bounds")
        if entry.get("authoritative_mode") is not None or entry.get("authoritative_site") is not None:
            raise VirtualDatasetError(f"{label}: unfractured source must set authoritative_mode/site to null")
    else:  # 无法判断
        if high is not None:
            raise VirtualDatasetError(f"{label}: uncertain source cannot set upper fracture bound")
        if is_reviewed and entry.get("boundary_reviewed") is not True:
            raise VirtualDatasetError(f"{label}: reviewed uncertain source requires boundary_reviewed=True")

    if precise:
        for side in ("pre", "post"):
            idx = entry.get(f"fracture_frame_{side}")
            t_val = entry.get(f"t_frac_{side}")
            if not _is_real_int(idx) or not 0 <= idx < len(pts) or pts[idx] != t_val:
                raise VirtualDatasetError(f"{label}: fracture_frame_{side}={idx!r} mismatches t_frac_{side}={t_val!r}")

    neck = entry.get("t_necking_start")
    onset = entry.get("delamination_start_sec")
    unclamped_onset = entry.get("unclamped_start_sec")
    for field_name, t in (
        ("low", low), ("high", high), ("t_necking_start", neck),
        ("delamination_start_sec", onset), ("unclamped_start_sec", unclamped_onset),
    ):
        if t is not None and (not _is_finite_number(t) or not 0 <= t < duration or t not in pts_set):
            raise VirtualDatasetError(
                f"{label}: {field_name}={t!r} must be in [0, duration_sec) and an exact frame timestamp in pts"
            )

    neck_status = entry.get("necking_status")
    if neck_status not in vocabs["necking_statuses"]:
        raise VirtualDatasetError(f"{label}: invalid necking_status {neck_status!r} (pending is forbidden)")
    if (neck_status == "has_necking") != (neck is not None):
        raise VirtualDatasetError(f"{label}: necking_status={neck_status!r} inconsistent with t_necking_start={neck!r}")
    if neck is not None:
        if state != "未断裂" and (low is None or neck > low):
            raise VirtualDatasetError(f"{label}: t_necking_start must be <= last intact frame")
        if entry.get("necking_site") not in vocabs["fracture_sites"]:
            raise VirtualDatasetError(f"{label}: has_necking requires valid necking_site")
    elif entry.get("necking_site") is not None:
        raise VirtualDatasetError(f"{label}: necking_site must be null when necking_status != 'has_necking'")

    if "has_delamination" not in entry:
        raise VirtualDatasetError(f"{label}: missing required explicit has_delamination field")
    has_delam = entry["has_delamination"]
    if not entry["is_composite"]:
        if has_delam is not False or onset is not None:
            raise VirtualDatasetError(f"{label}: non-composite cannot have delamination")
    else:
        if has_delam is not None and not isinstance(has_delam, bool):
            raise VirtualDatasetError(f"{label}: has_delamination must be bool or null")
        if (has_delam is True) != (onset is not None):
            raise VirtualDatasetError(f"{label}: has_delamination inconsistent with delamination_start_sec")
        if is_reviewed and entry.get("delamination_reviewed") is not True:
            raise VirtualDatasetError(f"{label}: reviewed composite requires delamination_reviewed=True")

    if "has_unclamped" not in entry or "has_explosive_fracture" not in entry:
        raise VirtualDatasetError(f"{label}: missing required explicit has_unclamped or has_explosive_fracture field")
    has_unclamped = entry["has_unclamped"]
    if has_unclamped is not None and not isinstance(has_unclamped, bool):
        raise VirtualDatasetError(f"{label}: has_unclamped must be bool or null")
    if (has_unclamped is True) != (unclamped_onset is not None):
        raise VirtualDatasetError(f"{label}: has_unclamped inconsistent with unclamped_start_sec")

    has_explosive = entry["has_explosive_fracture"]
    if has_explosive is not None and not isinstance(has_explosive, bool):
        raise VirtualDatasetError(f"{label}: has_explosive_fracture must be bool or null")
    if state == "未断裂" and has_explosive is True:
        raise VirtualDatasetError(f"{label}: unfractured source cannot set has_explosive_fracture=True")

    allow_stop_at_dur = bool(cfg["timeline"].get("allow_span_stop_at_duration", True))

    def _validate_spans(raw_spans: Any, span_name: str) -> list[tuple[float, float]]:
        if not isinstance(raw_spans, list):
            raise VirtualDatasetError(f"{label}: {span_name} must be a list")
        parsed: list[tuple[float, float]] = []
        for item in raw_spans:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise VirtualDatasetError(f"{label}: invalid span {item!r} in {span_name}")
            a, b = item
            if not (_is_finite_number(a) and _is_finite_number(b)) or not 0 <= a < b <= duration:
                raise VirtualDatasetError(f"{label}: out-of-range span [{a!r}, {b!r}) in {span_name}")
            if a not in pts_set:
                raise VirtualDatasetError(f"{label}: span start {a!r} in {span_name} not in pts")
            stop_ok = (b in pts_set) or (allow_stop_at_dur and math.isclose(b, duration, abs_tol=1e-9))
            if not stop_ok:
                raise VirtualDatasetError(f"{label}: span stop {b!r} in {span_name} not in pts or duration_sec")
            parsed.append((float(a), float(b)))
        return merge_spans(parsed)

    ordinary = _validate_spans(entry.get("video_anomaly_spans", []), "video_anomaly_spans")
    severe = _validate_spans(entry.get("state_unjudgeable_spans", []), "state_unjudgeable_spans")
    unknown_spans = _validate_spans(entry.get("video_anomaly_unknown_spans", []), "video_anomaly_unknown_spans")
    if any(not any(a <= s < e <= b for a, b in ordinary) for s, e in severe):
        raise VirtualDatasetError(f"{label}: state_unjudgeable_spans must be covered by video_anomaly_spans")
    if any(t is not None and a <= t < b for t in (neck, onset, unclamped_onset) for a, b in severe):
        raise VirtualDatasetError(f"{label}: onset timestamp cannot fall inside state_unjudgeable_spans")

    flags = entry.get("audit_flags", [])
    if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
        raise VirtualDatasetError(f"{label}: audit_flags must be a list of strings")
    unknown_flags = sorted(set(flags) - set(vocabs["audit_flags"]))
    if unknown_flags:
        raise VirtualDatasetError(f"{label}: unknown audit_flags {unknown_flags}")

    if is_reviewed:
        if entry.get("review_version") != 2:
            raise VirtualDatasetError(f"{label}: reviewed timeline requires review_version=2")
        if entry.get("requires_anomaly_span") is True and not ordinary:
            raise VirtualDatasetError(f"{label}: reviewed timeline with requires_anomaly_span=True needs anomaly spans")
        if (entry.get("anomaly_reviewed") is not True
                or entry.get("source_video_anomaly_unknown")
                or entry.get("source_video_anomaly_unlocalized")
                or unknown_spans):
            raise VirtualDatasetError(f"{label}: reviewed timeline has unresolved anomaly flags")


def _load_and_validate_timestamps(
    ts_path: Path,
    *,
    contract: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    req_fields = set(contract["timestamps"]["required_fields"])
    records: dict[str, dict[str, Any]] = {}
    try:
        with gzip.open(ts_path, "rt", encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                rec = _loads_strict_json(line, f"{ts_path}:{lineno}")
                if not isinstance(rec, dict):
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: expected JSON object")
                missing = sorted(req_fields - set(rec.keys()))
                if missing:
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: missing fields {missing}")
                sid = rec["id"]
                if not isinstance(sid, str) or not sid.strip():
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: invalid id {sid!r}")
                if sid in records:
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: duplicate id {sid!r}")
                if not isinstance(rec["time_base"], str) or not rec["time_base"].strip():
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: invalid time_base")
                ft = rec["frame_ticks"]
                if ft is not None and (not _is_real_int(ft) or ft <= 0):
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: invalid frame_ticks {ft!r}")
                ts = rec["timestamp_sec"]
                if not isinstance(ts, list) or len(ts) < 2:
                    raise VirtualDatasetError(f"{ts_path}:{lineno}: timestamp_sec must have >= 2 frames")
                prev = -1.0
                parsed_ts: list[float] = []
                for idx, val in enumerate(ts):
                    if not _is_finite_number(val) or val < 0:
                        raise VirtualDatasetError(f"{ts_path}:{lineno}: invalid timestamp at frame {idx}: {val!r}")
                    fval = float(val)
                    if idx > 0 and fval <= prev:
                        raise VirtualDatasetError(f"{ts_path}:{lineno}: non-increasing timestamp at frame {idx}")
                    prev = fval
                    parsed_ts.append(fval)
                actual_hash = compute_pts_sha256(ts)
                if rec["pts_sha256"] != actual_hash:
                    raise VirtualDatasetError(
                        f"{ts_path}:{lineno}: pts_sha256 mismatch for {sid!r} "
                        f"(recorded={rec['pts_sha256']!r}, actual={actual_hash!r})"
                    )
                rec["timestamp_sec"] = parsed_ts
                records[sid] = rec
    except VirtualDatasetError:
        raise
    except OSError as exc:
        raise VirtualDatasetError(f"cannot read {ts_path}: {exc}") from exc
    return records


def _validate_pairs(
    pairs_path: Path,
    *,
    member_frames: dict[str, int],
    contract: dict[str, Any],
) -> list[dict[str, Any]]:
    data = _load_json_file(pairs_path)
    if not isinstance(data, list) or not data:
        raise VirtualDatasetError(f"{pairs_path}: pairs.json must be a non-empty list")
    expected_keys = set(contract["pairs"]["required_fields"])
    valid_criteria = set(contract["vocabularies"]["pair_criteria"])
    seen_groups: set[str] = set()
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise VirtualDatasetError(f"{pairs_path}[{idx}]: expected object")
        if set(item.keys()) != expected_keys:
            raise VirtualDatasetError(
                f"{pairs_path}[{idx}]: keys {sorted(item.keys())} != required {sorted(expected_keys)}"
            )
        gid = item["group_id"]
        if not isinstance(gid, str) or not gid.strip() or gid in seen_groups:
            raise VirtualDatasetError(f"{pairs_path}[{idx}]: invalid or duplicate group_id {gid!r}")
        seen_groups.add(gid)
        if item["criterion"] not in valid_criteria:
            raise VirtualDatasetError(f"{pairs_path}[{idx}]: invalid criterion {item['criterion']!r}")
        pos, ctrl = item["positive"], item["control"]
        if pos not in member_frames or ctrl not in member_frames or pos == ctrl:
            raise VirtualDatasetError(f"{pairs_path}[{idx}]: invalid positive/control pair ({pos!r}, {ctrl!r})")
        end_frames = item["original_common_end_frames"]
        limit = min(member_frames[pos], member_frames[ctrl])
        if (not isinstance(end_frames, list) or not end_frames
                or any(not _is_real_int(f) or not 0 <= f < limit for f in end_frames)
                or any(a >= b for a, b in zip(end_frames, end_frames[1:]))):
            raise VirtualDatasetError(f"{pairs_path}[{idx}]: invalid original_common_end_frames")
    return data


def _validate_curve_csv(
    csv_path: Path,
    *,
    pts: list[float],
    contract: dict[str, Any],
) -> None:
    req_cols = list(contract["curves"]["required_columns"])
    tol = float(contract["curves"]["time_tolerance_sec"])
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise VirtualDatasetError(f"{csv_path}: empty CSV") from exc
            if not header or any(not col or not col.strip() for col in header):
                raise VirtualDatasetError(f"{csv_path}: blank column name in header")
            if len(set(header)) != len(header):
                raise VirtualDatasetError(f"{csv_path}: duplicate column names in header")
            missing = [c for c in req_cols if c not in header]
            if missing:
                raise VirtualDatasetError(f"{csv_path}: missing required curve columns {missing}")
            col_idx = {c: header.index(c) for c in req_cols}
            expected_width = len(header)
            row_count = 0
            for expected_frame, row in enumerate(reader):
                if len(row) != expected_width:
                    raise VirtualDatasetError(
                        f"{csv_path}:{expected_frame + 2}: row width {len(row)} != header width {expected_width}"
                    )
                if expected_frame >= len(pts):
                    raise VirtualDatasetError(f"{csv_path}: more rows than video frames ({len(pts)})")
                try:
                    frame_val = int(row[col_idx["frame"]])
                except ValueError as exc:
                    raise VirtualDatasetError(f"{csv_path}:{expected_frame + 2}: invalid frame integer") from exc
                if frame_val != expected_frame:
                    raise VirtualDatasetError(
                        f"{csv_path}:{expected_frame + 2}: frame {frame_val} != expected {expected_frame}"
                    )
                for col in req_cols[1:]:
                    raw_val = row[col_idx[col]]
                    try:
                        fval = float(raw_val)
                    except ValueError as exc:
                        raise VirtualDatasetError(
                            f"{csv_path}:{expected_frame + 2}: non-numeric {col}={raw_val!r}"
                        ) from exc
                    if not math.isfinite(fval):
                        raise VirtualDatasetError(f"{csv_path}:{expected_frame + 2}: non-finite {col}={raw_val!r}")
                    if col == "time_s" and abs(fval - pts[expected_frame]) > tol:
                        raise VirtualDatasetError(
                            f"{csv_path}:{expected_frame + 2}: time_s {fval} deviates from pts {pts[expected_frame]} (> {tol})"
                        )
                row_count += 1
            if row_count != len(pts):
                raise VirtualDatasetError(f"{csv_path}: row count {row_count} != video frames {len(pts)}")
    except VirtualDatasetError:
        raise
    except OSError as exc:
        raise VirtualDatasetError(f"cannot read {csv_path}: {exc}") from exc


def _validate_split_dir(
    root_dir: Path,
    split_name: str,
    split_entry: dict[str, Any],
    *,
    contract: dict[str, Any],
    check_video_hashes: bool,
    check_curves: bool,
) -> dict[str, Any]:
    split_cfg = contract["splits"][split_name]
    split_dir = _resolve_safe_relpath(root_dir, root_dir, split_entry["path"], label=f"splits.{split_name}.path")
    if not split_dir.is_dir():
        raise VirtualDatasetError(f"splits.{split_name}.path is not a directory: {split_dir}")

    manifest_path = _resolve_safe_relpath(split_dir, root_dir, "manifest.json", label=f"{split_name}/manifest.json")
    manifest_sha = _sha256_file(manifest_path)
    if manifest_sha != split_entry["manifest_sha256"]:
        raise VirtualDatasetError(
            f"{split_name}/manifest.json sha256 mismatch "
            f"(top={split_entry['manifest_sha256']!r}, actual={manifest_sha!r})"
        )
    manifest = _load_json_file(manifest_path)
    if not isinstance(manifest, dict):
        raise VirtualDatasetError(f"{split_name}/manifest.json must be a JSON object")
    _assert_no_model_coupling(manifest, f"{split_name}/manifest.json")

    if manifest.get("schema") != CONTRACT_VERSION:
        raise VirtualDatasetError(f"{split_name}/manifest.json: invalid schema {manifest.get('schema')!r}")
    if manifest.get("contract_hash") != contract["contract_hash"]:
        raise VirtualDatasetError(f"{split_name}/manifest.json: contract_hash mismatch")
    if manifest.get("split") != split_name:
        raise VirtualDatasetError(f"{split_name}/manifest.json: split {manifest.get('split')!r} != {split_name!r}")
    if manifest.get("use") != split_cfg["use"] or split_entry.get("use") != split_cfg["use"]:
        raise VirtualDatasetError(f"{split_name}/manifest.json: use mismatch, expected {split_cfg['use']!r}")

    acc = _validate_acceptance(manifest.get("acceptance"), contract=contract, label=f"{split_name}/manifest.json")
    if acc["status"] != split_entry.get("acceptance_status"):
        raise VirtualDatasetError(
            f"{split_name}: acceptance status mismatch between top manifest "
            f"({split_entry.get('acceptance_status')!r}) and split manifest ({acc['status']!r})"
        )

    files_map = manifest.get("files")
    if not isinstance(files_map, dict):
        raise VirtualDatasetError(f"{split_name}/manifest.json: files must be an object")
    required_files = {"timeline_v2.json", contract["timestamps"]["file"]}
    if split_cfg["require_pairs"]:
        required_files.add(contract["pairs"]["file"])
    missing_files = sorted(required_files - set(files_map.keys()))
    if missing_files:
        raise VirtualDatasetError(f"{split_name}/manifest.json: files missing required entries {missing_files}")
    for rel, expected_sha in files_map.items():
        if not isinstance(expected_sha, str) or not _HEX64_RE.match(expected_sha):
            raise VirtualDatasetError(f"{split_name}/manifest.json: invalid sha256 for {rel!r}")
        file_path = _resolve_safe_relpath(split_dir, root_dir, rel, label=f"{split_name}.files[{rel}]")
        actual_sha = _sha256_file(file_path)
        if actual_sha != expected_sha:
            raise VirtualDatasetError(f"{split_name}/{rel}: sha256 mismatch")

    members = manifest.get("members")
    if not isinstance(members, list) or not members:
        raise VirtualDatasetError(f"{split_name}/manifest.json: members must be a non-empty list")
    if len(members) != split_entry.get("sources"):
        raise VirtualDatasetError(
            f"{split_name}: member count {len(members)} != top manifest sources {split_entry.get('sources')!r}"
        )

    ts_path = _resolve_safe_relpath(split_dir, root_dir, contract["timestamps"]["file"], label=f"{split_name}/timestamps")
    ts_records = _load_and_validate_timestamps(ts_path, contract=contract)

    tl_path = _resolve_safe_relpath(split_dir, root_dir, "timeline_v2.json", label=f"{split_name}/timeline_v2.json")
    tl_doc = _load_json_file(tl_path)
    if (not isinstance(tl_doc, dict)
            or tl_doc.get("schema") != CONTRACT_VERSION
            or tl_doc.get("version") != contract["timeline"]["version"]
            or tl_doc.get("domain") != contract["timeline"]["domain"]
            or tl_doc.get("split") != split_name
            or not isinstance(tl_doc.get("sources"), list)):
        raise VirtualDatasetError(f"{split_name}/timeline_v2.json: invalid header")

    timelines_by_id: dict[str, dict[str, Any]] = {}
    for entry in tl_doc["sources"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("source_id"), str):
            raise VirtualDatasetError(f"{split_name}/timeline_v2.json: invalid source entry")
        sid = entry["source_id"]
        if sid in timelines_by_id:
            raise VirtualDatasetError(f"{split_name}/timeline_v2.json: duplicate source_id {sid!r}")
        timelines_by_id[sid] = entry

    ar = contract["aspect_ratio"]
    vocabs = contract["vocabularies"]
    forbidden_virtual_prefixes = tuple(contract["isolation"]["forbidden_virtual_id_prefixes"])
    forbidden_train_prefixes = tuple(contract["isolation"]["forbidden_training_id_prefixes"])
    default_strain = manifest.get("strain_method")
    default_origin = manifest.get("curve_origin")

    members_by_id: dict[str, dict[str, Any]] = {}
    video_sha_set: set[str] = set()
    scene_families: set[int | str] = set()
    physics_sigs: set[str] = set()
    member_frames: dict[str, int] = {}

    for m in members:
        if not isinstance(m, dict):
            raise VirtualDatasetError(f"{split_name}/manifest.json: member must be an object")
        sid = m.get("id")
        if not isinstance(sid, str) or not sid.strip() or sid in members_by_id:
            raise VirtualDatasetError(f"{split_name}/manifest.json: invalid or duplicate member id {sid!r}")
        if sid.startswith(forbidden_virtual_prefixes):
            raise VirtualDatasetError(f"{split_name}: virtual id {sid!r} collides with real namespace")
        if split_name == "train":
            assert_training_ids_allowed(sid, error_cls=VirtualDatasetError)
            if sid.startswith(forbidden_train_prefixes):
                raise VirtualDatasetError(f"train: forbidden training id prefix {sid!r}")

        w, h = m.get("width"), m.get("height")
        if (not _is_real_int(w) or not _is_real_int(h)
                or w * ar["width_multiplier"] != h * ar["height_multiplier"]
                or (ar["require_even_dimensions"] and (w % 2 != 0 or h % 2 != 0))
                or min(w, h) < ar["min_short_edge_px"]
                or w * h > ar["max_pixels"]):
            raise VirtualDatasetError(f"{split_name}:{sid}: invalid 3:4 dimensions {w!r}x{h!r}")

        frames = m.get("frames")
        fps = m.get("fps")
        size_bytes = m.get("bytes")
        vsha = m.get("sha256")
        if not _is_real_int(frames) or frames < 2:
            raise VirtualDatasetError(f"{split_name}:{sid}: invalid frames {frames!r}")
        if not _is_finite_number(fps) or fps <= 0:
            raise VirtualDatasetError(f"{split_name}:{sid}: invalid fps {fps!r}")
        if not _is_real_int(size_bytes) or size_bytes <= 0:
            raise VirtualDatasetError(f"{split_name}:{sid}: invalid bytes {size_bytes!r}")
        if not isinstance(vsha, str) or not _HEX64_RE.match(vsha):
            raise VirtualDatasetError(f"{split_name}:{sid}: invalid video sha256 {vsha!r}")
        if m.get("material_type") not in vocabs["materials"]:
            raise VirtualDatasetError(f"{split_name}:{sid}: invalid material_type {m.get('material_type')!r}")

        sf = m.get("scene_family")
        if sf is not None:
            if isinstance(sf, bool) or not isinstance(sf, (int, str)) or (isinstance(sf, str) and not sf.strip()):
                raise VirtualDatasetError(f"{split_name}:{sid}: invalid scene_family {sf!r}")
            scene_families.add(sf)
        phys = m.get("physics")
        if phys is not None:
            if not isinstance(phys, str) or not _HEX64_RE.match(phys):
                raise VirtualDatasetError(f"{split_name}:{sid}: invalid physics signature {phys!r}")
            physics_sigs.add(phys)

        video_path = _resolve_safe_relpath(split_dir, root_dir, m.get("video"), label=f"{split_name}:{sid}.video")
        if check_video_hashes:
            if video_path.stat().st_size != size_bytes:
                raise VirtualDatasetError(f"{split_name}:{sid}: video byte size mismatch")
            if _sha256_file(video_path) != vsha:
                raise VirtualDatasetError(f"{split_name}:{sid}: video sha256 mismatch")

        video_sha_set.add(vsha)
        member_frames[sid] = frames
        members_by_id[sid] = m

    member_ids = set(members_by_id)
    if member_ids != set(timelines_by_id) or member_ids != set(ts_records):
        raise VirtualDatasetError(
            f"{split_name}: ID set mismatch across manifest ({len(member_ids)}), "
            f"timeline_v2 ({len(timelines_by_id)}), timestamps ({len(ts_records)})"
        )

    require_reviewed = acc["status"] == "human_accepted"
    for sid in sorted(member_ids):
        m = members_by_id[sid]
        ts_rec = ts_records[sid]
        tl_rec = timelines_by_id[sid]
        if len(ts_rec["timestamp_sec"]) != m["frames"]:
            raise VirtualDatasetError(f"{split_name}:{sid}: timestamps length mismatch")
        if ts_rec["pts_sha256"] != m.get("pts_sha256"):
            raise VirtualDatasetError(f"{split_name}:{sid}: pts_sha256 mismatch between manifest and timestamps")
        if tl_rec.get("material_type") != m["material_type"]:
            raise VirtualDatasetError(f"{split_name}:{sid}: material_type mismatch between manifest and timeline")
        validate_virtual_timeline_entry(
            tl_rec,
            pts=ts_rec["timestamp_sec"],
            split=split_name,
            contract=contract,
            require_reviewed=require_reviewed,
        )

    pairs_data = None
    if split_cfg["require_pairs"]:
        pairs_path = _resolve_safe_relpath(split_dir, root_dir, contract["pairs"]["file"], label=f"{split_name}/pairs.json")
        pairs_data = _validate_pairs(pairs_path, member_frames=member_frames, contract=contract)

    curves_paths: dict[str, Path] = {}
    if split_cfg["require_curves"]:
        valid_strain = set(vocabs["strain_methods"])
        valid_origin = set(vocabs["curve_origins"])
        for sid in sorted(member_ids):
            m = members_by_id[sid]
            strain = m.get("strain_method", default_strain)
            origin = m.get("curve_origin", default_origin)
            if strain not in valid_strain:
                raise VirtualDatasetError(f"{split_name}:{sid}: invalid strain_method {strain!r}")
            if origin not in valid_origin:
                raise VirtualDatasetError(f"{split_name}:{sid}: invalid curve_origin {origin!r}")
            csha = m.get("curve_sha256")
            if not isinstance(csha, str) or not _HEX64_RE.match(csha):
                raise VirtualDatasetError(f"{split_name}:{sid}: invalid curve_sha256 {csha!r}")
            cpath = _resolve_safe_relpath(split_dir, root_dir, m.get("curve"), label=f"{split_name}:{sid}.curve")
            if check_curves:
                if _sha256_file(cpath) != csha:
                    raise VirtualDatasetError(f"{split_name}:{sid}: curve sha256 mismatch")
                _validate_curve_csv(cpath, pts=ts_records[sid]["timestamp_sec"], contract=contract)
            curves_paths[sid] = cpath

    return {
        "split": split_name,
        "use": split_cfg["use"],
        "split_dir": split_dir,
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "acceptance": acc,
        "members": members_by_id,
        "timelines": timelines_by_id,
        "timestamps": ts_records,
        "pairs": pairs_data,
        "curves": curves_paths,
        "source_ids": member_ids,
        "video_sha256s": video_sha_set,
        "scene_families": scene_families,
        "physics_signatures": physics_sigs,
    }


def _parse_guard_split(
    guard_obj: Any,
    split_name: str,
    *,
    expected_sources: int,
    contract: dict[str, Any],
) -> dict[str, set[Any]]:
    if not isinstance(guard_obj, dict):
        raise VirtualDatasetError(f"non_train_guard.by_split.{split_name} must be an object")
    forbidden_virtual_prefixes = tuple(contract["isolation"]["forbidden_virtual_id_prefixes"])
    out: dict[str, set[Any]] = {}
    for key in ("source_ids", "video_sha256s", "scene_families", "physics_signatures"):
        vals = guard_obj.get(key)
        if not isinstance(vals, list):
            raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.{key} must be a list")
        if any(v is None for v in vals):
            raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.{key} cannot contain null")
        if key == "source_ids":
            for v in vals:
                if not isinstance(v, str) or not v.strip():
                    raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.source_ids contains invalid id {v!r}")
                if v.startswith(forbidden_virtual_prefixes):
                    raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.source_ids collides with real prefix: {v!r}")
            if len(set(vals)) != len(vals):
                raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.source_ids contains duplicates")
            if len(vals) != expected_sources:
                raise VirtualDatasetError(
                    f"non_train_guard.by_split.{split_name}.source_ids length {len(vals)} != declared sources {expected_sources}"
                )
        elif key == "video_sha256s":
            for v in vals:
                if not isinstance(v, str) or not _HEX64_RE.match(v):
                    raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.video_sha256s invalid hash {v!r}")
            if len(set(vals)) != len(vals):
                raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.video_sha256s contains duplicates")
            if expected_sources > 0 and not vals:
                raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.video_sha256s cannot be empty")
        elif key == "scene_families":
            for v in vals:
                if isinstance(v, bool) or not isinstance(v, (int, str)) or (isinstance(v, str) and not v.strip()):
                    raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.scene_families invalid value {v!r}")
            if len(set(vals)) != len(vals):
                raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.scene_families contains duplicates")
        else:  # physics_signatures
            for v in vals:
                if not isinstance(v, str) or not _HEX64_RE.match(v):
                    raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.physics_signatures invalid hash {v!r}")
            if len(set(vals)) != len(vals):
                raise VirtualDatasetError(f"non_train_guard.by_split.{split_name}.physics_signatures contains duplicates")
        out[key] = set(vals)
    return out


def validate_virtual_dataset(
    dataset_root: Path | str,
    *,
    check_video_hashes: bool = True,
    check_curves: bool = True,
    check_real_collisions: bool = True,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a ``tensile-virtual-dataset/2`` package (full or partial-split sync)."""
    cfg = contract or load_contract()
    root_dir = Path(dataset_root).resolve()
    if not root_dir.is_dir():
        raise VirtualDatasetError(f"dataset root not found: {root_dir}")

    top_path = _resolve_safe_relpath(root_dir, root_dir, "dataset_manifest.json", label="dataset_manifest.json")
    top = _load_json_file(top_path)
    if not isinstance(top, dict):
        raise VirtualDatasetError("dataset_manifest.json must be a JSON object")
    _assert_no_model_coupling(top, "dataset_manifest.json")

    if top.get("schema") != CONTRACT_VERSION:
        raise VirtualDatasetError(f"dataset_manifest.json: invalid schema {top.get('schema')!r}")
    if top.get("contract_hash") != cfg["contract_hash"]:
        raise VirtualDatasetError("dataset_manifest.json: contract_hash mismatch")
    version = top.get("dataset_version")
    if not isinstance(version, str) or not version.strip():
        raise VirtualDatasetError("dataset_manifest.json: dataset_version must be non-empty string")

    upstream = top.get("upstream")
    if not isinstance(upstream, dict):
        raise VirtualDatasetError("dataset_manifest.json: upstream must be an object")
    if not isinstance(upstream.get("repo"), str) or not upstream["repo"].strip():
        raise VirtualDatasetError("dataset_manifest.json: invalid upstream.repo")
    if not isinstance(upstream.get("git_commit"), str) or not _HEX40_RE.match(upstream["git_commit"]):
        raise VirtualDatasetError("dataset_manifest.json: upstream.git_commit must be 40-char lowercase hex")
    if not isinstance(upstream.get("working_tree_dirty"), bool):
        raise VirtualDatasetError("dataset_manifest.json: upstream.working_tree_dirty must be bool")
    if not isinstance(upstream.get("exported_at"), str) or not upstream["exported_at"].strip():
        raise VirtualDatasetError("dataset_manifest.json: invalid upstream.exported_at")

    splits_obj = top.get("splits")
    if not isinstance(splits_obj, dict) or not splits_obj:
        raise VirtualDatasetError("dataset_manifest.json: splits must be a non-empty object")
    unknown_splits = sorted(set(splits_obj.keys()) - set(cfg["splits"].keys()))
    if unknown_splits:
        raise VirtualDatasetError(f"dataset_manifest.json: unknown splits {unknown_splits}")

    has_formal_split = any(
        isinstance(info, dict) and info.get("acceptance_status") != "preview"
        for info in splits_obj.values()
    )
    if has_formal_split and upstream["working_tree_dirty"]:
        raise VirtualDatasetError("formal accepted virtual dataset cannot be exported from a dirty working tree")

    guard = top.get("non_train_guard")
    if not isinstance(guard, dict) or not isinstance(guard.get("by_split"), dict):
        raise VirtualDatasetError("dataset_manifest.json: non_train_guard.by_split is required")

    for split_name, split_entry in splits_obj.items():
        if not isinstance(split_entry, dict):
            raise VirtualDatasetError(f"dataset_manifest.json: splits.{split_name} must be an object")
        for req_key in ("path", "use", "sources", "manifest_sha256", "acceptance_status"):
            if req_key not in split_entry:
                raise VirtualDatasetError(f"dataset_manifest.json: splits.{split_name} missing {req_key!r}")
        if not _is_real_int(split_entry["sources"]) or split_entry["sources"] <= 0:
            raise VirtualDatasetError(f"dataset_manifest.json: splits.{split_name}.sources must be a positive int")

    declared_non_train = {s for s in splits_obj if s in _NON_TRAIN_SPLITS}
    guard_keys = set(guard["by_split"].keys())
    if guard_keys != declared_non_train:
        raise VirtualDatasetError(
            f"non_train_guard.by_split keys {sorted(guard_keys)} must match declared non-train splits "
            f"{sorted(declared_non_train)}"
        )
    guard_by_split: dict[str, dict[str, set[Any]]] = {}
    for non_train_name in sorted(declared_non_train):
        guard_by_split[non_train_name] = _parse_guard_split(
            guard["by_split"][non_train_name],
            non_train_name,
            expected_sources=splits_obj[non_train_name]["sources"],
            contract=cfg,
        )

    present_splits: dict[str, dict[str, Any]] = {}
    for split_name, split_entry in splits_obj.items():
        candidate = root_dir / str(split_entry["path"])
        if candidate.exists():
            data = _validate_split_dir(
                root_dir,
                split_name,
                split_entry,
                contract=cfg,
                check_video_hashes=check_video_hashes,
                check_curves=check_curves,
            )
            if data["manifest"].get("dataset_version") != version:
                raise VirtualDatasetError(f"{split_name}/manifest.json: dataset_version mismatch")
            present_splits[split_name] = data

    if not present_splits:
        raise VirtualDatasetError(f"no declared split directories exist under {root_dir}")

    # Verify non_train_guard matches every locally present non-train split exactly.
    for split_name, gsets in guard_by_split.items():
        if split_name in present_splits:
            pdata = present_splits[split_name]
            for key in ("source_ids", "video_sha256s", "scene_families", "physics_signatures"):
                if gsets[key] != pdata[key]:
                    raise VirtualDatasetError(
                        f"non_train_guard.by_split.{split_name}.{key} does not match {split_name}/manifest.json"
                    )

    # Cross-split disjointness across all known split sets (present splits + guard entries).
    split_sets: dict[str, dict[str, set[Any]]] = {}
    for split_name in splits_obj:
        if split_name in present_splits:
            pdata = present_splits[split_name]
            split_sets[split_name] = {
                k: pdata[k] for k in ("source_ids", "video_sha256s", "scene_families", "physics_signatures")
            }
        elif split_name in guard_by_split:
            split_sets[split_name] = guard_by_split[split_name]

    split_names = sorted(split_sets.keys())
    for i, left in enumerate(split_names):
        for right in split_names[i + 1:]:
            for field in ("source_ids", "video_sha256s", "scene_families", "physics_signatures"):
                overlap = split_sets[left][field] & split_sets[right][field]
                if overlap:
                    sample_val = sorted(str(v) for v in overlap)[:5]
                    raise VirtualDatasetError(
                        f"cross-split leakage on {field} between {left!r} and {right!r}: {sample_val}"
                    )

    if check_real_collisions:
        real_ids = _load_real_source_ids()
        exclusions = load_dev_exclusions()
        all_virtual_ids = set().union(*(s["source_ids"] for s in split_sets.values()))
        real_overlap = sorted(all_virtual_ids & real_ids)
        if real_overlap:
            raise VirtualDatasetError(f"virtual source_ids collide with real dataset splits: {real_overlap[:5]}")
        exclusions.assert_no_excluded(sorted(all_virtual_ids), context="virtual dataset")

    return {
        "dataset_root": root_dir,
        "dataset_version": version,
        "contract_version": CONTRACT_VERSION,
        "contract_hash": cfg["contract_hash"],
        "upstream": upstream,
        "declared_splits": sorted(splits_obj.keys()),
        "present_splits": present_splits,
        "non_train_guard": guard_by_split,
    }


def load_virtual_split(
    dataset_root: Path | str,
    split: str,
    *,
    allow_preview: bool = False,
    allow_training: bool = False,
    check_video_hashes: bool = True,
    check_curves: bool = True,
    check_real_collisions: bool = True,
) -> dict[str, Any]:
    """Load one validated split via ``dataset_manifest.json`` with explicit role/acceptance gates."""
    contract = load_contract()
    if split not in contract["splits"]:
        raise VirtualDatasetError(f"unknown virtual split {split!r}")
    split_cfg = contract["splits"][split]
    if allow_training and not split_cfg["allow_training"]:
        raise VirtualDatasetError(f"virtual split {split!r} (use={split_cfg['use']!r}) is permanently forbidden in training")
    if split == "train" and not allow_training:
        raise VirtualDatasetError("loading virtual 'train' split requires explicit allow_training=True opt-in")

    validated = validate_virtual_dataset(
        dataset_root,
        check_video_hashes=check_video_hashes,
        check_curves=check_curves,
        check_real_collisions=check_real_collisions,
        contract=contract,
    )
    if split not in validated["present_splits"]:
        raise VirtualDatasetError(f"virtual split {split!r} is not present under {validated['dataset_root']}")

    sdata = validated["present_splits"][split]
    acc_status = sdata["acceptance"]["status"]
    formal_statuses = set(split_cfg["formal_acceptance_statuses"])
    preview_only = acc_status not in formal_statuses
    if preview_only and not allow_preview:
        raise VirtualDatasetError(
            f"virtual split {split!r} has acceptance.status={acc_status!r} "
            f"(requires one of {sorted(formal_statuses)}; pass allow_preview=True only for preview debugging)"
        )

    forbidden_ids = set().union(*(g["source_ids"] for g in validated["non_train_guard"].values()))
    forbidden_hashes = set().union(*(g["video_sha256s"] for g in validated["non_train_guard"].values()))

    return {
        "dataset_root": validated["dataset_root"],
        "dataset_version": validated["dataset_version"],
        "contract_version": validated["contract_version"],
        "contract_hash": validated["contract_hash"],
        "split": split,
        "use": sdata["use"],
        "split_manifest_sha256": sdata["manifest_sha256"],
        "acceptance": sdata["acceptance"],
        "preview_only": preview_only,
        "forbidden_source_ids": frozenset(forbidden_ids),
        "forbidden_video_sha256s": frozenset(forbidden_hashes),
        "members": sdata["members"],
        "timelines": sdata["timelines"],
        "timestamps": sdata["timestamps"],
        "pairs": sdata["pairs"],
        "curves": sdata["curves"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a tensile-virtual-dataset/2 package.")
    parser.add_argument("dataset_root", type=Path, help="Path to virtual dataset root containing dataset_manifest.json")
    parser.add_argument("--split", choices=("train", "validation", "test", "curves"), default=None)
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--allow-preview", action="store_true")
    parser.add_argument("--skip-video-hashes", action="store_true")
    parser.add_argument("--skip-curves", action="store_true")
    args = parser.parse_args(argv)

    if args.split:
        loaded = load_virtual_split(
            args.dataset_root,
            args.split,
            allow_preview=args.allow_preview,
            allow_training=args.allow_training,
            check_video_hashes=not args.skip_video_hashes,
            check_curves=not args.skip_curves,
        )
        summary = {
            "dataset_version": loaded["dataset_version"],
            "contract_version": loaded["contract_version"],
            "split": loaded["split"],
            "use": loaded["use"],
            "sources": len(loaded["members"]),
            "acceptance_status": loaded["acceptance"]["status"],
            "preview_only": loaded["preview_only"],
        }
    else:
        validated = validate_virtual_dataset(
            args.dataset_root,
            check_video_hashes=not args.skip_video_hashes,
            check_curves=not args.skip_curves,
        )
        summary = {
            "dataset_version": validated["dataset_version"],
            "contract_version": validated["contract_version"],
            "contract_hash": validated["contract_hash"],
            "declared_splits": validated["declared_splits"],
            "present_splits": {
                name: {
                    "use": s["use"],
                    "sources": len(s["members"]),
                    "acceptance_status": s["acceptance"]["status"],
                }
                for name, s in validated["present_splits"].items()
            },
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
