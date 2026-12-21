"""Offline-testable Temporal Sensitivity Diagnostic for five-label VLM evaluation.

Diagnoses whether a VLM (base or fine-tuned) truly relies on temporal progression across
sampled video frames (e.g., ``未断裂 -> 发生断裂 -> 已断裂``, elongation, necking) versus
static single-frame appearance shortcuts.

Key guarantees:
- Read-only on source L3 PNG frames (never mutates original PNGs on disk); supports both
  8-frame and 16-frame ``five-label-input-record/3`` records with symlink, path-escape,
  PNG magic, lineage, and SHA-256 verification.
- Enforces DEC-007 exclusions (``data/splits/dev-exclusions.json``) and fail-closed
  refuses the sealed ``eval-test-v1`` test set (by subset ID, split, candidate ID, and
  source ID) across ``plan``, ``run``, and ``compare``.
- Tags every probe prediction with a distinct prefixed ``input_id``
  (``temporal_probe:<mode>:<seed_or_none>:<base_input_id>``) and records explicit
  ``probe_mode`` / ``frame_permutation`` metadata in sidecar ``.meta.json`` so probe
  outputs can never be confused with official Run A / Run B predictions.
- Strictly partitions comparison metrics by ``(source_type, width_band)`` across
  ``w_le_200``, ``w_200_400``, and ``w_gt_400`` per ``docs/eval/eval-subset.md`` §3
  (never pools label accuracy or flip rates across width bands).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from typing import Any, Iterable

from . import paths
from .backends import InferenceBackend, InferenceRequest, normalize_result
from .backends.fake_backend import FakeBackend
from .errors import InputError
from .exclusions import (
    DEFAULT_EXCLUSIONS_PATH,
    EVAL_SUBSET_SCHEMA,
    REPO_ROOT,
    V1_PINNED_MEMBERS,
    DevExclusions,
    candidate_ids_sha256,
    load_candidate_selection,
    load_dev_exclusions,
    verify_frozen_subset_samples,
)
from .frames import (
    DEFAULT_RESIZE,
    RECORD_SCHEMA,
    SAMPLING_RULE,
    SHORT_CLIP_POLICY,
    compute_record_input_id,
    read_records,
    sample_frame_indices,
    size_bucket,
    verify_lineage,
)
from .prompt_id import load_prompt
from .score import (
    FIELDS,
    IDENTITY,
    STATUS,
    _score_impl,
    aggregate,
    decode_file,
    field_metrics,
    ratio,
    read_json,
    read_jsonl,
    require_text,
)

PROBE_SCHEMA = "five-label-temporal-probe/1"
PLAN_SCHEMA = "five-label-temporal-probe-plan/1"
COMPARE_SCHEMA = "five-label-temporal-probe-compare/1"

SUPPORTED_RECORD_FRAME_COUNTS = (8, 16)
PERTURBATION_MODES = (
    "original",
    "reverse",
    "shuffle",
    "repeat_first",
    "repeat_mid",
    "repeat_last",
    "single_mid",
)
DEFAULT_SHUFFLE_SEED = 42

WIDTH_BANDS = ("w_le_200", "w_200_400", "w_gt_400")
MIN_SOURCES_FOR_RATIO = 3
LOW_SOURCE_SUPPRESSION_REASON = f"来源数 < {MIN_SOURCES_FOR_RATIO}，仅报计数与个案，不报比例"
DYNAMIC_PHENOMENA_FIELDS = ("断裂现象.伸长", "断裂现象.颈缩", "断裂现象.开裂")

FAKE_MAX_PIXELS_SCOPE = "fake_backend"
HTTP_MAX_PIXELS_SCOPE = "http_mm_processor_kwargs"
UNVERIFIED_HTTP_MAX_PIXELS_SCOPE = "http_server_default_unverified"
UNVERIFIED_MAX_PIXELS_SCOPES = frozenset({"not_applicable", UNVERIFIED_HTTP_MAX_PIXELS_SCOPE})
DECODE_CONFIG_KEYS = ("temperature", "max_tokens", "top_p", "seed")

SEALED_TEST_SUBSET_ID = "eval-test-v1"
SEALED_TEST_SPLITS = frozenset({"test_b1", "test"})
DEFAULT_SEALED_TEST_PATH = REPO_ROOT / "data" / "eval-subsets" / "eval-test-v1.json"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
SOURCE_PREFIX_RE = re.compile(r"^(video_\d+)(?:_|$)")
PROBE_INPUT_ID_RE = re.compile(r"^temporal_probe:([a-z_]+):(none|-?\d+):(.+)$")


# --------------------------------------------------------------------------------------
# Low-level validation & serialization helpers
# --------------------------------------------------------------------------------------
def _validate_safe_component(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in (".", "..")
        or "/" in value
        or "\\" in value
        or Path(value).name != value
    ):
        raise InputError(f"{label} must be a single safe path component, got {value!r}")
    return value


def _dumps_jsonl_line(obj: dict[str, Any]) -> str:
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
        .replace("\u0085", "\\u0085")
    )


def _validate_decode_config(decode_config: dict[str, Any] | None) -> None:
    if decode_config is None:
        return
    if not isinstance(decode_config, dict):
        raise InputError(f"decode_config must be a JSON object, got {type(decode_config).__name__}")
    if "temperature" in decode_config and decode_config["temperature"] is not None:
        val = decode_config["temperature"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
            raise InputError(f"temperature must be a finite number >= 0, got {val!r}")
    if "max_tokens" in decode_config and decode_config["max_tokens"] is not None:
        val = decode_config["max_tokens"]
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise InputError(f"max_tokens must be a positive integer, got {val!r}")
    if "top_p" in decode_config and decode_config["top_p"] is not None:
        val = decode_config["top_p"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0 or val > 1.0:
            raise InputError(f"top_p must be a finite number in (0, 1], got {val!r}")
    if "seed" in decode_config and decode_config["seed"] is not None:
        val = decode_config["seed"]
        if isinstance(val, bool) or not isinstance(val, int):
            raise InputError(f"seed must be an integer when set, got {val!r}")
    try:
        json.dumps(decode_config, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InputError(f"decode_config must be strictly JSON-serializable without NaN/Infinity: {exc}") from exc


def _normalize_decode_config(decode_config: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(decode_config, dict):
        raise InputError(f"{label} decode_config must be a JSON object, got {type(decode_config).__name__}")
    _validate_decode_config(decode_config)
    normalized: dict[str, Any] = {
        "temperature": float(decode_config["temperature"]) if decode_config.get("temperature") is not None else None,
        "max_tokens": int(decode_config["max_tokens"]) if decode_config.get("max_tokens") is not None else None,
        "top_p": float(decode_config["top_p"]) if decode_config.get("top_p") is not None else None,
        "seed": int(decode_config["seed"]) if decode_config.get("seed") is not None else None,
    }
    for key in sorted(decode_config):
        if key not in normalized:
            normalized[key] = decode_config[key]
    return normalized


# --------------------------------------------------------------------------------------
# Sealed eval-test-v1 fail-closed guard
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SealedTestGuard:
    """Fail-closed guard refusing sealed ``eval-test-v1`` subset, split, candidates, and sources."""

    path: str
    subset_id: str
    split: str
    candidate_ids: frozenset[str]
    source_ids: frozenset[str]

    def assert_not_sealed_subset_id(self, subset_id: str | None, *, context: str = "temporal_probe") -> None:
        if subset_id is None:
            return
        if not isinstance(subset_id, str) or not subset_id.strip():
            raise InputError(f"{context}: eval_subset_id must be a nonempty string, got {subset_id!r}")
        if subset_id.strip().lower() == SEALED_TEST_SUBSET_ID:
            raise InputError(
                f"{context}: temporal probing is strictly forbidden on sealed test subset {SEALED_TEST_SUBSET_ID!r}"
            )

    def assert_not_sealed_split(self, split: Any, *, context: str = "temporal_probe") -> None:
        if split is None:
            return
        if isinstance(split, str) and split.strip().lower() in SEALED_TEST_SPLITS:
            raise InputError(
                f"{context}: temporal probing is strictly forbidden on sealed test split {split!r}"
            )

    def find_violations(self, items: Iterable[Any]) -> list[dict[str, Any]]:
        violations: list[dict[str, Any]] = []
        for item in items:
            cid: str | None = None
            sid: str | None = None
            svid: str | None = None
            subset_id: str | None = None
            split: str | None = None
            if isinstance(item, str):
                cid = item
            elif isinstance(item, dict):
                # Support raw sample/record/prediction dicts and score.py row dicts wrapping "sample"/"prediction".
                inner = item.get("sample") if isinstance(item.get("sample"), dict) else item
                pred = item.get("prediction") if isinstance(item.get("prediction"), dict) else {}
                raw_cid = inner.get("candidate_id") or item.get("candidate_id") or pred.get("candidate_id")
                cid = raw_cid if isinstance(raw_cid, str) else None
                raw_sid = inner.get("source_id") or item.get("source_id")
                sid = raw_sid if isinstance(raw_sid, str) else None
                raw_svid = inner.get("source_video_id") or item.get("source_video_id")
                svid = raw_svid if isinstance(raw_svid, str) else None
                raw_sub = (
                    item.get("eval_subset_id")
                    or inner.get("eval_subset_id")
                    or pred.get("eval_subset_id")
                    or item.get("subset_id")
                )
                subset_id = raw_sub if isinstance(raw_sub, str) else None
                raw_split = item.get("split") or inner.get("split")
                split = raw_split if isinstance(raw_split, str) else None
            else:
                continue

            reasons: list[str] = []
            if subset_id is not None and subset_id.strip().lower() == SEALED_TEST_SUBSET_ID:
                reasons.append(f"sealed_subset_id:{subset_id}")
            if split is not None and split.strip().lower() in SEALED_TEST_SPLITS:
                reasons.append(f"sealed_split:{split}")
            if cid is not None and cid in self.candidate_ids:
                reasons.append(f"sealed_test_candidate:{cid}")
            if cid is not None and cid in self.source_ids:
                reasons.append(f"sealed_test_source:{cid}")
            if cid is not None:
                match = SOURCE_PREFIX_RE.match(cid)
                if match and match.group(1) in self.source_ids:
                    reasons.append(f"sealed_test_source_prefix:{match.group(1)}")
            if sid is not None and sid in self.source_ids:
                reasons.append(f"sealed_test_source:{sid}")
            if svid is not None and svid in self.source_ids:
                reasons.append(f"sealed_test_source:{svid}")
            if reasons:
                violations.append(
                    {
                        "candidate_id": cid,
                        "source_id": sid or svid,
                        "reasons": sorted(set(reasons)),
                    }
                )
        return violations

    def assert_no_sealed(self, items: Iterable[Any], *, context: str = "temporal_probe") -> None:
        violations = self.find_violations(items)
        if not violations:
            return
        preview = ", ".join(
            f"{v['candidate_id'] or v['source_id']}({';'.join(v['reasons'])})"
            for v in violations[:10]
        )
        suffix = f" ... (+{len(violations) - 10} more)" if len(violations) > 10 else ""
        raise InputError(
            f"{context}: contains {len(violations)} sealed {SEALED_TEST_SUBSET_ID} item(s) "
            f"[{preview}{suffix}]; temporal probing is strictly refused on the sealed test set"
        )


def _parse_sealed_test_file(target: Path, *, verify_official_pin: bool = True) -> SealedTestGuard:
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise InputError(f"cannot read sealed test subset file {target}: {exc}") from exc
    obj = decode_file(raw.decode("utf-8"), str(target))
    if not isinstance(obj, dict) or obj.get("schema") != EVAL_SUBSET_SCHEMA:
        raise InputError(f"{target}: expected {EVAL_SUBSET_SCHEMA!r} object for sealed test guard")
    subset_id = obj.get("subset_id")
    if subset_id != SEALED_TEST_SUBSET_ID:
        raise InputError(f"{target}: expected subset_id={SEALED_TEST_SUBSET_ID!r}, got {subset_id!r}")
    split = obj.get("split")
    if not isinstance(split, str) or not split.strip():
        raise InputError(f"{target}: sealed test subset missing split")
    cids = obj.get("candidate_ids")
    sids = obj.get("source_ids")
    if not isinstance(cids, list) or not cids or any(not isinstance(c, str) or not c.strip() for c in cids):
        raise InputError(f"{target}: sealed test subset missing nonempty candidate_ids")
    if not isinstance(sids, list) or not sids or any(not isinstance(s, str) or not s.strip() for s in sids):
        raise InputError(f"{target}: sealed test subset missing nonempty source_ids")
    if verify_official_pin:
        pin = V1_PINNED_MEMBERS[SEALED_TEST_SUBSET_ID]
        if (
            len(cids) != pin["candidate_count"]
            or len(set(sids)) != pin["source_count"]
            or candidate_ids_sha256(cids) != pin["candidate_ids_sha256"]
        ):
            raise InputError(
                f"{target}: sealed test subset {SEALED_TEST_SUBSET_ID!r} fingerprint mismatch; "
                "refusing to weaken sealed test guard"
            )
    return SealedTestGuard(
        path=str(target),
        subset_id=subset_id,
        split=split,
        candidate_ids=frozenset(cids),
        source_ids=frozenset(sids),
    )


def load_sealed_test_guard(path: Path | str | None = None) -> SealedTestGuard:
    """Load the official ``eval-test-v1`` sealed test guard fail-closed."""
    official = _parse_sealed_test_file(DEFAULT_SEALED_TEST_PATH, verify_official_pin=True)
    if path is None:
        return official
    target = Path(path)
    if target.resolve() == DEFAULT_SEALED_TEST_PATH.resolve():
        return official
    extra = _parse_sealed_test_file(target, verify_official_pin=False)
    return SealedTestGuard(
        path=official.path,
        subset_id=official.subset_id,
        split=official.split,
        candidate_ids=official.candidate_ids | extra.candidate_ids,
        source_ids=official.source_ids | extra.source_ids,
    )


# --------------------------------------------------------------------------------------
# Deterministic perturbation modes & probe input_id
# --------------------------------------------------------------------------------------
def resolve_probe_seed(mode: str, seed: int | None = None) -> int | None:
    """Validate and resolve effective perturbation seed for ``mode``."""
    if mode not in PERTURBATION_MODES:
        raise InputError(f"unsupported probe mode {mode!r}; expected one of {PERTURBATION_MODES}")
    if mode == "shuffle":
        if seed is None:
            return DEFAULT_SHUFFLE_SEED
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InputError(f"probe seed must be an integer for mode='shuffle', got {seed!r}")
        return seed
    if seed is not None:
        raise InputError(f"probe seed is only supported for mode='shuffle', got seed={seed!r} for mode={mode!r}")
    return None


def _sattolo_cycle(n: int, rng: random.Random) -> list[int]:
    """Produce a single cycle of length ``n`` (guaranteed derangement and != reverse for n >= 3)."""
    items = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(0, i)
        items[i], items[j] = items[j], items[i]
    return items


def compute_permutation(
    num_frames: int,
    mode: str,
    *,
    seed: int | None = None,
    salt: str | None = None,
) -> tuple[int, ...]:
    """Compute a deterministic frame index permutation for ``num_frames`` frames.

    Returns a tuple of 0-based indices into the original ordered L3 frames:
    - ``original``: ``(0, 1, ..., K-1)``
    - ``reverse``: ``(K-1, ..., 1, 0)`` (requires ``K >= 2``)
    - ``shuffle``: deterministic seeded derangement (no fixed points, guaranteed
      ``!= original`` and ``!= reverse`` for ``K >= 3``; fails closed for ``K < 3``)
    - ``repeat_first``: ``(0,) * K`` (requires ``K >= 2``)
    - ``repeat_mid``: ``(K // 2,) * K`` (requires ``K >= 2``)
    - ``repeat_last``: ``(K - 1,) * K`` (requires ``K >= 2``)
    - ``single_mid``: ``(K // 2,)`` (1-frame static probe, ``len == 1``)
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames <= 0:
        raise InputError(f"num_frames must be a positive integer, got {num_frames!r}")
    if mode not in PERTURBATION_MODES:
        raise InputError(f"unsupported probe mode {mode!r}; expected one of {PERTURBATION_MODES}")
    effective_seed = resolve_probe_seed(mode, seed)
    if salt is not None and (not isinstance(salt, str) or not salt.strip()):
        raise InputError(f"salt must be a nonempty string or None, got {salt!r}")

    if mode == "original":
        return tuple(range(num_frames))
    if mode == "single_mid":
        return (num_frames // 2,)
    if mode == "reverse":
        if num_frames < 2:
            raise InputError(f"mode='reverse' requires num_frames >= 2, got {num_frames}")
        return tuple(range(num_frames - 1, -1, -1))
    if mode == "repeat_first":
        if num_frames < 2:
            raise InputError(f"mode='repeat_first' requires num_frames >= 2, got {num_frames}")
        return (0,) * num_frames
    if mode == "repeat_mid":
        if num_frames < 2:
            raise InputError(f"mode='repeat_mid' requires num_frames >= 2, got {num_frames}")
        return (num_frames // 2,) * num_frames
    if mode == "repeat_last":
        if num_frames < 2:
            raise InputError(f"mode='repeat_last' requires num_frames >= 2, got {num_frames}")
        return (num_frames - 1,) * num_frames

    # mode == "shuffle"
    if num_frames < 3:
        raise InputError(
            f"mode='shuffle' requires num_frames >= 3 for a derangement distinct from original and reverse, "
            f"got {num_frames}"
        )
    assert effective_seed is not None
    seed_material = f"temporal_probe:v1:shuffle:{effective_seed}:{num_frames}:{salt or ''}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(seed_material).digest(), "big"))
    original = list(range(num_frames))
    reversed_order = list(range(num_frames - 1, -1, -1))
    for _ in range(256):
        perm = list(original)
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(num_frames)) and perm != original and perm != reversed_order:
            return tuple(perm)
    # Deterministic mathematical fallback: a single cycle of length >= 3 is always a derangement
    # and never equals reverse (which contains 2-cycles {0, K-1}).
    fallback = _sattolo_cycle(num_frames, rng)
    assert all(fallback[i] != i for i in range(num_frames))
    assert fallback != original and fallback != reversed_order
    return tuple(fallback)


def probe_input_id(base_input_id: str, *, mode: str, seed: int | None = None) -> str:
    """Build anti-contamination probe ``input_id`` distinct from official Run A / Run B IDs."""
    if not isinstance(base_input_id, str) or not base_input_id.strip():
        raise InputError(f"base_input_id must be a nonempty string, got {base_input_id!r}")
    if base_input_id.startswith("temporal_probe:") or base_input_id.startswith("no_image:"):
        raise InputError(f"base_input_id must be an unprefixed record input_id, got {base_input_id!r}")
    effective_seed = resolve_probe_seed(mode, seed)
    seed_token = str(effective_seed) if effective_seed is not None else "none"
    return f"temporal_probe:{mode}:{seed_token}:{base_input_id}"


def parse_probe_input_id(input_id: str) -> tuple[str, int | None, str] | None:
    """Parse ``temporal_probe:<mode>:<seed_or_none>:<base_input_id>`` or return ``None``."""
    if not isinstance(input_id, str):
        return None
    if not input_id.startswith("temporal_probe:"):
        return None
    match = PROBE_INPUT_ID_RE.match(input_id)
    if not match:
        raise InputError(f"malformed temporal_probe input_id: {input_id!r}")
    mode, seed_raw, base_id = match.groups()
    if mode not in PERTURBATION_MODES:
        raise InputError(f"prediction input_id carries unknown probe mode {mode!r}: {input_id}")
    if not base_id.strip():
        raise InputError(f"prediction input_id has empty base_input_id: {input_id!r}")
    if base_id.startswith("temporal_probe:") or base_id.startswith("no_image:"):
        raise InputError(f"prediction input_id wraps forbidden base_input_id {base_id!r}: {input_id!r}")
    seed = None if seed_raw == "none" else int(seed_raw)
    if mode == "shuffle" and seed is None:
        raise InputError(f"shuffle probe input_id must carry an integer seed, got {input_id!r}")
    resolve_probe_seed(mode, seed)
    return mode, seed, base_id


# --------------------------------------------------------------------------------------
# Record, manifest, and read-only L3 frame verification (supports K=8 and K=16)
# --------------------------------------------------------------------------------------
def _validate_manifest_samples(
    manifest: Any,
    *,
    exclusions: DevExclusions | None = None,
    enforce_exclusions: bool = True,
    sealed_guard: SealedTestGuard | None = None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("samples"), list):
        raise InputError("manifest must contain samples array")
    guard = sealed_guard if sealed_guard is not None else load_sealed_test_guard()
    guard.assert_not_sealed_subset_id(manifest.get("eval_subset_id"), context="temporal_probe manifest")
    guard.assert_not_sealed_split(manifest.get("split"), context="temporal_probe manifest")
    samples: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(manifest["samples"]):
        if not isinstance(row, dict):
            raise InputError(f"manifest sample[{index}] must be object, got {type(row).__name__}")
        if "candidate_id" not in row:
            raise InputError(f"manifest sample[{index}] missing candidate_id")
        cid = row["candidate_id"]
        if not isinstance(cid, str) or not cid.strip():
            raise InputError(f"manifest sample[{index}] has invalid candidate_id: {cid!r}")
        if cid in samples:
            raise InputError(f"duplicate candidate_id in manifest: {cid}")
        samples[cid] = row
    guard.assert_no_sealed(list(samples.values()), context="temporal_probe manifest")
    if enforce_exclusions:
        active_exclusions = exclusions if exclusions is not None else load_dev_exclusions()
        active_exclusions.assert_no_excluded(list(samples.values()), context="temporal_probe manifest")
    return samples


def _validate_record_against_manifest(record: Any, samples: dict[str, dict[str, Any]]) -> str:
    if not isinstance(record, dict):
        raise InputError("input record must be object")
    for key in ("candidate_id", "clip_sha256", "input_id", "manifest_sha256", "record_schema"):
        require_text(record, key, "input record")
    cid = record["candidate_id"]
    sample = samples.get(cid)
    if sample is None:
        raise InputError(f"input record candidate absent from manifest: {cid}")
    for key, want in (
        ("clip_sha256", sample.get("clip_sha256")),
        ("record_schema", RECORD_SCHEMA),
        ("manifest_sha256", sample.get("manifest_sha256")),
    ):
        if record[key] != want:
            raise InputError(f"{cid}: record {key} {record[key]!r} != expected {want!r}")
    return cid


def _record_sampling_policy(record: dict[str, Any]) -> dict[str, Any]:
    cid = record.get("candidate_id", "<unknown>")
    sampling = record.get("sampling")
    if isinstance(sampling, dict):
        policy = {
            "sampling_rule": sampling.get("sampling_rule"),
            "target_frame_count": sampling.get("target_frame_count"),
            "short_clip_policy": sampling.get("short_clip_policy"),
            "resize": sampling.get("resize"),
        }
    else:
        frames = record.get("frames")
        c2m = (
            frames[0].get("frame_index_mapping", {}).get("clip_to_model_input")
            if isinstance(frames, list) and frames and isinstance(frames[0], dict)
            else None
        )
        if not isinstance(c2m, dict):
            raise InputError(f"{cid}: missing sampling metadata")
        policy = {
            "sampling_rule": c2m.get("sampling_rule"),
            "target_frame_count": c2m.get("target_frame_count"),
            "short_clip_policy": c2m.get("short_clip_policy"),
            "resize": c2m.get("resize"),
        }
    target_k = policy.get("target_frame_count")
    if isinstance(target_k, bool) or not isinstance(target_k, int) or target_k not in SUPPORTED_RECORD_FRAME_COUNTS:
        raise InputError(
            f"{cid}: temporal_probe requires target_frame_count in {SUPPORTED_RECORD_FRAME_COUNTS}, "
            f"got {target_k!r}"
        )
    expected = {
        "sampling_rule": SAMPLING_RULE,
        "target_frame_count": target_k,
        "short_clip_policy": SHORT_CLIP_POLICY,
        "resize": DEFAULT_RESIZE,
    }
    if policy != expected:
        raise InputError(
            f"{cid}: sampling policy {policy!r} != required contract {expected!r}"
        )
    return policy


def _record_width_and_bucket(record: dict[str, Any]) -> tuple[int, str]:
    cid = record.get("candidate_id", "<unknown>")
    media = record.get("media")
    if not isinstance(media, dict):
        raise InputError(f"{cid}: record missing media block for width band resolution")
    width = media.get("width")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise InputError(f"{cid}: record.media.width must be a positive integer, got {width!r}")
    computed = size_bucket(width)
    declared = media.get("size_bucket")
    if declared is not None and declared != computed:
        raise InputError(
            f"{cid}: record.media.size_bucket {declared!r} disagrees with width={width} ({computed!r})"
        )
    return width, computed


def _validate_record_frame_metadata(record: dict[str, Any], expected_k: int) -> list[dict[str, Any]]:
    cid = record["candidate_id"]
    _validate_safe_component(cid, "candidate_id")
    raw_frames = record.get("frames")
    if not isinstance(raw_frames, list) or len(raw_frames) != expected_k:
        got = len(raw_frames) if isinstance(raw_frames, list) else type(raw_frames).__name__
        raise InputError(f"{cid}: expected exactly {expected_k} frames, got {got}")
    ordered = sorted(
        raw_frames,
        key=lambda item: item.get("display_order", -1) if isinstance(item, dict) else -1,
    )
    lineage_media = record.get("lineage_media") if isinstance(record.get("lineage_media"), dict) else {}
    l2_layer = lineage_media.get("l2") if isinstance(lineage_media.get("l2"), dict) else {}
    media = record.get("media") if isinstance(record.get("media"), dict) else {}
    l2_total = l2_layer.get("total_frames") if "total_frames" in l2_layer else media.get("total_frames")
    if not isinstance(l2_total, int) or isinstance(l2_total, bool) or l2_total < len(ordered):
        raise InputError(
            f"{cid}: L2 total_frames must be an integer >= {len(ordered)} for {SAMPLING_RULE} (got {l2_total!r})"
        )
    expected_indices = sample_frame_indices(l2_total, len(ordered))
    actual_indices = [item.get("clip_frame_index") if isinstance(item, dict) else None for item in ordered]
    if actual_indices != expected_indices:
        raise InputError(
            f"{cid}: clip_frame_index sequence {actual_indices} != expected {expected_indices} "
            f"for total_frames={l2_total}, K={len(ordered)}"
        )
    seen_images: set[str] = set()
    for expected_order, entry in enumerate(ordered):
        if not isinstance(entry, dict):
            raise InputError(f"{cid}: frames[{expected_order}] must be object")
        if entry.get("display_order") != expected_order:
            raise InputError(
                f"{cid}: frames display_order must be contiguous 0..{len(ordered) - 1}, "
                f"got {entry.get('display_order')!r}"
            )
        image_name = _validate_safe_component(entry.get("image"), f"{cid}: frames[{expected_order}].image")
        if image_name in seen_images:
            raise InputError(f"{cid}: duplicate frame image filename across sampled frames: {image_name!r}")
        seen_images.add(image_name)
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
            raise InputError(f"{cid}: frames[{expected_order}].sha256 missing or invalid")
    return ordered


def _resolve_record_frames(
    record: dict[str, Any],
    frames_dir: Path,
    expected_k: int,
) -> tuple[list[dict[str, Any]], tuple[Path, ...], tuple[float, ...], tuple[bytes, ...]]:
    cid = record["candidate_id"]
    ordered = _validate_record_frame_metadata(record, expected_k)
    if frames_dir.is_symlink():
        raise InputError(f"frames_dir must not be a symlink: {frames_dir}")
    if not frames_dir.is_dir():
        raise InputError(f"frames_dir does not exist or is not a directory: {frames_dir}")
    root_dir = frames_dir.resolve()
    raw_clip_dir = frames_dir / cid
    if raw_clip_dir.is_symlink():
        raise InputError(f"{cid}: candidate frame directory must not be a symlink: {raw_clip_dir}")
    clip_dir = raw_clip_dir.resolve()
    try:
        clip_dir.relative_to(root_dir)
    except ValueError as exc:
        raise InputError(f"{cid}: candidate frame directory escapes frames_dir: {clip_dir}") from exc
    if not clip_dir.is_dir():
        raise InputError(f"{cid}: candidate frame directory missing: {clip_dir}")

    frame_paths: list[Path] = []
    frame_pts: list[float] = []
    frame_bytes: list[bytes] = []
    for entry in ordered:
        image_name = entry["image"]
        raw_img_path = clip_dir / image_name
        if raw_img_path.is_symlink():
            raise InputError(f"{cid}: L3 frame PNG must not be a symlink: {raw_img_path}")
        img_path = raw_img_path.resolve()
        try:
            img_path.relative_to(clip_dir)
        except ValueError as exc:
            raise InputError(f"{cid}: L3 frame PNG escapes candidate directory: {img_path}") from exc
        if not img_path.is_file():
            raise InputError(f"{cid}: L3 frame PNG missing on disk: {img_path}")

        raw_bytes = img_path.read_bytes()
        if not raw_bytes.startswith(PNG_MAGIC):
            raise InputError(f"{cid}: L3 frame is not a valid PNG file: {img_path}")
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        expected_sha = entry["sha256"]
        if actual_sha != expected_sha:
            raise InputError(
                f"{cid}: L3 frame PNG sha256 mismatch for {img_path}: expected {expected_sha}, got {actual_sha}"
            )
        frame_paths.append(img_path)
        frame_bytes.append(raw_bytes)
        pts = entry.get("pts_seconds")
        if isinstance(pts, (int, float)) and not isinstance(pts, bool):
            frame_pts.append(float(pts))
    return ordered, tuple(frame_paths), tuple(frame_pts), tuple(frame_bytes)


def _resolve_and_verify_subset(
    records: list[dict[str, Any]],
    samples: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    *,
    eval_subset_id: str | None = None,
    sealed_guard: SealedTestGuard | None = None,
) -> str | None:
    guard = sealed_guard if sealed_guard is not None else load_sealed_test_guard()
    seen: set[str] = set()
    if eval_subset_id is not None:
        guard.assert_not_sealed_subset_id(eval_subset_id, context="temporal_probe")
        seen.add(eval_subset_id)
    manifest_subset_id = manifest.get("eval_subset_id") if isinstance(manifest, dict) else None
    if manifest_subset_id is not None:
        guard.assert_not_sealed_subset_id(manifest_subset_id, context="temporal_probe manifest")
        seen.add(manifest_subset_id)
    for rec in records:
        if isinstance(rec, dict):
            guard.assert_not_sealed_split(rec.get("split"), context="temporal_probe record")
            if rec.get("eval_subset_id") is not None:
                guard.assert_not_sealed_subset_id(rec["eval_subset_id"], context="temporal_probe record")
                seen.add(rec["eval_subset_id"])
    if len(seen) > 1:
        raise InputError(f"temporal_probe eval_subset_id mismatch across inputs: {sorted(seen)}")
    effective = next(iter(seen)) if seen else None
    if effective is not None:
        verify_frozen_subset_samples(effective, samples.values(), context="temporal_probe manifest")
    return effective


def _prepare_validated_records(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    frames_dir: Path | None = None,
    verify_record_lineage: bool = True,
    exclusions: DevExclusions | None = None,
    enforce_exclusions: bool = True,
    eval_subset_id: str | None = None,
    sealed_guard: SealedTestGuard | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any] | None, str | None]:
    """Validate records, manifest, DEC-007, sealed test guard, and optional on-disk PNGs."""
    if not isinstance(records, list) or not records:
        raise InputError("temporal_probe requires at least one input record")
    guard = sealed_guard if sealed_guard is not None else load_sealed_test_guard()
    samples = _validate_manifest_samples(
        manifest,
        exclusions=exclusions,
        enforce_exclusions=enforce_exclusions,
        sealed_guard=guard,
    )
    guard.assert_no_sealed(records, context="temporal_probe records")
    if enforce_exclusions:
        active_exclusions = exclusions if exclusions is not None else load_dev_exclusions()
        active_exclusions.assert_no_excluded(records, context="temporal_probe records")
    effective_subset_id = _resolve_and_verify_subset(
        records, samples, manifest, eval_subset_id=eval_subset_id, sealed_guard=guard
    )

    prepared: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    batch_policy: dict[str, Any] | None = None
    for record in records:
        cid = _validate_record_against_manifest(record, samples)
        if cid in seen_cids:
            raise InputError(f"duplicate candidate_id in input records: {cid}")
        seen_cids.add(cid)
        if verify_record_lineage:
            if failures := verify_lineage(record):
                raise InputError(f"{cid}: lineage check failed: {' | '.join(failures)}")
        policy = _record_sampling_policy(record)
        if batch_policy is None:
            batch_policy = policy
        elif policy != batch_policy:
            raise InputError(
                f"{cid}: mixed sampling policies within one probe batch "
                f"({policy!r} != {batch_policy!r})"
            )
        expected_k = policy["target_frame_count"]
        width, bucket = _record_width_and_bucket(record)
        if frames_dir is not None:
            ordered, _paths, _pts, frame_bytes = _resolve_record_frames(record, frames_dir, expected_k)
            actual_shas = [hashlib.sha256(raw).hexdigest() for raw in frame_bytes]
            expected_input_id = compute_record_input_id(record, frame_sha256s=actual_shas)
        else:
            ordered = _validate_record_frame_metadata(record, expected_k)
            expected_input_id = compute_record_input_id(record)
        if record.get("input_id") != expected_input_id:
            raise InputError(
                f"{cid}: record input_id {record.get('input_id')!r} != expected {expected_input_id!r}"
            )
        prepared.append(
            {
                "candidate_id": cid,
                "sample": samples[cid],
                "record": record,
                "ordered_frames": ordered,
                "source_num_frames": expected_k,
                "width": width,
                "size_bucket": bucket,
            }
        )
    return prepared, samples, batch_policy, effective_subset_id


# --------------------------------------------------------------------------------------
# Subcommand 1: plan (pure dry-run inspection)
# --------------------------------------------------------------------------------------
def build_probe_plan(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    modes: Iterable[str],
    probe_seed: int | None = None,
    frames_dir: Path | None = None,
    verify_record_lineage: bool = True,
    exclusions: DevExclusions | None = None,
    enforce_exclusions: bool = True,
    eval_subset_id: str | None = None,
    sealed_guard: SealedTestGuard | None = None,
) -> dict[str, Any]:
    """Build a deterministic JSON-serializable perturbation plan without calling any backend."""
    mode_list = list(modes)
    if not mode_list:
        raise InputError("at least one perturbation mode must be specified")
    seen_modes: set[str] = set()
    for mode in mode_list:
        if mode not in PERTURBATION_MODES:
            raise InputError(f"unsupported probe mode {mode!r}; expected one of {PERTURBATION_MODES}")
        if mode in seen_modes:
            raise InputError(f"duplicate probe mode in plan: {mode!r}")
        seen_modes.add(mode)
    if probe_seed is not None and "shuffle" not in seen_modes:
        raise InputError(
            f"--probe-seed ({probe_seed!r}) is only valid when 'shuffle' is among selected modes ({mode_list})"
        )
    effective_shuffle_seed = resolve_probe_seed("shuffle", probe_seed) if "shuffle" in seen_modes else None

    prepared, _samples, batch_policy, effective_subset_id = _prepare_validated_records(
        records,
        manifest,
        frames_dir=frames_dir,
        verify_record_lineage=verify_record_lineage,
        exclusions=exclusions,
        enforce_exclusions=enforce_exclusions,
        eval_subset_id=eval_subset_id,
        sealed_guard=sealed_guard,
    )

    band_counts: dict[str, dict[str, Any]] = {}
    for band in WIDTH_BANDS:
        band_items = [p for p in prepared if p["size_bucket"] == band]
        band_counts[band] = {
            "clips": len(band_items),
            "sources": len({p["sample"]["source_id"] for p in band_items}),
        }

    plans_by_mode: dict[str, list[dict[str, Any]]] = {}
    for mode in mode_list:
        mode_seed = effective_shuffle_seed if mode == "shuffle" else None
        entries: list[dict[str, Any]] = []
        for item in prepared:
            cid = item["candidate_id"]
            record = item["record"]
            ordered = item["ordered_frames"]
            source_k = item["source_num_frames"]
            perm = compute_permutation(source_k, mode, seed=mode_seed, salt=cid)
            entries.append(
                {
                    "candidate_id": cid,
                    "source_id": item["sample"]["source_id"],
                    "source_type": item["sample"]["source_type"],
                    "width": item["width"],
                    "size_bucket": item["size_bucket"],
                    "base_input_id": record["input_id"],
                    "probe_input_id": probe_input_id(record["input_id"], mode=mode, seed=mode_seed),
                    "probe_mode": mode,
                    "probe_seed": mode_seed,
                    "source_num_frames": source_k,
                    "num_frames": len(perm),
                    "frame_permutation": list(perm),
                    "permuted_clip_frame_indices": [ordered[i]["clip_frame_index"] for i in perm],
                    "permuted_frame_images": [ordered[i]["image"] for i in perm],
                }
            )
        plans_by_mode[mode] = entries

    payload: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "modes": mode_list,
        "probe_seed": effective_shuffle_seed,
        "sampling_policy": batch_policy,
        "source_num_frames": batch_policy["target_frame_count"] if batch_policy else None,
        "candidate_count": len(prepared),
        "source_count": len({p["sample"]["source_id"] for p in prepared}),
        "band_counts": band_counts,
        "plans": plans_by_mode,
    }
    if effective_subset_id is not None:
        payload["eval_subset_id"] = effective_subset_id
    return payload


# --------------------------------------------------------------------------------------
# Subcommand 2: run (read-only L3 perturbation + inference)
# --------------------------------------------------------------------------------------
def run_probe_inference(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    backend: InferenceBackend,
    mode: str,
    run_id: str,
    prompt_id: str,
    prompt_text: str,
    model_id: str,
    frames_dir: Path,
    probe_seed: int | None = None,
    timeout_seconds: float = 600.0,
    decode_config: dict[str, Any] | None = None,
    output_path: Path | None = None,
    meta_output_path: Path | None = None,
    verify_record_lineage: bool = True,
    exclusions: DevExclusions | None = None,
    enforce_exclusions: bool = True,
    eval_subset_id: str | None = None,
    sealed_guard: SealedTestGuard | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one temporal-perturbation probe batch via ``FakeBackend`` or ``HttpBackend``."""
    require_text({"run_id": run_id}, "run_id", "temporal_probe run")
    require_text({"prompt_id": prompt_id}, "prompt_id", "temporal_probe run")
    require_text({"model_id": model_id}, "model_id", "temporal_probe run")
    if mode not in PERTURBATION_MODES:
        raise InputError(f"unsupported probe mode {mode!r}; expected one of {PERTURBATION_MODES}")
    effective_seed = resolve_probe_seed(mode, probe_seed)
    if getattr(backend, "no_image", False):
        raise InputError("temporal_probe requires a vision-enabled backend (no_image=False)")
    if backend.backend_name == "fake" and model_id.strip() != "fake":
        raise InputError("fake backend only accepts --model-id fake")
    if backend.backend_name != "fake" and model_id.strip() == "fake":
        raise InputError(f"{backend.backend_name} backend refuses --model-id fake")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise InputError(f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}")
    _validate_decode_config(decode_config)

    prepared, _samples, batch_policy, effective_subset_id = _prepare_validated_records(
        records,
        manifest,
        frames_dir=Path(frames_dir),
        verify_record_lineage=verify_record_lineage,
        exclusions=exclusions,
        enforce_exclusions=enforce_exclusions,
        eval_subset_id=eval_subset_id,
        sealed_guard=sealed_guard,
    )

    source_k = batch_policy["target_frame_count"] if batch_policy else None
    effective_num_frames = (
        1 if mode == "single_mid" else source_k
    )
    predictions: list[dict[str, Any]] = []
    request_metas: list[dict[str, Any]] = []
    raw_decode = dict(decode_config or {})

    def _effective_decode_config(backend_id: Any) -> dict[str, Any]:
        backend_decode = (
            backend_id.get("decode_config")
            if isinstance(backend_id, dict) and isinstance(backend_id.get("decode_config"), dict)
            else {}
        )
        merged: dict[str, Any] = {
            key: raw_decode[key] if raw_decode.get(key) is not None else backend_decode.get(key)
            for key in ("temperature", "max_tokens", "top_p", "seed")
        }
        for key, value in raw_decode.items():
            if key not in merged:
                merged[key] = value
        return merged

    is_fake_backend = isinstance(backend, FakeBackend)
    if not is_fake_backend:
        try:
            from .backends.http_backend import HttpBackend as _HttpBackend
        except ImportError:
            _HttpBackend = None  # type: ignore[assignment]
        if _HttpBackend is None or not isinstance(backend, _HttpBackend):
            raise InputError(
                f"temporal_probe run only supports FakeBackend or HttpBackend, got {type(backend).__name__!r}"
            )
        extra_body = getattr(backend, "extra_body", None)
        if extra_body:
            raise InputError(
                "temporal_probe run refuses non-empty HttpBackend extra_body "
                "(e.g. mm_processor_kwargs or decoding overrides); configure max_pixels and decoding "
                "parameters directly on the backend so recorded metadata matches transmitted payloads"
            )

    raw_backend_id_init = backend.run_identity()
    if not isinstance(raw_backend_id_init, dict):
        raise InputError("backend.run_identity() must return a JSON object")
    snapshot_backend_identity = dict(raw_backend_id_init)
    backend_max_pixels: int | None = None
    backend_max_pixels_scope: str | None = None
    if is_fake_backend:
        backend_max_pixels = None
        backend_max_pixels_scope = FAKE_MAX_PIXELS_SCOPE
    else:
        if "max_pixels" in snapshot_backend_identity:
            raw_mp = snapshot_backend_identity["max_pixels"]
            if raw_mp is not None and (isinstance(raw_mp, bool) or not isinstance(raw_mp, int) or raw_mp <= 0):
                raise InputError(f"backend max_pixels must be a positive integer or None, got {raw_mp!r}")
            backend_max_pixels = raw_mp
        declared_scope = snapshot_backend_identity.get("max_pixels_scope")
        if isinstance(declared_scope, str) and declared_scope.strip():
            backend_max_pixels_scope = declared_scope.strip()
        elif snapshot_backend_identity.get("backend") == "http":
            backend_max_pixels_scope = (
                HTTP_MAX_PIXELS_SCOPE if backend_max_pixels is not None else UNVERIFIED_HTTP_MAX_PIXELS_SCOPE
            )
    if "max_pixels_scope" not in snapshot_backend_identity and backend_max_pixels_scope is not None:
        snapshot_backend_identity["max_pixels_scope"] = backend_max_pixels_scope
    effective_decode_config = _normalize_decode_config(
        _effective_decode_config(snapshot_backend_identity), label="temporal_probe run"
    )

    def _build_meta(run_status: str) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "schema": PROBE_SCHEMA,
            "run_id": run_id,
            "model_id": model_id,
            "prompt_id": prompt_id,
            "run_status": run_status,
            "probe_mode": mode,
            "probe_seed": effective_seed,
            "source_num_frames": source_k,
            "num_frames": effective_num_frames,
            "decode_config": dict(effective_decode_config),
            "sampling_policy": batch_policy,
            "backend_identity": dict(snapshot_backend_identity),
            "total_requests": len(predictions),
            "status_counts": {
                status: sum(1 for row in predictions if row["status"] == status)
                for status in ("success", "request_failed", "timeout")
            },
            "requests": request_metas,
        }
        if effective_subset_id is not None:
            meta["eval_subset_id"] = effective_subset_id
        return meta

    def _serialize_meta(payload: dict[str, Any]) -> str:
        return (
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
            .encode("utf-8", errors="replace")
            .decode("utf-8")
            + "\n"
        )

    _serialize_meta(_build_meta("running"))

    out_target = Path(output_path) if output_path is not None else None
    meta_target = Path(meta_output_path) if meta_output_path is not None else None

    def _checkpoint_meta(run_status: str) -> dict[str, Any]:
        payload = _build_meta(run_status)
        if meta_target is not None:
            serialized = _serialize_meta(payload)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{meta_target.name}.",
                suffix=".tmp",
                dir=str(meta_target.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_stream:
                    tmp_stream.write(serialized)
                    tmp_stream.flush()
                    os.fsync(tmp_stream.fileno())
                os.replace(tmp_path, meta_target)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        return payload

    stream = None
    created_output = False
    created_meta = False
    try:
        if out_target is not None:
            stream = out_target.open("x", encoding="utf-8")
            created_output = True
        if meta_target is not None:
            with meta_target.open("x", encoding="utf-8") as init_meta:
                created_meta = True
                init_meta.write("{}\n")
                init_meta.flush()
        run_meta = _checkpoint_meta("running")
    except Exception:
        if stream is not None:
            stream.close()
        if created_output and out_target is not None:
            out_target.unlink(missing_ok=True)
        if created_meta and meta_target is not None:
            meta_target.unlink(missing_ok=True)
        raise

    completed = False
    try:
        for item in prepared:
            cid = item["candidate_id"]
            record = item["record"]
            item_k = item["source_num_frames"]
            # Re-read and digest-verify each clip's PNGs right before inference (read-only, avoids OOM).
            ordered, frame_paths, frame_pts, frame_bytes = _resolve_record_frames(
                record, Path(frames_dir), item_k
            )
            perm = compute_permutation(item_k, mode, seed=effective_seed, salt=cid)
            permuted_paths = tuple(frame_paths[i] for i in perm)
            permuted_pts = tuple(frame_pts[i] for i in perm) if len(frame_pts) == len(frame_paths) else ()
            permuted_bytes = tuple(frame_bytes[i] for i in perm)

            req = InferenceRequest(
                candidate_id=cid,
                record=record,
                frame_paths=permuted_paths,
                frame_pts_seconds=permuted_pts,
                prompt_text=prompt_text,
                timeout_seconds=timeout_seconds,
                decode_config=dict(raw_decode),
                frame_bytes=permuted_bytes,
                no_image=False,
            )
            result = normalize_result(backend.infer_one(req))
            tagged_input_id = probe_input_id(record["input_id"], mode=mode, seed=effective_seed)
            row: dict[str, Any] = {
                "candidate_id": cid,
                "clip_sha256": record["clip_sha256"],
                "run_id": run_id,
                "model_id": model_id,
                "prompt_id": prompt_id,
                "input_id": tagged_input_id,
                "request_id": f"{run_id}/{cid}",
                "raw_output": result.raw_output,
                "status": result.status,
                "input_review_id": None,
                "probe_mode": mode,
                "probe_seed": effective_seed,
                "num_frames": len(perm),
                "max_pixels": backend_max_pixels,
                "max_pixels_scope": backend_max_pixels_scope,
                "decode_config": dict(effective_decode_config),
            }
            if effective_subset_id is not None:
                row["eval_subset_id"] = effective_subset_id
            if stream is not None:
                stream.write(_dumps_jsonl_line(row) + "\n")
                stream.flush()
            predictions.append(row)

            req_meta: dict[str, Any] = {
                "candidate_id": cid,
                "request_id": row["request_id"],
                "input_id": tagged_input_id,
                "base_input_id": record["input_id"],
                "probe_mode": mode,
                "probe_seed": effective_seed,
                "source_num_frames": item_k,
                "num_frames": len(perm),
                "frame_permutation": list(perm),
                "permuted_clip_frame_indices": [ordered[i]["clip_frame_index"] for i in perm],
                "permuted_frame_images": [ordered[i]["image"] for i in perm],
                "size_bucket": item["size_bucket"],
                "status": result.status,
                "latency_seconds": result.latency_seconds,
                "error_detail": result.error_detail,
                "reasoning_content": result.reasoning_content,
                "extra_meta": result.extra_meta,
            }
            request_metas.append(req_meta)
            run_meta = _checkpoint_meta("running")

        completed = True
        run_meta = _checkpoint_meta("completed")
    finally:
        if not completed:
            try:
                _checkpoint_meta("interrupted")
            except OSError:
                pass
        if stream is not None:
            stream.close()

    return predictions, run_meta


# --------------------------------------------------------------------------------------
# Subcommand 3: compare (strict per-band diagnostic & Markdown/JSON reporting)
# --------------------------------------------------------------------------------------
def _cell_token(cell: dict[str, Any]) -> str:
    if cell.get("status") == "valid" and isinstance(cell.get("value"), str):
        return cell["value"]
    return f"<{cell.get('status', 'unknown')}>"


def _band_ratio(metric: dict[str, Any], *, ratio_reportable: bool) -> dict[str, Any]:
    """Return a ratio dict, suppressing numeric ``value`` to ``None`` when ``ratio_reportable`` is False."""
    if ratio_reportable:
        return dict(metric)
    return {
        "numerator": metric["numerator"],
        "denominator": metric["denominator"],
        "value": None,
        "reason": metric["reason"] if metric.get("reason") is not None else LOW_SOURCE_SUPPRESSION_REASON,
    }


def _make_band_ratio(numerator: int, denominator: int, *, ratio_reportable: bool) -> dict[str, Any]:
    return _band_ratio(ratio(numerator, denominator), ratio_reportable=ratio_reportable)


def _delta_or_none(
    perturbed_val: float | None,
    original_val: float | None,
    *,
    ratio_reportable: bool = True,
) -> float | None:
    if not ratio_reportable or perturbed_val is None or original_val is None:
        return None
    return perturbed_val - original_val


def _validate_max_pixels_value(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InputError(f"{label} max_pixels must be a positive integer or null, got {value!r}")
    return value


def _validate_max_pixels_scope(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} max_pixels_scope must be a nonempty string or null, got {value!r}")
    return value.strip()


def _resolve_run_max_pixels(
    summary: dict[str, Any],
    pred_mp_info: tuple[bool, int | None, bool, str | None],
    run_meta: dict[str, Any] | None,
    *,
    label: str,
) -> tuple[int | None, str]:
    """Bind optional sidecar run metadata to ``summary`` and verify effective ``(max_pixels, max_pixels_scope)``.

    Fail-closed per ``docs/eval/eval-subset.md`` §4:
    - Only verified ``FakeBackend`` runs (``backend == "fake"`` and ``model_id == "fake"``) are exempt
      from requiring a positive integer ``max_pixels``.
    - All non-fake runs (including HTTP and Transformers) require BOTH a positive integer ``max_pixels``
      AND a verified, non-unverified ``max_pixels_scope``. HTTP runs with ``max_pixels: null`` omit
      ``mm_processor_kwargs`` and rely on unverified server defaults, so they are refused.
    """
    pred_mp_known, pred_mp_val, pred_scope_known, pred_scope_val = pred_mp_info
    meta_mp_known = False
    meta_mp_val: int | None = None
    meta_scope_known = False
    meta_scope_val: str | None = None
    meta_backend: str | None = None

    if run_meta is not None:
        if not isinstance(run_meta, dict):
            raise InputError(f"{label} metadata must be a JSON object")
        backend_id = run_meta.get("backend_identity")
        if run_meta.get("no_image") is True or (
            isinstance(backend_id, dict) and backend_id.get("no_image") is True
        ):
            raise InputError(f"{label} metadata indicates Run B (no_image=True); refused by temporal_probe compare")
        meta_status = run_meta.get("run_status")
        if meta_status is not None and meta_status != "completed":
            raise InputError(
                f"{label} metadata has run_status={meta_status!r}; only 'completed' runs may be compared"
            )
        if summary["run_id"] is not None:
            meta_run_id = run_meta.get("run_id")
            if not isinstance(meta_run_id, str) or not meta_run_id.strip():
                raise InputError(f"{label} metadata missing valid run_id")
            if meta_run_id != summary["run_id"]:
                raise InputError(
                    f"{label} metadata run_id {meta_run_id!r} != scored result run_id {summary['run_id']!r}"
                )
        if (
            summary["model_id"] is not None
            and run_meta.get("model_id") is not None
            and run_meta["model_id"] != summary["model_id"]
        ):
            raise InputError(
                f"{label} metadata model_id {run_meta['model_id']!r} != scored result model_id {summary['model_id']!r}"
            )
        if (
            summary["prompt_id"] is not None
            and run_meta.get("prompt_id") is not None
            and run_meta["prompt_id"] != summary["prompt_id"]
        ):
            raise InputError(
                f"{label} metadata prompt_id {run_meta['prompt_id']!r} != scored result prompt_id {summary['prompt_id']!r}"
            )
        if (
            run_meta.get("probe_mode") is not None
            and summary["probe_mode"] is not None
            and run_meta["probe_mode"] != summary["probe_mode"]
        ):
            raise InputError(
                f"{label} metadata probe_mode {run_meta['probe_mode']!r} != scored result probe_mode {summary['probe_mode']!r}"
            )
        if (
            "probe_seed" in run_meta
            and summary["probe_mode"] == "shuffle"
            and run_meta["probe_seed"] != summary["probe_seed"]
        ):
            raise InputError(
                f"{label} metadata probe_seed {run_meta['probe_seed']!r} != scored result probe_seed {summary['probe_seed']!r}"
            )

        if isinstance(backend_id, dict):
            raw_backend = backend_id.get("backend")
            if isinstance(raw_backend, str) and raw_backend.strip():
                meta_backend = raw_backend.strip()
            if "max_pixels" in backend_id:
                meta_mp_val = _validate_max_pixels_value(backend_id["max_pixels"], f"{label} metadata backend_identity")
                meta_mp_known = True
            elif meta_backend == "fake":
                meta_mp_val = None
                meta_mp_known = True
            if "max_pixels_scope" in backend_id:
                meta_scope_val = _validate_max_pixels_scope(
                    backend_id["max_pixels_scope"], f"{label} metadata backend_identity"
                )
                meta_scope_known = meta_scope_val is not None
        if not meta_mp_known and "max_pixels" in run_meta:
            meta_mp_val = _validate_max_pixels_value(run_meta["max_pixels"], f"{label} metadata")
            meta_mp_known = True
        if not meta_scope_known and "max_pixels_scope" in run_meta:
            meta_scope_val = _validate_max_pixels_scope(run_meta["max_pixels_scope"], f"{label} metadata")
            meta_scope_known = meta_scope_val is not None
        if not meta_scope_known and meta_backend == "fake":
            meta_scope_val = FAKE_MAX_PIXELS_SCOPE
            meta_scope_known = True

    if pred_mp_known and meta_mp_known and pred_mp_val != meta_mp_val:
        raise InputError(
            f"{label}: prediction max_pixels {pred_mp_val!r} disagrees with run metadata max_pixels {meta_mp_val!r}"
        )
    if pred_scope_known and meta_scope_known and pred_scope_val != meta_scope_val:
        raise InputError(
            f"{label}: prediction max_pixels_scope {pred_scope_val!r} disagrees with run metadata "
            f"max_pixels_scope {meta_scope_val!r}"
        )

    eff_mp_known = meta_mp_known or pred_mp_known
    eff_mp_val = meta_mp_val if meta_mp_known else pred_mp_val
    eff_scope_known = meta_scope_known or pred_scope_known
    eff_scope_val = meta_scope_val if meta_scope_known else pred_scope_val

    if not eff_scope_known or eff_scope_val is None:
        raise InputError(
            f"cannot verify {label} effective max_pixels_scope per docs/eval/eval-subset.md §4 "
            f"(max_pixels={eff_mp_val!r}); sidecars without explicit max_pixels_scope cannot attest "
            "that mm_processor_kwargs was not overridden — generate runs via temporal_probe run --max-pixels ... "
            "or supply metadata carrying explicit max_pixels and max_pixels_scope"
        )
    if eff_scope_val in UNVERIFIED_MAX_PIXELS_SCOPES:
        raise InputError(
            f"{label} effective max_pixels is unverified (max_pixels={eff_mp_val!r}, "
            f"max_pixels_scope={eff_scope_val!r}); pass an explicit --max-pixels limit on HTTP runs "
            "per docs/eval/eval-subset.md §4"
        )
    if eff_scope_val == FAKE_MAX_PIXELS_SCOPE:
        if summary["model_id"] != "fake" or (run_meta is not None and meta_backend != "fake") or eff_mp_val is not None:
            raise InputError(
                f"{label} claims fake_backend max_pixels exemption, but model_id={summary['model_id']!r}, "
                f"backend={meta_backend!r}, max_pixels={eff_mp_val!r}"
            )
        return None, FAKE_MAX_PIXELS_SCOPE

    if not eff_mp_known or eff_mp_val is None:
        raise InputError(
            f"{label} effective max_pixels is null/unknown (max_pixels_scope={eff_scope_val!r}); "
            "non-fake runs require an explicit positive integer max_pixels per docs/eval/eval-subset.md §4"
        )
    return eff_mp_val, eff_scope_val


def _resolve_run_decode_config(
    pred_decode_val: dict[str, Any] | None,
    run_meta: dict[str, Any] | None,
    *,
    is_fake_run: bool,
    label: str,
) -> dict[str, Any] | None:
    """Extract, normalize, and verify effective ``decode_config`` from sidecar metadata and/or predictions."""
    meta_decode: dict[str, Any] | None = None
    if isinstance(run_meta, dict):
        raw_top = run_meta.get("decode_config")
        backend_id = run_meta.get("backend_identity")
        raw_backend_decode = backend_id.get("decode_config") if isinstance(backend_id, dict) else None
        if raw_top is not None:
            meta_decode = _normalize_decode_config(raw_top, label=f"{label} metadata")
        elif raw_backend_decode is not None:
            meta_decode = _normalize_decode_config(raw_backend_decode, label=f"{label} metadata backend_identity")

    if pred_decode_val is not None and meta_decode is not None and pred_decode_val != meta_decode:
        raise InputError(
            f"{label}: prediction decode_config {pred_decode_val!r} disagrees with run metadata "
            f"decode_config {meta_decode!r}"
        )

    effective_decode = meta_decode if meta_decode is not None else pred_decode_val
    if is_fake_run:
        return effective_decode
    if effective_decode is None:
        raise InputError(
            f"cannot verify {label} effective decode_config; supply sidecar run metadata "
            "(--baseline-meta / --perturbed-meta) or predictions carrying decode_config"
        )
    if effective_decode.get("temperature") is None or effective_decode.get("max_tokens") is None:
        raise InputError(
            f"{label} decode_config must explicitly specify temperature and max_tokens, got {effective_decode!r}"
        )
    return effective_decode


def _discover_sidecar_meta_path(input_path: Path, *, is_results: bool) -> Path | None:
    candidates = (
        [
            Path(f"{input_path}.meta.json"),
            input_path.parent / "predictions.jsonl.meta.json",
            input_path.parent / "run_meta.json",
        ]
        if is_results
        else [Path(f"{input_path}.meta.json")]
    )
    found = [p for p in candidates if p.is_file()]
    if len(found) > 1:
        raise InputError(
            f"multiple sidecar metadata files found next to {input_path}: {[str(p) for p in found]}; "
            "pass explicit --baseline-meta / --perturbed-meta"
        )
    return found[0] if found else None


def _extract_run_summary(
    scored_result: dict[str, Any], *, explicit_mode: str | None = None
) -> tuple[
    dict[str, Any],
    dict[str, str | None],
    tuple[bool, int | None, bool, str | None],
    dict[str, Any] | None,
]:
    if scored_result.get("no_image") is True:
        raise InputError("temporal_probe compare refuses Run B (no_image=True) text-only results")
    rows = scored_result.get("samples")
    if not isinstance(rows, list) or not rows:
        raise InputError("scored results.json must contain a nonempty samples list")
    run_ids: set[str] = set()
    model_ids: set[str] = set()
    prompt_ids: set[str] = set()
    modes: set[str] = set()
    seeds: set[int | None] = set()
    num_frames_seen: set[int] = set()
    input_prefixes: set[str] = set()
    base_input_ids: dict[str, str | None] = {}
    pred_max_pixels_seen: set[int | None] = set()
    pred_has_max_pixels = False
    pred_missing_max_pixels = False
    pred_scopes_seen: set[str | None] = set()
    pred_has_scope = False
    pred_missing_scope = False
    pred_decode_seen: dict[str, dict[str, Any]] = {}
    pred_has_decode = False
    pred_missing_decode = False
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("sample"), dict):
            raise InputError(f"scored results sample[{idx}] must be an object containing sample metadata")
        cid = row["sample"].get("candidate_id")
        if not isinstance(cid, str) or not cid.strip():
            raise InputError(f"scored results sample[{idx}] missing valid candidate_id")
        if cid in base_input_ids:
            raise InputError(f"duplicate candidate_id in scored results: {cid}")
        pred = row.get("prediction")
        if pred is None:
            if row.get("prediction_status") != "unprocessed":
                raise InputError(
                    f"scored results sample {cid!r} has prediction_status={row.get('prediction_status')!r} "
                    "but missing prediction object"
                )
            base_input_ids[cid] = None
            continue
        if not isinstance(pred, dict):
            raise InputError(f"scored results sample {cid!r} prediction must be an object or null")
        pred_cid = pred.get("candidate_id")
        if pred_cid is not None and pred_cid != cid:
            raise InputError(f"scored results sample {cid!r} prediction candidate_id mismatch: {pred_cid!r}")
        raw_input_id = pred.get("input_id")
        if pred.get("no_image") is True or (isinstance(raw_input_id, str) and raw_input_id.startswith("no_image:")):
            raise InputError(
                f"temporal_probe compare refuses Run B text-only predictions (no_image): "
                f"candidate_id={pred.get('candidate_id')!r}, input_id={raw_input_id!r}"
            )
        if not isinstance(raw_input_id, str) or not raw_input_id.strip():
            raise InputError(f"prediction missing valid input_id for candidate_id={cid!r}")
        for key, bucket in (("run_id", run_ids), ("model_id", model_ids), ("prompt_id", prompt_ids)):
            val = pred.get(key)
            if isinstance(val, str) and val.strip():
                bucket.add(val)
        if "max_pixels" in pred:
            pred_max_pixels_seen.add(_validate_max_pixels_value(pred["max_pixels"], f"prediction {cid}"))
            pred_has_max_pixels = True
        else:
            pred_missing_max_pixels = True
        if "max_pixels_scope" in pred:
            pred_scopes_seen.add(_validate_max_pixels_scope(pred["max_pixels_scope"], f"prediction {cid}"))
            pred_has_scope = True
        else:
            pred_missing_scope = True
        if "decode_config" in pred and pred["decode_config"] is not None:
            norm_decode = _normalize_decode_config(pred["decode_config"], label=f"prediction {cid}")
            decode_key = json.dumps(norm_decode, sort_keys=True, ensure_ascii=False, allow_nan=False)
            pred_decode_seen[decode_key] = norm_decode
            pred_has_decode = True
        else:
            pred_missing_decode = True
        parsed = parse_probe_input_id(raw_input_id)
        row_mode = pred.get("probe_mode")
        row_seed = pred.get("probe_seed")
        if parsed is not None:
            p_mode, p_seed, base_id = parsed
            base_input_ids[cid] = base_id
            input_prefixes.add("temporal_probe")
            if row_mode is not None and row_mode != p_mode:
                raise InputError(f"prediction probe_mode {row_mode!r} != input_id mode {p_mode!r}")
            if "probe_seed" in pred and row_seed != p_seed:
                raise InputError(f"prediction probe_seed {row_seed!r} != input_id seed {p_seed!r}")
            modes.add(p_mode)
            seeds.add(p_seed)
        elif row_mode is not None:
            if row_mode not in PERTURBATION_MODES:
                raise InputError(f"unsupported prediction probe_mode {row_mode!r}")
            base_input_ids[cid] = raw_input_id
            modes.add(row_mode)
            seeds.add(row_seed)
            input_prefixes.add("unprefixed")
        else:
            base_input_ids[cid] = raw_input_id
            input_prefixes.add("unprefixed")
        nf = pred.get("num_frames")
        if isinstance(nf, int) and not isinstance(nf, bool):
            num_frames_seen.add(nf)

    if len(run_ids) > 1 or len(model_ids) > 1 or len(prompt_ids) > 1:
        raise InputError(
            f"scored result mixes multiple runs/models/prompts: "
            f"run_ids={sorted(run_ids)}, model_ids={sorted(model_ids)}, prompt_ids={sorted(prompt_ids)}"
        )
    if len(modes) > 1:
        raise InputError(f"scored result mixes multiple probe_mode values: {sorted(modes)}")
    if len(seeds) > 1:
        raise InputError(f"scored result mixes multiple probe_seed values: {sorted(seeds, key=str)}")
    if len(pred_max_pixels_seen) > 1:
        raise InputError(
            f"scored result mixes multiple max_pixels values: {sorted(pred_max_pixels_seen, key=str)}"
        )
    if pred_has_max_pixels and pred_missing_max_pixels:
        raise InputError("scored result mixes predictions with and without max_pixels metadata")
    if len(pred_scopes_seen) > 1:
        raise InputError(
            f"scored result mixes multiple max_pixels_scope values: {sorted(pred_scopes_seen, key=str)}"
        )
    if pred_has_scope and pred_missing_scope:
        raise InputError("scored result mixes predictions with and without max_pixels_scope metadata")
    if len(pred_decode_seen) > 1:
        raise InputError(f"scored result mixes multiple decode_config values: {list(pred_decode_seen.values())}")
    if pred_has_decode and pred_missing_decode:
        raise InputError("scored result mixes predictions with and without decode_config metadata")

    detected_mode = next(iter(modes)) if modes else None
    detected_seed = next(iter(seeds)) if seeds else None
    if explicit_mode is not None:
        if explicit_mode not in PERTURBATION_MODES:
            raise InputError(f"unsupported explicit probe mode {explicit_mode!r}")
        if detected_mode is not None and detected_mode != explicit_mode:
            raise InputError(
                f"explicit probe mode {explicit_mode!r} contradicts predictions probe_mode {detected_mode!r}"
            )
        effective_mode = explicit_mode
    else:
        effective_mode = detected_mode

    summary = {
        "run_id": next(iter(run_ids)) if run_ids else None,
        "model_id": next(iter(model_ids)) if model_ids else None,
        "prompt_id": next(iter(prompt_ids)) if prompt_ids else None,
        "probe_mode": effective_mode,
        "probe_seed": detected_seed,
        "num_frames": next(iter(num_frames_seen)) if len(num_frames_seen) == 1 else None,
        "input_id_style": "temporal_probe" if "temporal_probe" in input_prefixes else "official_or_unprefixed",
    }
    pred_scope_val = next(iter(pred_scopes_seen)) if pred_has_scope else None
    pred_mp_info = (
        pred_has_max_pixels,
        next(iter(pred_max_pixels_seen)) if pred_has_max_pixels else None,
        pred_has_scope and pred_scope_val is not None,
        pred_scope_val,
    )
    pred_decode_val = next(iter(pred_decode_seen.values())) if pred_has_decode else None
    return summary, base_input_ids, pred_mp_info, pred_decode_val


def _index_compare_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rec_by_cid: dict[str, dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, dict) or not isinstance(rec.get("candidate_id"), str) or not rec["candidate_id"].strip():
            raise InputError("records entry must be object with valid candidate_id")
        cid = rec["candidate_id"]
        if cid in rec_by_cid:
            raise InputError(f"duplicate candidate_id in records: {cid}")
        rec_by_cid[cid] = rec
    return rec_by_cid


def _resolve_width_bands(
    rows: list[dict[str, Any]],
    *,
    records: list[dict[str, Any]] | None = None,
    width_map: dict[str, tuple[int | None, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve authoritative width band for every sample; fail closed on missing or conflicting info."""
    rec_by_cid = _index_compare_records(records) if records is not None else {}

    resolved: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample = row["sample"]
        cid = sample["candidate_id"]
        width_candidates: list[int] = []
        bucket_candidates: list[str] = []

        if cid in rec_by_cid:
            rec = rec_by_cid[cid]
            if rec.get("clip_sha256") != sample.get("clip_sha256"):
                raise InputError(
                    f"{cid}: records clip_sha256 {rec.get('clip_sha256')!r} != scored sample {sample.get('clip_sha256')!r}"
                )
            rec_w, rec_b = _record_width_and_bucket(rec)
            width_candidates.append(rec_w)
            bucket_candidates.append(rec_b)

        if width_map is not None and cid in width_map:
            wm_w, wm_b = width_map[cid]
            if wm_w is not None:
                if isinstance(wm_w, bool) or not isinstance(wm_w, int) or wm_w <= 0:
                    raise InputError(f"{cid}: width_map width must be positive int, got {wm_w!r}")
                width_candidates.append(wm_w)
                bucket_candidates.append(size_bucket(wm_w))
            if wm_b not in WIDTH_BANDS:
                raise InputError(f"{cid}: invalid width_map size_bucket {wm_b!r}")
            bucket_candidates.append(wm_b)

        sample_w = sample.get("width")
        if sample_w is not None:
            if isinstance(sample_w, bool) or not isinstance(sample_w, int) or sample_w <= 0:
                raise InputError(f"{cid}: sample width must be positive int, got {sample_w!r}")
            width_candidates.append(sample_w)
            bucket_candidates.append(size_bucket(sample_w))

        sample_b = sample.get("size_bucket")
        if sample_b is not None:
            if sample_b not in WIDTH_BANDS:
                raise InputError(f"{cid}: invalid sample size_bucket {sample_b!r}")
            bucket_candidates.append(sample_b)

        if not bucket_candidates:
            raise InputError(
                f"{cid}: cannot resolve width band (w_le_200 / w_200_400 / w_gt_400); "
                "pass --records pointing to records.jsonl"
            )
        if len(set(bucket_candidates)) > 1:
            raise InputError(f"{cid}: conflicting width bands across sources: {sorted(set(bucket_candidates))}")
        if len(set(width_candidates)) > 1:
            raise InputError(f"{cid}: conflicting widths across sources: {sorted(set(width_candidates))}")

        resolved[cid] = {
            "width": width_candidates[0] if width_candidates else None,
            "size_bucket": bucket_candidates[0],
        }
    return resolved


def _compare_band_rows(
    base_rows: list[dict[str, Any]],
    pert_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute all temporal sensitivity diagnostics strictly inside one (source_type, width_band)."""
    assert len(base_rows) == len(pert_rows)
    base_by_cid = {r["sample"]["candidate_id"]: r for r in base_rows}
    pert_by_cid = {r["sample"]["candidate_id"]: r for r in pert_rows}
    ordered_cids = [r["sample"]["candidate_id"] for r in base_rows]

    sources = sorted({r["sample"]["source_id"] for r in base_rows})
    clips_count = len(base_rows)
    sources_count = len(sources)
    low_source_warning = sources_count < MIN_SOURCES_FOR_RATIO
    ratio_reportable = sources_count >= MIN_SOURCES_FOR_RATIO and clips_count > 0

    base_agg = aggregate(base_rows, "truth")
    pert_agg = aggregate(pert_rows, "truth")

    fields_report: dict[str, Any] = {}
    for field in FIELDS:
        base_fm = base_agg["fields"][field]
        pert_fm = pert_agg["fields"][field]

        valid_both = 0
        valid_both_flips = 0
        attempted_both = 0
        attempted_both_flips = 0
        transitions: Counter[str] = Counter()

        base_all_attempted = 0
        base_all_uncertain = 0
        pert_all_attempted = 0
        pert_all_uncertain = 0

        for cid in ordered_cids:
            br = base_by_cid[cid]
            pr = pert_by_cid[cid]
            bc = br["extraction"]["fields"][field]
            pc = pr["extraction"]["fields"][field]
            b_att = br["prediction_status"] != "unprocessed"
            p_att = pr["prediction_status"] != "unprocessed"

            if b_att:
                base_all_attempted += 1
                if bc["status"] == "valid" and bc["value"] == "无法判断":
                    base_all_uncertain += 1
            if p_att:
                pert_all_attempted += 1
                if pc["status"] == "valid" and pc["value"] == "无法判断":
                    pert_all_uncertain += 1

            if b_att and p_att:
                attempted_both += 1
                b_tok = _cell_token(bc)
                p_tok = _cell_token(pc)
                transitions[f"{b_tok} -> {p_tok}"] += 1
                if b_tok != p_tok:
                    attempted_both_flips += 1
                if bc["status"] == "valid" and pc["status"] == "valid":
                    valid_both += 1
                    if bc["value"] != pc["value"]:
                        valid_both_flips += 1

        base_all_unc_ratio = _make_band_ratio(
            base_all_uncertain, base_all_attempted, ratio_reportable=ratio_reportable
        )
        pert_all_unc_ratio = _make_band_ratio(
            pert_all_uncertain, pert_all_attempted, ratio_reportable=ratio_reportable
        )

        orig_acc = _band_ratio(base_fm["accuracy"], ratio_reportable=ratio_reportable)
        pert_acc = _band_ratio(pert_fm["accuracy"], ratio_reportable=ratio_reportable)
        orig_unc = _band_ratio(base_fm["uncertain_rate"]["model"], ratio_reportable=ratio_reportable)
        pert_unc = _band_ratio(pert_fm["uncertain_rate"]["model"], ratio_reportable=ratio_reportable)

        fields_report[field] = {
            "accuracy": {
                "original": orig_acc,
                "perturbed": pert_acc,
                "delta": _delta_or_none(
                    pert_acc["value"], orig_acc["value"], ratio_reportable=ratio_reportable
                ),
            },
            "uncertain_rate": {
                "original": orig_unc,
                "perturbed": pert_unc,
                "delta": _delta_or_none(
                    pert_unc["value"], orig_unc["value"], ratio_reportable=ratio_reportable
                ),
            },
            "all_attempted_uncertain_rate": {
                "original": base_all_unc_ratio,
                "perturbed": pert_all_unc_ratio,
                "delta": _delta_or_none(
                    pert_all_unc_ratio["value"],
                    base_all_unc_ratio["value"],
                    ratio_reportable=ratio_reportable,
                ),
            },
            "flip_rate": _make_band_ratio(
                valid_both_flips, valid_both, ratio_reportable=ratio_reportable
            ),
            "flip_rate_including_non_valid": _make_band_ratio(
                attempted_both_flips, attempted_both, ratio_reportable=ratio_reportable
            ),
            "valid_both_clips": valid_both,
            "attempted_both_clips": attempted_both,
            "non_valid_pair_clips": attempted_both - valid_both,
            "transition_counts": dict(sorted(transitions.items())),
        }

    # --- Temporal Directional Diagnostic on true 发生断裂 clips & band collapse ---
    tf_cids = [
        cid
        for cid in ordered_cids
        if base_by_cid[cid]["truth"]["断裂状态"]["status"] == "valid"
        and base_by_cid[cid]["truth"]["断裂状态"]["value"] == "发生断裂"
    ]
    tf_sources = sorted({base_by_cid[cid]["sample"]["source_id"] for cid in tf_cids})
    tf_base_dist: Counter[str] = Counter()
    tf_pert_dist: Counter[str] = Counter()
    tf_transitions: Counter[str] = Counter()

    from_base_frac_denom = 0
    stayed_frac = 0
    frac_to_unfrac = 0
    frac_to_already_frac = 0
    frac_to_uncertain = 0
    frac_to_non_valid = 0

    tf_pert_attempted = 0
    tf_pert_not_frac = 0
    tf_pert_to_unfrac = 0
    tf_pert_to_already_frac = 0
    tf_pert_to_uncertain = 0
    tf_pert_to_non_valid = 0

    for cid in tf_cids:
        br = base_by_cid[cid]
        pr = pert_by_cid[cid]
        bc = br["extraction"]["fields"]["断裂状态"]
        pc = pr["extraction"]["fields"]["断裂状态"]
        b_tok = _cell_token(bc)
        p_tok = _cell_token(pc)
        tf_base_dist[b_tok] += 1
        tf_pert_dist[p_tok] += 1
        tf_transitions[f"{b_tok} -> {p_tok}"] += 1

        if pr["prediction_status"] != "unprocessed":
            tf_pert_attempted += 1
            if pc["status"] != "valid":
                tf_pert_not_frac += 1
                tf_pert_to_non_valid += 1
            elif pc["value"] != "发生断裂":
                tf_pert_not_frac += 1
                if pc["value"] == "未断裂":
                    tf_pert_to_unfrac += 1
                elif pc["value"] == "已断裂":
                    tf_pert_to_already_frac += 1
                elif pc["value"] == "无法判断":
                    tf_pert_to_uncertain += 1

        if (
            br["prediction_status"] != "unprocessed"
            and pr["prediction_status"] != "unprocessed"
            and bc["status"] == "valid"
            and bc["value"] == "发生断裂"
        ):
            from_base_frac_denom += 1
            if pc["status"] != "valid":
                frac_to_non_valid += 1
            elif pc["value"] == "发生断裂":
                stayed_frac += 1
            elif pc["value"] == "未断裂":
                frac_to_unfrac += 1
            elif pc["value"] == "已断裂":
                frac_to_already_frac += 1
            elif pc["value"] == "无法判断":
                frac_to_uncertain += 1

    # Band-wide fracture-state prediction collapse (all clips in band)
    base_fs_dist: Counter[str] = Counter()
    pert_fs_dist: Counter[str] = Counter()
    base_fs_attempted = 0
    pert_fs_attempted = 0
    for cid in ordered_cids:
        br = base_by_cid[cid]
        pr = pert_by_cid[cid]
        if br["prediction_status"] != "unprocessed":
            base_fs_attempted += 1
            base_fs_dist[_cell_token(br["extraction"]["fields"]["断裂状态"])] += 1
        if pr["prediction_status"] != "unprocessed":
            pert_fs_attempted += 1
            pert_fs_dist[_cell_token(pr["extraction"]["fields"]["断裂状态"])] += 1

    def _majority(dist: Counter[str], denom: int) -> dict[str, Any]:
        if not dist or denom == 0:
            return {"label": None, "share": _make_band_ratio(0, 0, ratio_reportable=ratio_reportable)}
        label, count = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return {"label": label, "share": _make_band_ratio(count, denom, ratio_reportable=ratio_reportable)}

    pred_frac_orig = _make_band_ratio(
        base_fs_dist.get("发生断裂", 0), base_fs_attempted, ratio_reportable=ratio_reportable
    )
    pred_frac_pert = _make_band_ratio(
        pert_fs_dist.get("发生断裂", 0), pert_fs_attempted, ratio_reportable=ratio_reportable
    )

    # Dynamic phenomena collapse (伸长, 颈缩, 开裂)
    dyn_collapse: dict[str, Any] = {}
    for field in DYNAMIC_PHENOMENA_FIELDS:
        base_yes_denom = 0
        s_yes = 0
        y_to_no = 0
        y_to_unc = 0
        y_to_nv = 0
        for cid in ordered_cids:
            br = base_by_cid[cid]
            pr = pert_by_cid[cid]
            bc = br["extraction"]["fields"][field]
            pc = pr["extraction"]["fields"][field]
            if (
                br["prediction_status"] != "unprocessed"
                and pr["prediction_status"] != "unprocessed"
                and bc["status"] == "valid"
                and bc["value"] == "是"
            ):
                base_yes_denom += 1
                if pc["status"] != "valid":
                    y_to_nv += 1
                elif pc["value"] == "是":
                    s_yes += 1
                elif pc["value"] == "否":
                    y_to_no += 1
                elif pc["value"] == "无法判断":
                    y_to_unc += 1
        dyn_collapse[field] = {
            "baseline_yes_clips": base_yes_denom,
            "stayed_yes": _make_band_ratio(s_yes, base_yes_denom, ratio_reportable=ratio_reportable),
            "yes_to_no": _make_band_ratio(y_to_no, base_yes_denom, ratio_reportable=ratio_reportable),
            "yes_to_uncertain": _make_band_ratio(y_to_unc, base_yes_denom, ratio_reportable=ratio_reportable),
            "yes_to_non_valid": _make_band_ratio(y_to_nv, base_yes_denom, ratio_reportable=ratio_reportable),
            "collapsed_away_from_yes": _make_band_ratio(
                base_yes_denom - s_yes, base_yes_denom, ratio_reportable=ratio_reportable
            ),
        }

    # Include per-clip cases when sources < 3 per eval-subset.md §3 ("只报个案与计数、不报比例")
    cases: list[dict[str, Any]] = []
    if low_source_warning:
        for cid in ordered_cids:
            br = base_by_cid[cid]
            pr = pert_by_cid[cid]
            cases.append(
                {
                    "candidate_id": cid,
                    "source_id": br["sample"]["source_id"],
                    "truth_fracture_state": _cell_token(br["truth"]["断裂状态"]),
                    "original_fracture_state": _cell_token(br["extraction"]["fields"]["断裂状态"]),
                    "perturbed_fracture_state": _cell_token(pr["extraction"]["fields"]["断裂状态"]),
                    "flipped_fields": [
                        f
                        for f in FIELDS
                        if _cell_token(br["extraction"]["fields"][f]) != _cell_token(pr["extraction"]["fields"][f])
                    ],
                }
            )

    def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        counts = Counter(r["prediction_status"] for r in rows)
        return {s: counts.get(s, 0) for s in STATUS}

    orig_sfv = _band_ratio(base_agg["strict_format_valid"], ratio_reportable=ratio_reportable)
    pert_sfv = _band_ratio(pert_agg["strict_format_valid"], ratio_reportable=ratio_reportable)
    orig_all_five = _band_ratio(base_agg["all_five_correct_supplement"], ratio_reportable=ratio_reportable)
    pert_all_five = _band_ratio(pert_agg["all_five_correct_supplement"], ratio_reportable=ratio_reportable)

    return {
        "clips": clips_count,
        "sources": sources_count,
        "source_ids": sources,
        "min_sources_threshold": MIN_SOURCES_FOR_RATIO,
        "low_source_count_warning": low_source_warning,
        "ratio_reportable": ratio_reportable,
        "baseline_request_status_counts": _status_counts(base_rows),
        "perturbed_request_status_counts": _status_counts(pert_rows),
        "strict_format_valid": {
            "original": orig_sfv,
            "perturbed": pert_sfv,
            "delta": _delta_or_none(
                pert_sfv["value"],
                orig_sfv["value"],
                ratio_reportable=ratio_reportable,
            ),
        },
        "all_five_correct_supplement": {
            "original": orig_all_five,
            "perturbed": pert_all_five,
            "delta": _delta_or_none(
                pert_all_five["value"],
                orig_all_five["value"],
                ratio_reportable=ratio_reportable,
            ),
        },
        "fields": fields_report,
        "temporal_directional_diagnostic": {
            "true_fracturing": {
                "total_clips": len(tf_cids),
                "sources": len(tf_sources),
                "baseline_predicted_counts": dict(sorted(tf_base_dist.items())),
                "perturbed_predicted_counts": dict(sorted(tf_pert_dist.items())),
                "baseline_correct_fracturing_clips": from_base_frac_denom,
                "from_baseline_fracturing": {
                    "stayed_fracturing": _make_band_ratio(
                        stayed_frac, from_base_frac_denom, ratio_reportable=ratio_reportable
                    ),
                    "to_unfractured": _make_band_ratio(
                        frac_to_unfrac, from_base_frac_denom, ratio_reportable=ratio_reportable
                    ),
                    "to_fractured": _make_band_ratio(
                        frac_to_already_frac, from_base_frac_denom, ratio_reportable=ratio_reportable
                    ),
                    "to_uncertain": _make_band_ratio(
                        frac_to_uncertain, from_base_frac_denom, ratio_reportable=ratio_reportable
                    ),
                    "to_non_valid": _make_band_ratio(
                        frac_to_non_valid, from_base_frac_denom, ratio_reportable=ratio_reportable
                    ),
                    "flipped_away_from_fracturing": _make_band_ratio(
                        from_base_frac_denom - stayed_frac,
                        from_base_frac_denom,
                        ratio_reportable=ratio_reportable,
                    ),
                    "flipped_to_other_valid": _make_band_ratio(
                        frac_to_unfrac + frac_to_already_frac + frac_to_uncertain,
                        from_base_frac_denom,
                        ratio_reportable=ratio_reportable,
                    ),
                },
                "all_true_fracturing_perturbed_collapse": {
                    "not_fracturing": _make_band_ratio(
                        tf_pert_not_frac, tf_pert_attempted, ratio_reportable=ratio_reportable
                    ),
                    "to_unfractured": _make_band_ratio(
                        tf_pert_to_unfrac, tf_pert_attempted, ratio_reportable=ratio_reportable
                    ),
                    "to_fractured": _make_band_ratio(
                        tf_pert_to_already_frac, tf_pert_attempted, ratio_reportable=ratio_reportable
                    ),
                    "to_uncertain": _make_band_ratio(
                        tf_pert_to_uncertain, tf_pert_attempted, ratio_reportable=ratio_reportable
                    ),
                    "to_non_valid": _make_band_ratio(
                        tf_pert_to_non_valid, tf_pert_attempted, ratio_reportable=ratio_reportable
                    ),
                    "to_static_or_uncertain": _make_band_ratio(
                        tf_pert_to_unfrac + tf_pert_to_already_frac + tf_pert_to_uncertain,
                        tf_pert_attempted,
                        ratio_reportable=ratio_reportable,
                    ),
                },
                "transition_counts": dict(sorted(tf_transitions.items())),
            },
            "band_prediction_collapse": {
                "predicted_fracturing_original": pred_frac_orig,
                "predicted_fracturing_perturbed": pred_frac_pert,
                "predicted_fracturing_delta": _delta_or_none(
                    pred_frac_pert["value"],
                    pred_frac_orig["value"],
                    ratio_reportable=ratio_reportable,
                ),
                "original_fracture_state_distribution": dict(sorted(base_fs_dist.items())),
                "perturbed_fracture_state_distribution": dict(sorted(pert_fs_dist.items())),
                "original_majority_class": _majority(base_fs_dist, base_fs_attempted),
                "perturbed_majority_class": _majority(pert_fs_dist, pert_fs_attempted),
                "distinct_predicted_fracture_states_original": len(base_fs_dist),
                "distinct_predicted_fracture_states_perturbed": len(pert_fs_dist),
            },
            "dynamic_phenomena_collapse": dyn_collapse,
        },
        "cases": cases,
    }


def compare_scored_results(
    baseline_result: dict[str, Any],
    perturbed_results: list[tuple[str | None, dict[str, Any]]],
    *,
    records: list[dict[str, Any]] | None = None,
    width_map: dict[str, tuple[int | None, str]] | None = None,
    baseline_meta: dict[str, Any] | None = None,
    perturbed_metas: list[dict[str, Any] | None] | None = None,
    exclusions: DevExclusions | None = None,
    enforce_exclusions: bool = True,
    sealed_guard: SealedTestGuard | None = None,
    allow_cross_model: bool = False,
) -> dict[str, Any]:
    """Compare one baseline (``original``) scored result against one or more perturbed scored results.

    Strictly partitions all metrics by ``(source_type, width_band)`` across
    ``w_le_200``, ``w_200_400``, and ``w_gt_400``; never pools label accuracy or flip rates across bands.
    """
    if not perturbed_results:
        raise InputError("at least one perturbed result is required for compare")
    if perturbed_metas is not None and len(perturbed_metas) != len(perturbed_results):
        raise InputError(
            f"perturbed_metas length ({len(perturbed_metas)}) must match perturbed_results length ({len(perturbed_results)})"
        )

    guard = sealed_guard if sealed_guard is not None else load_sealed_test_guard()
    guard.assert_not_sealed_subset_id(baseline_result.get("eval_subset_id"), context="temporal_probe compare baseline")
    guard.assert_not_sealed_split(baseline_result.get("split"), context="temporal_probe compare baseline")
    base_rows = baseline_result.get("samples")
    if not isinstance(base_rows, list) or not base_rows:
        raise InputError("baseline result must contain a nonempty samples list")

    guard.assert_no_sealed(base_rows, context="temporal_probe compare baseline")
    if enforce_exclusions:
        active_exclusions = exclusions if exclusions is not None else load_dev_exclusions()
        active_exclusions.assert_no_excluded(
            [r["sample"] for r in base_rows if isinstance(r, dict) and isinstance(r.get("sample"), dict)],
            context="temporal_probe compare baseline",
        )
    else:
        active_exclusions = None

    base_summary, base_input_ids, base_mp_info, base_pred_decode = _extract_run_summary(baseline_result)
    if base_summary["probe_mode"] is not None and base_summary["probe_mode"] != "original":
        raise InputError(
            f"baseline result must be 'original' (or official Run A), got probe_mode={base_summary['probe_mode']!r}"
        )
    if base_summary["probe_mode"] is None:
        base_summary["probe_mode"] = "original"

    base_max_pixels, base_max_pixels_scope = _resolve_run_max_pixels(
        base_summary,
        base_mp_info,
        baseline_meta,
        label="baseline",
    )
    base_decode_config = _resolve_run_decode_config(
        base_pred_decode,
        baseline_meta,
        is_fake_run=(base_max_pixels_scope == FAKE_MAX_PIXELS_SCOPE),
        label="baseline",
    )
    base_summary["max_pixels"] = base_max_pixels
    base_summary["max_pixels_scope"] = base_max_pixels_scope
    base_summary["max_pixels_verified"] = True
    base_summary["decode_config"] = base_decode_config
    base_summary["decode_config_verified"] = True

    def _index_scored_rows(
        rows: list[Any], *, label: str
    ) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[Any, ...]], dict[str, tuple[Any, Any, Any]]]:
        row_by_cid: dict[str, dict[str, Any]] = {}
        identity_map: dict[str, tuple[Any, ...]] = {}
        truth_map: dict[str, tuple[Any, Any, Any]] = {}
        for idx, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("sample"), dict):
                raise InputError(f"{label} sample[{idx}] must be an object containing sample metadata")
            sample = row["sample"]
            cid = sample.get("candidate_id")
            if not isinstance(cid, str) or not cid.strip():
                raise InputError(f"{label} sample[{idx}] missing valid candidate_id")
            if cid in row_by_cid:
                raise InputError(f"{label}: duplicate candidate_id in scored results: {cid}")
            row_by_cid[cid] = row
            identity_map[cid] = tuple(sample.get(k) for k in IDENTITY)
            truth_map[cid] = (sample.get("review_id"), row.get("review_status"), row.get("truth"))
        return row_by_cid, identity_map, truth_map

    base_by_cid, base_identity_map, base_truth_map = _index_scored_rows(base_rows, label="baseline result")
    base_attempted_cids = {
        cid for cid, row in base_by_cid.items() if row["prediction_status"] != "unprocessed"
    }
    band_map = _resolve_width_bands(base_rows, records=records, width_map=width_map)

    record_input_ids: dict[str, str] | None = None
    if records is not None:
        rec_by_cid = _index_compare_records(records)
        missing_rec_cids = sorted(cid for cid in base_identity_map if cid not in rec_by_cid)
        if missing_rec_cids:
            raise InputError(
                f"supplied records missing {len(missing_rec_cids)} candidate(s) present in scored results: "
                f"{missing_rec_cids[:5]}"
            )
        record_input_ids = {}
        for cid in sorted(base_identity_map):
            rec = rec_by_cid[cid]
            rec_iid = rec.get("input_id")
            if not isinstance(rec_iid, str) or not rec_iid.strip():
                raise InputError(f"compare record {cid!r} missing valid input_id")
            if rec_iid.startswith("temporal_probe:") or rec_iid.startswith("no_image:"):
                raise InputError(f"compare record {cid!r} carries unexpected prefixed input_id: {rec_iid!r}")
            record_input_ids[cid] = rec_iid
        base_rec_mismatches = [
            f"{cid} (baseline={base_input_ids[cid]!r} != record={record_input_ids[cid]!r})"
            for cid in sorted(base_identity_map)
            if base_input_ids[cid] is not None and base_input_ids[cid] != record_input_ids[cid]
        ]
        if base_rec_mismatches:
            raise InputError(
                f"baseline base input_id disagrees with supplied records for {len(base_rec_mismatches)} "
                f"candidate(s): {base_rec_mismatches[:5]}"
            )

    present_source_types = sorted({r["sample"]["source_type"] for r in base_rows})
    if "real" not in present_source_types:
        source_types_to_report = ["real"] + present_source_types
    else:
        source_types_to_report = present_source_types

    comparisons: list[dict[str, Any]] = []
    seen_labels: set[tuple[str, int | None, str | None]] = set()
    for idx_pert, (explicit_mode, pert_result) in enumerate(perturbed_results):
        pert_meta = perturbed_metas[idx_pert] if perturbed_metas is not None else None
        guard.assert_not_sealed_subset_id(pert_result.get("eval_subset_id"), context="temporal_probe compare perturbed")
        guard.assert_not_sealed_split(pert_result.get("split"), context="temporal_probe compare perturbed")
        pert_rows = pert_result.get("samples")
        if not isinstance(pert_rows, list) or not pert_rows:
            raise InputError("perturbed result must contain a nonempty samples list")
        guard.assert_no_sealed(pert_rows, context="temporal_probe compare perturbed")
        if active_exclusions is not None:
            active_exclusions.assert_no_excluded(
                [r["sample"] for r in pert_rows if isinstance(r, dict) and isinstance(r.get("sample"), dict)],
                context="temporal_probe compare perturbed",
            )
        pert_summary, pert_input_ids, pert_mp_info, pert_pred_decode = _extract_run_summary(
            pert_result, explicit_mode=explicit_mode
        )
        if pert_summary["probe_mode"] is None:
            raise InputError(
                "cannot infer probe_mode for perturbed result; pass mode=<path> or probe-tagged predictions"
            )
        pert_max_pixels, pert_max_pixels_scope = _resolve_run_max_pixels(
            pert_summary,
            pert_mp_info,
            pert_meta,
            label=f"perturbed ({pert_summary['probe_mode']})",
        )
        if pert_max_pixels != base_max_pixels or pert_max_pixels_scope != base_max_pixels_scope:
            raise InputError(
                f"baseline max_pixels ({base_max_pixels!r}, scope={base_max_pixels_scope!r}) != "
                f"perturbed ({pert_summary['probe_mode']}) max_pixels ({pert_max_pixels!r}, "
                f"scope={pert_max_pixels_scope!r}); cross-max_pixels or cross-scope comparison is forbidden "
                "per docs/eval/eval-subset.md §4"
            )
        pert_decode_config = _resolve_run_decode_config(
            pert_pred_decode,
            pert_meta,
            is_fake_run=(pert_max_pixels_scope == FAKE_MAX_PIXELS_SCOPE),
            label=f"perturbed ({pert_summary['probe_mode']})",
        )
        if pert_decode_config != base_decode_config:
            raise InputError(
                f"baseline decode_config {base_decode_config!r} != "
                f"perturbed ({pert_summary['probe_mode']}) decode_config {pert_decode_config!r}; "
                "decoding configuration mismatch cannot be attributed to temporal perturbation"
            )
        if not allow_cross_model:
            if (
                base_summary["model_id"] is not None
                and pert_summary["model_id"] is not None
                and base_summary["model_id"] != pert_summary["model_id"]
            ):
                raise InputError(
                    f"baseline model_id {base_summary['model_id']!r} != perturbed model_id {pert_summary['model_id']!r} "
                    "(pass --allow-cross-model to override)"
                )
            if (
                base_summary["prompt_id"] is not None
                and pert_summary["prompt_id"] is not None
                and base_summary["prompt_id"] != pert_summary["prompt_id"]
            ):
                raise InputError(
                    f"baseline prompt_id {base_summary['prompt_id']!r} != perturbed prompt_id {pert_summary['prompt_id']!r} "
                    "(pass --allow-cross-model to override)"
                )

        pert_by_cid, pert_identity_map, pert_truth_map = _index_scored_rows(
            pert_rows, label=f"perturbed result ({pert_summary['probe_mode']})"
        )
        if pert_identity_map != base_identity_map:
            missing = sorted(set(base_identity_map) - set(pert_identity_map))
            extra = sorted(set(pert_identity_map) - set(base_identity_map))
            raise InputError(
                f"perturbed result ({pert_summary['probe_mode']}) sample identities do not match baseline "
                f"(missing={missing[:5]}, extra={extra[:5]})"
            )
        if pert_truth_map != base_truth_map:
            mismatched = sorted(cid for cid in base_truth_map if base_truth_map[cid] != pert_truth_map[cid])
            raise InputError(
                f"perturbed result ({pert_summary['probe_mode']}) review_id/review_status/truth disagrees with baseline "
                f"for {len(mismatched)} candidate(s): {mismatched[:5]}"
            )
        input_id_mismatches = [
            f"{cid} (baseline={base_input_ids[cid]!r} != perturbed={pert_input_ids[cid]!r})"
            for cid in sorted(base_identity_map)
            if base_input_ids[cid] is not None
            and pert_input_ids[cid] is not None
            and base_input_ids[cid] != pert_input_ids[cid]
        ]
        if input_id_mismatches:
            raise InputError(
                f"perturbed result ({pert_summary['probe_mode']}) base input_id disagrees with baseline "
                f"for {len(input_id_mismatches)} candidate(s): {input_id_mismatches[:5]}"
            )
        if record_input_ids is not None:
            pert_rec_mismatches = [
                f"{cid} (perturbed={pert_input_ids[cid]!r} != record={record_input_ids[cid]!r})"
                for cid in sorted(base_identity_map)
                if pert_input_ids[cid] is not None and pert_input_ids[cid] != record_input_ids[cid]
            ]
            if pert_rec_mismatches:
                raise InputError(
                    f"perturbed result ({pert_summary['probe_mode']}) base input_id disagrees with supplied records "
                    f"for {len(pert_rec_mismatches)} candidate(s): {pert_rec_mismatches[:5]}"
                )

        pert_attempted_cids = {
            cid for cid, row in pert_by_cid.items() if row["prediction_status"] != "unprocessed"
        }
        if pert_attempted_cids != base_attempted_cids:
            unproc_in_pert = sorted(base_attempted_cids - pert_attempted_cids)
            unproc_in_base = sorted(pert_attempted_cids - base_attempted_cids)
            raise InputError(
                f"perturbed result ({pert_summary['probe_mode']}) attempted/unprocessed coverage does not match baseline "
                f"(baseline_attempted={len(base_attempted_cids)}, perturbed_attempted={len(pert_attempted_cids)}, "
                f"unprocessed_only_in_perturbed={unproc_in_pert[:5]}, unprocessed_only_in_baseline={unproc_in_base[:5]})"
            )

        label_key = (pert_summary["probe_mode"], pert_summary["probe_seed"], pert_summary["run_id"])
        if label_key in seen_labels:
            raise InputError(f"duplicate perturbed comparison entry: {label_key}")
        seen_labels.add(label_key)

        by_source_type: dict[str, Any] = {}
        for stype in source_types_to_report:
            by_band: dict[str, Any] = {}
            for band in WIDTH_BANDS:
                b_band_rows = [
                    r
                    for r in base_rows
                    if r["sample"]["source_type"] == stype
                    and band_map[r["sample"]["candidate_id"]]["size_bucket"] == band
                ]
                p_band_rows = [pert_by_cid[r["sample"]["candidate_id"]] for r in b_band_rows]
                by_band[band] = _compare_band_rows(b_band_rows, p_band_rows)
            by_source_type[stype] = {"by_band": by_band}

        comparisons.append(
            {
                "probe_mode": pert_summary["probe_mode"],
                "probe_seed": pert_summary["probe_seed"],
                "run_id": pert_summary["run_id"],
                "model_id": pert_summary["model_id"],
                "prompt_id": pert_summary["prompt_id"],
                "num_frames": pert_summary["num_frames"],
                "max_pixels": pert_max_pixels,
                "max_pixels_scope": pert_max_pixels_scope,
                "max_pixels_verified": True,
                "decode_config": pert_decode_config,
                "decode_config_verified": True,
                "by_source_type": by_source_type,
            }
        )

    return {
        "schema": COMPARE_SCHEMA,
        "pooling_policy": "strict_per_width_band_no_cross_band_pooling",
        "width_bands": list(WIDTH_BANDS),
        "min_sources_for_ratio": MIN_SOURCES_FOR_RATIO,
        "baseline": base_summary,
        "comparisons": comparisons,
    }


def compare_predictions(
    manifest: dict[str, Any],
    reviews: list[dict[str, Any]],
    baseline_predictions: list[dict[str, Any]],
    perturbed_predictions_list: list[tuple[str | None, list[dict[str, Any]]]],
    *,
    records: list[dict[str, Any]] | None = None,
    width_map: dict[str, tuple[int | None, str]] | None = None,
    baseline_meta: dict[str, Any] | None = None,
    perturbed_metas: list[dict[str, Any] | None] | None = None,
    exclusions: DevExclusions | None = None,
    enforce_exclusions: bool = True,
    sealed_guard: SealedTestGuard | None = None,
    allow_cross_model: bool = False,
) -> dict[str, Any]:
    """Score baseline & perturbed predictions via ``score._score_impl`` and run per-band comparison."""
    guard = sealed_guard if sealed_guard is not None else load_sealed_test_guard()
    guard.assert_not_sealed_subset_id(manifest.get("eval_subset_id"), context="temporal_probe compare manifest")
    guard.assert_not_sealed_split(manifest.get("split"), context="temporal_probe compare manifest")
    if isinstance(manifest.get("samples"), list):
        guard.assert_no_sealed(manifest["samples"], context="temporal_probe compare manifest")
    guard.assert_no_sealed(baseline_predictions, context="temporal_probe compare baseline predictions")
    for _mode, pert_preds in perturbed_predictions_list:
        guard.assert_no_sealed(pert_preds, context="temporal_probe compare perturbed predictions")

    base_scored = _score_impl(
        manifest,
        reviews,
        baseline_predictions,
        exclusions=exclusions,
        enforce_exclusions=enforce_exclusions,
    )
    pert_scored_list: list[tuple[str | None, dict[str, Any]]] = []
    for explicit_mode, pert_preds in perturbed_predictions_list:
        pert_scored = _score_impl(
            manifest,
            reviews,
            pert_preds,
            exclusions=exclusions,
            enforce_exclusions=enforce_exclusions,
        )
        pert_scored_list.append((explicit_mode, pert_scored))

    return compare_scored_results(
        base_scored,
        pert_scored_list,
        records=records,
        width_map=width_map,
        baseline_meta=baseline_meta,
        perturbed_metas=perturbed_metas,
        exclusions=exclusions,
        enforce_exclusions=enforce_exclusions,
        sealed_guard=guard,
        allow_cross_model=allow_cross_model,
    )


def _fmt_ratio(metric: dict[str, Any], *, allow_ratio: bool) -> str:
    num, den, val = metric["numerator"], metric["denominator"], metric["value"]
    if not allow_ratio:
        return f"{num}/{den}（来源数 < {MIN_SOURCES_FOR_RATIO}，仅报计数）"
    if val is None:
        return f"{num}/{den}（无法计算）"
    return f"{num}/{den} ({val:.4f})"


def _fmt_delta(delta: float | None, *, allow_ratio: bool) -> str:
    if not allow_ratio:
        return "仅报计数"
    if delta is None:
        return "N/A"
    return f"{delta:+.4f}"


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render a strict per-band Markdown report (never pooling across width bands)."""
    base = comparison["baseline"]
    lines: list[str] = [
        "# 时序敏感度诊断报告（Temporal Sensitivity Probe）",
        "",
        f"- 契约版本：`{comparison['schema']}`",
        f"- 基线（`original`）：`run_id={base.get('run_id')}`，`model_id={base.get('model_id')}`，`prompt_id={base.get('prompt_id')}`，`max_pixels={base.get('max_pixels')}`（`scope={base.get('max_pixels_scope')}`）",
        "- **硬约束（`docs/eval/eval-subset.md` §3）**：三档画幅（`w_le_200`、`w_200_400`、`w_gt_400`）与 `real`/`virtual` 严格分档独立报告，**严禁跨档合并标签准确率、无法判断率或翻转率**；来源数 `< 3` 时仅报个案与计数、不报比例。",
        f"- **失效条件**：当评测子集成员、`script/five_label/five_label_eval/score.py`、`script/five_label/five_label_eval/temporal_probe.py` 对比契约（当前 `{comparison['schema']}`）、三画幅档判据（`width_rule_le200_lt400`：`width <= 200` / `200 < width < 400` / `width >= 400`）或基线/扰动评分产物（`results.json` / `comparison.json`）变更时，本报告结论须重新核对并重新生成。",
        "",
    ]
    for comp in comparison["comparisons"]:
        seed_note = f" (seed={comp['probe_seed']})" if comp.get("probe_seed") is not None else ""
        nf_note = f", num_frames={comp['num_frames']}" if comp.get("num_frames") is not None else ""
        lines.extend(
            [
                f"## 扰动模式：`{comp['probe_mode']}`{seed_note}{nf_note}",
                "",
                f"- `run_id={comp.get('run_id')}`，`model_id={comp.get('model_id')}`，`prompt_id={comp.get('prompt_id')}`，`max_pixels={comp.get('max_pixels')}`（`scope={comp.get('max_pixels_scope')}`）",
                "",
            ]
        )
        for stype, sdata in comp["by_source_type"].items():
            lines.extend([f"### 来源类型：`{stype}`", ""])
            for band in WIDTH_BANDS:
                b = sdata["by_band"][band]
                allow_ratio = bool(b["ratio_reportable"])
                lines.append(f"#### 画幅档：`{band}`（片段 {b['clips']}，来源 {b['sources']}）")
                lines.append("")
                if b["clips"] == 0:
                    lines.append("本档无片段（0 片段 / 0 来源），不计比例，不并入其他档。")
                    lines.append("")
                    continue
                if b["low_source_count_warning"]:
                    lines.append(
                        f"> **注意**：本档来源数 = {b['sources']} < {MIN_SOURCES_FOR_RATIO}，按 `docs/eval/eval-subset.md` §3 仅报计数与个案，不报统计比例。"
                    )
                    lines.append("")
                lines.append(
                    f"- 请求状态（基线）：`{json.dumps(b['baseline_request_status_counts'], ensure_ascii=False)}`"
                )
                lines.append(
                    f"- 请求状态（扰动）：`{json.dumps(b['perturbed_request_status_counts'], ensure_ascii=False)}`"
                )
                lines.append(
                    f"- 格式严格合法：基线 {_fmt_ratio(b['strict_format_valid']['original'], allow_ratio=allow_ratio)} → "
                    f"扰动 {_fmt_ratio(b['strict_format_valid']['perturbed'], allow_ratio=allow_ratio)} "
                    f"（Δ={_fmt_delta(b['strict_format_valid']['delta'], allow_ratio=allow_ratio)}）"
                )
                lines.append("")
                lines.append("| 字段 | 准确率（基线） | 准确率（扰动） | 准确率 Δ | 无法判断率（基线） | 无法判断率（扰动） | 无法判断率 Δ | 预测翻转率 |")
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
                for field in FIELDS:
                    fm = b["fields"][field]
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                field,
                                _fmt_ratio(fm["accuracy"]["original"], allow_ratio=allow_ratio),
                                _fmt_ratio(fm["accuracy"]["perturbed"], allow_ratio=allow_ratio),
                                _fmt_delta(fm["accuracy"]["delta"], allow_ratio=allow_ratio),
                                _fmt_ratio(fm["uncertain_rate"]["original"], allow_ratio=allow_ratio),
                                _fmt_ratio(fm["uncertain_rate"]["perturbed"], allow_ratio=allow_ratio),
                                _fmt_delta(fm["uncertain_rate"]["delta"], allow_ratio=allow_ratio),
                                _fmt_ratio(fm["flip_rate"], allow_ratio=allow_ratio),
                            ]
                        )
                        + " |"
                    )
                lines.append("")
                diag = b["temporal_directional_diagnostic"]
                tf = diag["true_fracturing"]
                fb = tf["from_baseline_fracturing"]
                ac = tf["all_true_fracturing_perturbed_collapse"]
                bc = diag["band_prediction_collapse"]
                lines.extend(
                    [
                        "**时序方向诊断（真值 `断裂状态 = 发生断裂` 片段）**",
                        "",
                        f"- 真值 `发生断裂` 片段：{tf['total_clips']}（来源 {tf['sources']}）；基线预测为 `发生断裂` 且扰动已尝试：{tf['baseline_correct_fracturing_clips']}",
                        f"- 基线 `发生断裂` 经扰动后的去向："
                        f"保持 `发生断裂` {_fmt_ratio(fb['stayed_fracturing'], allow_ratio=allow_ratio)}；"
                        f"翻为 `未断裂` {_fmt_ratio(fb['to_unfractured'], allow_ratio=allow_ratio)}；"
                        f"翻为 `已断裂` {_fmt_ratio(fb['to_fractured'], allow_ratio=allow_ratio)}；"
                        f"翻为 `无法判断` {_fmt_ratio(fb['to_uncertain'], allow_ratio=allow_ratio)}；"
                        f"非合法输出 {_fmt_ratio(fb['to_non_valid'], allow_ratio=allow_ratio)}；"
                        f"脱离 `发生断裂` 合计 {_fmt_ratio(fb['flipped_away_from_fracturing'], allow_ratio=allow_ratio)}",
                        f"- 全部真值 `发生断裂` 片段在扰动下坍缩（非 `发生断裂`）："
                        f"{_fmt_ratio(ac['not_fracturing'], allow_ratio=allow_ratio)}（`未断裂` {_fmt_ratio(ac['to_unfractured'], allow_ratio=allow_ratio)} / "
                        f"`已断裂` {_fmt_ratio(ac['to_fractured'], allow_ratio=allow_ratio)} / `无法判断` {_fmt_ratio(ac['to_uncertain'], allow_ratio=allow_ratio)} / "
                        f"非合法输出 {_fmt_ratio(ac['to_non_valid'], allow_ratio=allow_ratio)}）",
                        f"- 全档 `断裂状态` 坍缩：基线预测 `发生断裂` {_fmt_ratio(bc['predicted_fracturing_original'], allow_ratio=allow_ratio)} → "
                        f"扰动 {_fmt_ratio(bc['predicted_fracturing_perturbed'], allow_ratio=allow_ratio)} "
                        f"（Δ={_fmt_delta(bc['predicted_fracturing_delta'], allow_ratio=allow_ratio)}）；"
                        f"扰动后主类 `{bc['perturbed_majority_class']['label']}` 占比 {_fmt_ratio(bc['perturbed_majority_class']['share'], allow_ratio=allow_ratio)}",
                        "",
                        "**动态现象坍缩（基线预测 `是` 经扰动后的去向）**",
                        "",
                    ]
                )
                dyn = diag["dynamic_phenomena_collapse"]
                for dyn_field in DYNAMIC_PHENOMENA_FIELDS:
                    d_info = dyn[dyn_field]
                    lines.append(
                        f"- `{dyn_field}`（基线预测 `是` 共 {d_info['baseline_yes_clips']} 条）："
                        f"保持 `是` {_fmt_ratio(d_info['stayed_yes'], allow_ratio=allow_ratio)}；"
                        f"翻为 `否` {_fmt_ratio(d_info['yes_to_no'], allow_ratio=allow_ratio)}；"
                        f"翻为 `无法判断` {_fmt_ratio(d_info['yes_to_uncertain'], allow_ratio=allow_ratio)}；"
                        f"非合法输出 {_fmt_ratio(d_info['yes_to_non_valid'], allow_ratio=allow_ratio)}；"
                        f"脱离 `是` 合计 {_fmt_ratio(d_info['collapsed_away_from_yes'], allow_ratio=allow_ratio)}"
                    )
                lines.append("")
                if b["cases"]:
                    lines.append("**低来源数个案明细（仅计数与个案，不作统计比例）**")
                    lines.append("")
                    for case in b["cases"]:
                        lines.append(
                            f"- `{case['candidate_id']}` ({case['source_id']})：真值 `{case['truth_fracture_state']}`，"
                            f"基线 `{case['original_fracture_state']}` → 扰动 `{case['perturbed_fracture_state']}`，"
                            f"翻转字段 {len(case['flipped_fields'])} 个"
                        )
                    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# CLI helpers & entrypoint
# --------------------------------------------------------------------------------------
def _parse_mode_path_arg(spec: str) -> tuple[str | None, Path]:
    if "=" in spec:
        prefix, rest = spec.split("=", 1)
        if prefix in PERTURBATION_MODES and rest.strip():
            return prefix, Path(rest)
    return None, Path(spec)


def _load_records_and_manifest_for_cli(
    args: argparse.Namespace,
    *,
    exclusions: DevExclusions | None,
    sealed_guard: SealedTestGuard,
) -> tuple[list[dict[str, Any]], dict[str, Any], str | None, Path]:
    profiles = paths.load_profile(args.profile) if getattr(args, "profile", None) else None
    if not args.input_config and profiles is None:
        raise InputError("provide --input-config or --profile")
    input_config = Path(args.input_config) if args.input_config else profiles["output_dir"] / "records.jsonl"
    records = read_records(input_config)
    selection = None
    if args.candidate_ids:
        raw_sel_obj = read_json(args.candidate_ids)
        if isinstance(raw_sel_obj, dict):
            sealed_guard.assert_not_sealed_subset_id(
                raw_sel_obj.get("subset_id"), context="temporal_probe candidate_ids"
            )
            sealed_guard.assert_not_sealed_split(
                raw_sel_obj.get("split"), context="temporal_probe candidate_ids"
            )
        selection = load_candidate_selection(args.candidate_ids)
        sealed_guard.assert_not_sealed_subset_id(selection.subset_id, context="temporal_probe candidate_ids")
        sealed_guard.assert_no_sealed(selection.candidate_ids, context="temporal_probe candidate_ids")
        if exclusions is not None:
            exclusions.assert_no_excluded(selection.candidate_ids, context="temporal_probe candidate_ids")
        by_id: dict[Any, dict[str, Any]] = {}
        for record in records:
            rcid = record.get("candidate_id") if isinstance(record, dict) else None
            if rcid in by_id:
                raise InputError(f"duplicate candidate_id in input records: {rcid}")
            by_id[rcid] = record
        selected = selection.candidate_ids
        duplicated = sorted(cid for cid in set(selected) if selected.count(cid) > 1)
        missing = [cid for cid in selected if cid not in by_id]
        if duplicated or missing:
            raise InputError(
                f"duplicate candidate_id in candidate_ids: {duplicated}"
                if duplicated
                else f"candidate_id not found in input records: {missing}"
            )
        records = [by_id[cid] for cid in selected]
        for record in records:
            selection.assert_manifest_sha256(
                record.get("manifest_sha256", ""),
                context=f"temporal_probe record {record.get('candidate_id')}",
            )

    manifest = read_json(args.manifest)
    manifest_subset_id = manifest.get("eval_subset_id") if isinstance(manifest, dict) else None
    sealed_guard.assert_not_sealed_subset_id(manifest_subset_id, context="temporal_probe manifest")
    selection_subset_id = selection.subset_id if selection is not None else None
    if selection_subset_id is not None and manifest_subset_id is not None and selection_subset_id != manifest_subset_id:
        raise InputError(
            f"temporal_probe eval_subset_id mismatch: --candidate-ids={selection_subset_id!r} != manifest={manifest_subset_id!r}"
        )
    effective_subset_id = selection_subset_id or manifest_subset_id
    manifest_samples = _validate_manifest_samples(
        manifest,
        exclusions=exclusions,
        enforce_exclusions=exclusions is not None,
        sealed_guard=sealed_guard,
    )
    if effective_subset_id is not None:
        verify_frozen_subset_samples(
            effective_subset_id,
            manifest_samples.values(),
            context="temporal_probe manifest",
        )
    if selection is not None:
        selected_set = set(selection.candidate_ids)
        if selection.expected_manifest_sha256 is not None and set(manifest_samples) != selected_set:
            extra = sorted(set(manifest_samples) - selected_set)
            missing_in_manifest = sorted(selected_set - set(manifest_samples))
            raise InputError(
                f"temporal_probe manifest samples do not match frozen subset {selection.subset_id or EVAL_SUBSET_SCHEMA} "
                f"(extra={len(extra)} {extra[:5]}, missing={len(missing_in_manifest)} {missing_in_manifest[:5]})"
            )
        selection.assert_samples_match_source_manifest(
            [sample for sample in manifest_samples.values() if sample.get("candidate_id") in selected_set],
            context="temporal_probe manifest",
        )
    sealed_guard.assert_no_sealed(records, context="temporal_probe records")
    if exclusions is not None:
        exclusions.assert_no_excluded(records, context="temporal_probe records")
    return records, manifest, effective_subset_id, input_config


def _cmd_plan(args: argparse.Namespace) -> int:
    sealed_guard = load_sealed_test_guard()
    exclusions = load_dev_exclusions(args.exclusions)
    records, manifest, effective_subset_id, input_config = _load_records_and_manifest_for_cli(
        args, exclusions=exclusions, sealed_guard=sealed_guard
    )
    raw_modes = args.mode
    if raw_modes == ["all"]:
        modes: list[str] = list(PERTURBATION_MODES)
    else:
        modes = raw_modes
    frames_dir = Path(args.frames_dir) if args.frames_dir else (input_config.parent if args.verify_frames else None)
    plan = build_probe_plan(
        records,
        manifest,
        modes=modes,
        probe_seed=args.probe_seed,
        frames_dir=frames_dir,
        exclusions=exclusions,
        enforce_exclusions=True,
        eval_subset_id=effective_subset_id,
        sealed_guard=sealed_guard,
    )
    rendered = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        with Path(args.output).open("x", encoding="utf-8") as stream:
            stream.write(rendered)
        print(
            f"Wrote temporal probe plan to {args.output}; modes={plan['modes']}; "
            f"candidates={plan['candidate_count']}; source_num_frames={plan['source_num_frames']}"
        )
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    sealed_guard = load_sealed_test_guard()
    exclusions = load_dev_exclusions(args.exclusions)
    records, manifest, effective_subset_id, input_config = _load_records_and_manifest_for_cli(
        args, exclusions=exclusions, sealed_guard=sealed_guard
    )
    prompt_text, prompt_identity = load_prompt(args.prompt_file)
    frames_dir = Path(args.frames_dir) if args.frames_dir else input_config.parent
    meta_output = Path(args.meta_output) if args.meta_output else Path(f"{args.output}.meta.json")
    decode_config = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "top_p": args.top_p,
        "seed": args.decode_seed,
    }
    _validate_decode_config(decode_config)

    sampling_policy = _record_sampling_policy(records[0]) if records else None
    backend: InferenceBackend
    if args.backend == "fake":
        if args.model_id != "fake":
            raise InputError("fake backend only accepts --model-id fake")
        backend = FakeBackend(model_id=args.model_id, no_image=False)
    else:
        if not args.endpoint:
            raise InputError("--endpoint is required for --backend http")
        try:
            from .backends.http_backend import HttpBackend
        except ImportError as exc:
            raise InputError(f"http backend requires httpx to be installed: {exc}") from exc
        backend = HttpBackend(
            endpoint=args.endpoint,
            model_id=args.model_id,
            api_model_name=args.api_model_name,
            api_key_env=args.api_key_env,
            timeout_seconds=args.timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            seed=args.decode_seed,
            max_pixels=args.max_pixels,
            sampling_policy=sampling_policy,
            no_image=False,
        )

    try:
        predictions, run_meta = run_probe_inference(
            records,
            manifest,
            backend=backend,
            mode=args.mode,
            run_id=args.run_id,
            prompt_id=prompt_identity,
            prompt_text=prompt_text,
            model_id=args.model_id,
            frames_dir=frames_dir,
            probe_seed=args.probe_seed,
            timeout_seconds=args.timeout,
            decode_config=decode_config,
            output_path=Path(args.output),
            meta_output_path=meta_output,
            exclusions=exclusions,
            enforce_exclusions=True,
            eval_subset_id=effective_subset_id,
            sealed_guard=sealed_guard,
        )
    finally:
        backend.close()
    print(
        f"Wrote {len(predictions)} temporal probe predictions to {args.output}; "
        f"mode={args.mode}; num_frames={run_meta['num_frames']}; backend={args.backend}; "
        f"prompt_id={prompt_identity}; meta={meta_output}"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    sealed_guard = load_sealed_test_guard()
    exclusions = load_dev_exclusions(args.exclusions)
    records = read_records(args.records) if args.records else None
    if records is not None:
        sealed_guard.assert_no_sealed(records, context="temporal_probe compare records")
        exclusions.assert_no_excluded(records, context="temporal_probe compare records")

    using_results = args.baseline_results is not None or bool(args.perturbed_results)
    using_preds = args.baseline_predictions is not None or bool(args.perturbed_predictions)
    if using_results and using_preds:
        raise InputError("cannot mix --baseline-results/--perturbed-results with --baseline-predictions/--perturbed-predictions")
    if not using_results and not using_preds:
        raise InputError("provide either --baseline-results + --perturbed-results or --baseline-predictions + --perturbed-predictions")

    def _load_cli_metas(
        base_input_path: Path,
        pert_input_specs: list[tuple[str | None, Path]],
        *,
        is_results: bool,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any] | None]]:
        if args.baseline_meta:
            b_meta = read_json(args.baseline_meta)
        else:
            auto_base = _discover_sidecar_meta_path(base_input_path, is_results=is_results)
            b_meta = read_json(auto_base) if auto_base is not None else None

        p_metas: list[dict[str, Any] | None] = []
        if args.perturbed_meta:
            if len(args.perturbed_meta) != len(pert_input_specs):
                raise InputError(
                    f"--perturbed-meta count ({len(args.perturbed_meta)}) must match perturbed inputs count ({len(pert_input_specs)})"
                )
            for (input_mode, _input_path), meta_spec in zip(pert_input_specs, args.perturbed_meta):
                meta_mode, meta_path = _parse_mode_path_arg(meta_spec)
                if meta_mode is not None and input_mode is not None and meta_mode != input_mode:
                    raise InputError(
                        f"--perturbed-meta mode {meta_mode!r} disagrees with perturbed input mode {input_mode!r}"
                    )
                p_metas.append(read_json(meta_path))
        else:
            for _input_mode, input_path in pert_input_specs:
                auto_pert = _discover_sidecar_meta_path(input_path, is_results=is_results)
                p_metas.append(read_json(auto_pert) if auto_pert is not None else None)
        return b_meta, p_metas

    if using_results:
        if not args.baseline_results or not args.perturbed_results:
            raise InputError("both --baseline-results and --perturbed-results are required")
        base_res_path = Path(args.baseline_results)
        base_res = read_json(base_res_path)
        pert_specs = [_parse_mode_path_arg(spec) for spec in args.perturbed_results]
        pert_list: list[tuple[str | None, dict[str, Any]]] = [
            (explicit_mode, read_json(path)) for explicit_mode, path in pert_specs
        ]
        baseline_meta, perturbed_metas = _load_cli_metas(base_res_path, pert_specs, is_results=True)
        comparison = compare_scored_results(
            base_res,
            pert_list,
            records=records,
            baseline_meta=baseline_meta,
            perturbed_metas=perturbed_metas,
            exclusions=exclusions,
            enforce_exclusions=True,
            sealed_guard=sealed_guard,
            allow_cross_model=args.allow_cross_model,
        )
    else:
        if not args.baseline_predictions or not args.perturbed_predictions:
            raise InputError("both --baseline-predictions and --perturbed-predictions are required")
        if not args.manifest or not args.reviews:
            raise InputError("--manifest and --reviews are required when comparing raw predictions")
        manifest = read_json(args.manifest)
        reviews = read_jsonl(args.reviews)
        base_preds_path = Path(args.baseline_predictions)
        base_preds = read_jsonl(base_preds_path)
        pert_specs = [_parse_mode_path_arg(spec) for spec in args.perturbed_predictions]
        pert_preds_list: list[tuple[str | None, list[dict[str, Any]]]] = [
            (explicit_mode, read_jsonl(path)) for explicit_mode, path in pert_specs
        ]
        baseline_meta, perturbed_metas = _load_cli_metas(base_preds_path, pert_specs, is_results=False)
        comparison = compare_predictions(
            manifest,
            reviews,
            base_preds,
            pert_preds_list,
            records=records,
            baseline_meta=baseline_meta,
            perturbed_metas=perturbed_metas,
            exclusions=exclusions,
            enforce_exclusions=True,
            sealed_guard=sealed_guard,
            allow_cross_model=args.allow_cross_model,
        )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(render_comparison_markdown(comparison), encoding="utf-8")
    print(
        f"Wrote {out_dir / 'comparison.json'} and {out_dir / 'report.md'} "
        f"({len(comparison['comparisons'])} perturbed run(s))"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = subparsers.add_parser("plan", help="Dry-run / inspect perturbation plan & frame permutations as JSON")
    p_plan.add_argument("--manifest", required=True, help="Scoring manifest JSON")
    p_plan.add_argument("--input-config", help="Frames records JSONL (8-frame or 16-frame)")
    p_plan.add_argument("--profile", help="Optional path profile to default --input-config")
    p_plan.add_argument("--candidate-ids", help="JSON array or frozen eval-subset JSON (refuses eval-test-v1)")
    p_plan.add_argument(
        "--mode",
        nargs="+",
        default=["all"],
        choices=PERTURBATION_MODES + ("all",),
        help="One or more perturbation modes, or 'all'",
    )
    p_plan.add_argument("--probe-seed", type=int, default=None, help="Deterministic seed for mode='shuffle' (default 42)")
    p_plan.add_argument("--frames-dir", help="Optional L3 frames directory to verify PNGs read-only")
    p_plan.add_argument("--verify-frames", action="store_true", help="Verify on-disk L3 PNGs under --frames-dir or input-config parent")
    p_plan.add_argument("--output", help="Optional new JSON path (exclusive write); prints to stdout if omitted")
    p_plan.add_argument("--exclusions", help=f"Optional extra DEC-007 exclusions JSON (default extends {DEFAULT_EXCLUSIONS_PATH.name})")

    # run
    p_run = subparsers.add_parser("run", help="Run temporal-probe inference via fake or http backend")
    p_run.add_argument("--manifest", required=True, help="Scoring manifest JSON")
    p_run.add_argument("--input-config", help="Frames records JSONL (8-frame or 16-frame)")
    p_run.add_argument("--frames-dir", help="Directory holding <candidate_id>/frame_*.png; defaults to --input-config parent")
    p_run.add_argument("--profile", help="Optional path profile to default --input-config")
    p_run.add_argument("--candidate-ids", help="JSON array or frozen eval-subset JSON (refuses eval-test-v1)")
    p_run.add_argument("--mode", required=True, choices=PERTURBATION_MODES, help="Perturbation mode to run")
    p_run.add_argument("--probe-seed", type=int, default=None, help="Deterministic seed for mode='shuffle' (default 42)")
    p_run.add_argument("--run-id", required=True, help="Unique run ID for this probe run")
    p_run.add_argument("--model-id", default="fake", help="Model ID ('fake' only allowed with --backend fake)")
    p_run.add_argument("--prompt-file", required=True, help="Prompt text file; exact bytes sent and hashed")
    p_run.add_argument("--output", required=True, help="New predictions JSONL; never overwrites")
    p_run.add_argument("--meta-output", help="Sidecar run metadata JSON path (defaults to <output>.meta.json)")
    p_run.add_argument("--backend", default="fake", choices=("fake", "http"), help="Inference backend")
    p_run.add_argument("--endpoint", help="OpenAI-compatible base URL (required for --backend http)")
    p_run.add_argument("--api-model-name", help="Model name sent in HTTP payload (defaults to --model-id)")
    p_run.add_argument("--api-key-env", help="Environment variable holding optional Bearer token")
    p_run.add_argument("--timeout", type=float, default=600.0, help="Per-request timeout in seconds")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--max-tokens", type=int, default=512)
    p_run.add_argument("--top-p", type=float, default=None)
    p_run.add_argument("--decode-seed", type=int, default=None, help="Optional decoding seed forwarded to backend")
    p_run.add_argument("--max-pixels", type=int, default=None, help="Processor-side max_pixels forwarded in HTTP payload")
    p_run.add_argument("--exclusions", help="Optional extra DEC-007 exclusions JSON")

    # compare
    p_cmp = subparsers.add_parser("compare", help="Compare baseline (original) vs perturbed results per width band")
    p_cmp.add_argument("--baseline-results", help="Baseline scored results.json (original)")
    p_cmp.add_argument(
        "--perturbed-results",
        nargs="+",
        help="One or more perturbed scored results.json (optionally prefixed as mode=path)",
    )
    p_cmp.add_argument("--manifest", help="Scoring manifest JSON (required with --baseline-predictions)")
    p_cmp.add_argument("--reviews", help="Reviews JSONL (required with --baseline-predictions)")
    p_cmp.add_argument("--baseline-predictions", help="Baseline predictions.jsonl (original)")
    p_cmp.add_argument(
        "--perturbed-predictions",
        nargs="+",
        help="One or more perturbed predictions.jsonl (optionally prefixed as mode=path)",
    )
    p_cmp.add_argument("--baseline-meta", help="Optional sidecar .meta.json for baseline run (auto-discovered if adjacent)")
    p_cmp.add_argument(
        "--perturbed-meta",
        nargs="+",
        help="Optional sidecar .meta.json path(s) aligned 1-to-1 with perturbed inputs (auto-discovered if adjacent)",
    )
    p_cmp.add_argument("--records", help="Frames records JSONL providing authoritative media.width / size_bucket")
    p_cmp.add_argument("--output", required=True, help="New output directory for comparison.json and report.md")
    p_cmp.add_argument("--allow-cross-model", action="store_true", help="Allow comparing runs with different model_id/prompt_id")
    p_cmp.add_argument("--exclusions", help="Optional extra DEC-007 exclusions JSON")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            return _cmd_plan(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "compare":
            return _cmd_compare(args)
        raise InputError(f"unknown subcommand: {args.command!r}")
    except (InputError, OSError, UnicodeError, NotImplementedError, paths.EvalPathError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
