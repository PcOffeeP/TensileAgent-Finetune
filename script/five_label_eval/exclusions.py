"""DEC-007 exclusion guard and frozen eval-subset candidate-ID loader.

Loads ``data/splits/dev-exclusions.json`` (schema ``tensile-dev-exclusions/1``) and
prevents excluded dev sources (``video_0006``, ``video_0079``), their 20 derived
sub-videos, and the 15 isolated virtual videos from entering evaluation manifests,
frame extraction, inference, or scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from .errors import InputError
from .score import decode_file

EXCLUSIONS_SCHEMA = "tensile-dev-exclusions/1"
EVAL_SUBSET_SCHEMA = "tensile-eval-subset/1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUSIONS_PATH = REPO_ROOT / "data" / "splits" / "dev-exclusions.json"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

VIRTUAL_SUBSET = "eval-virtual-v1"
VIRTUAL_MANIFEST = f"data/virtual/{VIRTUAL_SUBSET}/sub_video/manifest.json"

V1_REVIEWS_CUTOFF_CREATED_AT = "2026-11-25T08:46:05.068136+00:00"
# Independent immutable v1 contract pins (shared across freeze/verify and all consuming CLIs).
V1_PINNED_INPUTS = {
    "manifest_sha256": "c70686630c8fa0277305cc25a09821bc04ab853f6ce8a6ac3ca795998c08ac0f",
    "reviews_sha256": "dfe682763c8308c66387642ddb0d0ce67d2c25a2a21c4ac404ac1f7478592f27",
    "reviews_cutoff_created_at": V1_REVIEWS_CUTOFF_CREATED_AT,
    "reviews_cutoff_sha256": "ea5f0f193b35ec712c9ad9c1e45dd442b84e5c15aad5248e2bd78249315e5ba4",
    "dev_exclusions_sha256": "52d9b04af7924cab58c95451dd48eb1e597a61582e5bd47fc7f603c7844b0758",
    "splits_manifest_sha256": "1ad84afb9a9eb122d6d7cdc13b78a975567a51667eaeacfabd5748c1055f6ae2",
    "split_identity_sha256": "efad59978a54e1d570b8191c62985467bbef8d7fc6fbcce0cd1ce90ed41e9d22",
    "label_rules_sha256": "c7bbb2e505ffebec02131082ab6b5219a9324b7a5044689e2d6a485b7f8355d8",
    "batches_sha256": "6d5024f4992d9be34a1bad65c6113a6332a10d0114d9291aa2bec0a04a6f87f9",
}
V1_PINNED_MEMBERS = {
    "eval-dev-v1": {
        "candidate_count": 210,
        "source_count": 87,
        "candidate_ids_sha256": "f3116f8a91bdf9d6eea2728eb2b2a5686fe7fd0dbb239d1e775c6beec5edcf44",
    },
    "eval-test-v1": {
        "candidate_count": 314,
        "source_count": 21,
        "candidate_ids_sha256": "92f24798fdeaa185f6ff194ddabe212c40602bdd55fc8934e93d0f4564649f5c",
    },
}


def assert_training_ids_allowed(*identifiers):
    """The independent virtual diagnostic namespace is permanently held out of SFT."""
    for value in identifiers:
        if isinstance(value, str) and value.startswith("veval_"):
            raise InputError(f"virtual eval ID permanently forbidden in training: {value}")


def candidate_ids_sha256(cids: list[str]) -> str:
    return hashlib.sha256(json.dumps(cids, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CandidateSelection:
    """Candidate IDs plus optional frozen-subset manifest digest binding."""

    candidate_ids: list[str]
    expected_manifest_sha256: str | None = None
    subset_id: str | None = None
    manifest_path: str | None = None
    source_type: str | None = None
    eval_pairs: list | None = None
    review_ids: dict | None = None
    input_ids: dict | None = None
    full_labels_sha256: dict | None = None
    input_fields_sha256: dict | None = None

    def assert_manifest_sha256(self, actual_manifest_sha256: str, *, context: str = "selection") -> None:
        """Fail closed when a frozen eval subset is applied to a different manifest."""
        if self.expected_manifest_sha256 is None:
            return
        if actual_manifest_sha256 != self.expected_manifest_sha256:
            label = self.subset_id or EVAL_SUBSET_SCHEMA
            raise InputError(
                f"{context}: frozen subset {label!r} requires manifest_sha256="
                f"{self.expected_manifest_sha256}, got {actual_manifest_sha256!r}"
            )

    def assert_samples_match_source_manifest(
        self,
        samples: Iterable[dict[str, Any]],
        *,
        context: str = "selection",
        repo_root: Path = REPO_ROOT,
    ) -> None:
        """Independently verify downstream sample clip_sha256/source_id/source_type against the frozen source manifest."""
        if self.expected_manifest_sha256 is None:
            return
        rel = self.manifest_path or "data/sub_video/manifest.json"
        source_manifest_path = Path(rel) if Path(rel).is_absolute() else repo_root / rel
        try:
            raw = source_manifest_path.read_bytes()
        except OSError as exc:
            raise InputError(
                f"{context}: cannot read frozen source manifest {source_manifest_path}: {exc}"
            ) from exc
        actual_sha = hashlib.sha256(raw).hexdigest()
        self.assert_manifest_sha256(actual_sha, context=f"{context} source_manifest")
        source_obj = decode_file(raw.decode("utf-8"), str(source_manifest_path))
        raw_cands = source_obj.get("candidates") if isinstance(source_obj, dict) else None
        if not isinstance(raw_cands, list):
            raise InputError(f"{context}: frozen source manifest missing candidates array")
        by_id = {
            row["candidate_id"]: row
            for row in raw_cands
            if isinstance(row, dict) and isinstance(row.get("candidate_id"), str)
        }
        expected_stype = self.source_type or "real"
        for sample in samples:
            cid = sample.get("candidate_id")
            self.assert_manifest_sha256(
                sample.get("manifest_sha256", ""),
                context=f"{context}:{cid}",
            )
            src = by_id.get(cid)
            if src is None:
                raise InputError(f"{context}:{cid}: candidate absent from frozen source manifest")
            src_clip_sha = (src.get("output") or {}).get("sha256") if isinstance(src.get("output"), dict) else None
            if sample.get("clip_sha256") != src_clip_sha:
                raise InputError(
                    f"{context}:{cid}: clip_sha256 {sample.get('clip_sha256')!r} != frozen source manifest {src_clip_sha!r}"
                )
            src_video_id = src.get("source_video_id")
            if sample.get("source_id") != src_video_id:
                raise InputError(
                    f"{context}:{cid}: source_id {sample.get('source_id')!r} != frozen source manifest {src_video_id!r}"
                )
            if sample.get("source_type") != expected_stype:
                raise InputError(
                    f"{context}:{cid}: source_type {sample.get('source_type')!r} != frozen subset {expected_stype!r}"
                )


@dataclass(frozen=True)
class DevExclusions:
    """Validated DEC-007 exclusion sets loaded from ``dev-exclusions.json``."""

    path: str | None
    sha256: str | None
    decision_id: str
    excluded_source_ids: frozenset[str]
    excluded_candidate_ids: frozenset[str]
    isolated_virtual_ids: frozenset[str]
    extra_path: str | None = None
    extra_sha256: str | None = None

    def violation_reasons(
        self,
        *,
        candidate_id: str | None = None,
        source_id: str | None = None,
        source_type: str | None = None,
    ) -> list[str]:
        """Return all DEC-007 exclusion reasons matching the given item."""
        del source_type  # Never let self-reported source_type bypass isolated_virtual_ids.
        reasons: list[str] = []
        if isinstance(source_id, str) and source_id in self.excluded_source_ids:
            reasons.append(f"excluded_dev_source:{source_id}")
        if isinstance(candidate_id, str) and candidate_id in self.excluded_candidate_ids:
            reasons.append(f"excluded_subvideo_id:{candidate_id}")
        if isinstance(candidate_id, str) and candidate_id in self.isolated_virtual_ids:
            reasons.append(f"isolated_virtual_video:{candidate_id}")
        if isinstance(source_id, str) and source_id in self.isolated_virtual_ids:
            reasons.append(f"isolated_virtual_video:{source_id}")
        return reasons

    def is_excluded(
        self,
        *,
        candidate_id: str | None = None,
        source_id: str | None = None,
        source_type: str | None = None,
    ) -> bool:
        return bool(
            self.violation_reasons(
                candidate_id=candidate_id,
                source_id=source_id,
                source_type=source_type,
            )
        )

    @staticmethod
    def _extract_source_id(row: dict[str, Any]) -> str | None:
        sid = row.get("source_id")
        svid = row.get("source_video_id")
        if (
            isinstance(sid, str)
            and sid.strip()
            and isinstance(svid, str)
            and svid.strip()
            and sid != svid
        ):
            raise InputError(
                f"{row.get('candidate_id') or '<unknown>'}: conflicting source_id {sid!r} != source_video_id {svid!r}"
            )
        if isinstance(svid, str) and svid.strip():
            return svid
        if isinstance(sid, str) and sid.strip():
            return sid
        return None

    def find_violations(self, items: Iterable[Any]) -> list[dict[str, Any]]:
        """Inspect candidate IDs or candidate/sample dicts and return DEC-007 violations."""
        violations: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, str):
                cid, sid, stype = item, None, None
            elif isinstance(item, dict):
                cid = item.get("candidate_id")
                sid = self._extract_source_id(item)
                stype = item.get("source_type")
            else:
                continue
            reasons = self.violation_reasons(
                candidate_id=cid if isinstance(cid, str) else None,
                source_id=sid if isinstance(sid, str) else None,
                source_type=stype if isinstance(stype, str) else None,
            )
            if reasons:
                violations.append(
                    {
                        "candidate_id": cid,
                        "source_id": sid,
                        "reasons": reasons,
                    }
                )
        return violations

    def assert_no_excluded(self, items: Iterable[Any], *, context: str = "selection") -> None:
        """Raise ``InputError`` if any item violates DEC-007 exclusions."""
        violations = self.find_violations(items)
        if not violations:
            return
        preview = ", ".join(
            f"{v['candidate_id'] or v['source_id']}({';'.join(v['reasons'])})"
            for v in violations[:10]
        )
        suffix = f" ... (+{len(violations) - 10} more)" if len(violations) > 10 else ""
        source_hint = self.path or "data/splits/dev-exclusions.json"
        raise InputError(
            f"{context}: contains {len(violations)} DEC-007 excluded item(s) "
            f"[{preview}{suffix}] per {self.decision_id} ({source_hint})"
        )

    def filter_candidates(self, candidates: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Partition candidate dicts into ``(clean, excluded)`` preserving order."""
        kept: list[dict[str, Any]] = []
        removed: list[dict[str, Any]] = []
        for row in candidates:
            sid = self._extract_source_id(row)
            if self.is_excluded(
                candidate_id=row.get("candidate_id"),
                source_id=sid,
                source_type=row.get("source_type"),
            ):
                removed.append(row)
            else:
                kept.append(row)
        return kept, removed

    def metadata(self, *, filtered_count: int = 0) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "decision_id": self.decision_id,
            "path": self.path,
            "sha256": self.sha256,
            "excluded_source_ids": sorted(self.excluded_source_ids),
            "filtered_count": filtered_count,
        }
        if self.extra_path is not None:
            meta["extra_path"] = self.extra_path
            meta["extra_sha256"] = self.extra_sha256
        return meta


def _parse_dev_exclusions_file(target: Path, *, require_nonempty: bool = False) -> DevExclusions:
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise InputError(f"cannot read DEC-007 dev-exclusions file {target}: {exc}") from exc
    obj = decode_file(raw.decode("utf-8"), str(target))
    if not isinstance(obj, dict):
        raise InputError(f"{target}: expected JSON object")
    if obj.get("schema") != EXCLUSIONS_SCHEMA:
        raise InputError(
            f"{target}: unexpected schema {obj.get('schema')!r}; expected {EXCLUSIONS_SCHEMA!r}"
        )
    decision_id = obj.get("decision_id")
    if not isinstance(decision_id, str) or not decision_id.strip():
        raise InputError(f"{target}: missing decision_id")

    raw_sources = obj.get("excluded_dev_sources")
    if not isinstance(raw_sources, list):
        raise InputError(f"{target}: excluded_dev_sources must be a list")
    excluded_sources: set[str] = set()
    excluded_candidates: set[str] = set()
    for entry in raw_sources:
        if not isinstance(entry, dict):
            raise InputError(f"{target}: excluded_dev_sources entry must be object")
        sid = entry.get("source_id")
        if not isinstance(sid, str) or not sid.strip():
            raise InputError(f"{target}: excluded_dev_sources entry missing source_id")
        excluded_sources.add(sid)
        cids = entry.get("excluded_subvideo_ids")
        if not isinstance(cids, list):
            raise InputError(f"{target}: {sid}: excluded_subvideo_ids must be a list")
        for cid in cids:
            if not isinstance(cid, str) or not cid.strip():
                raise InputError(f"{target}: {sid}: invalid candidate_id in excluded_subvideo_ids")
            excluded_candidates.add(cid)

    raw_virtuals = obj.get("isolated_virtual_videos")
    if not isinstance(raw_virtuals, list):
        raise InputError(f"{target}: isolated_virtual_videos must be a list")
    isolated_virtuals: set[str] = set()
    for entry in raw_virtuals:
        if not isinstance(entry, dict):
            raise InputError(f"{target}: isolated_virtual_videos entry must be object")
        vid = entry.get("virtual_video_id")
        if not isinstance(vid, str) or not vid.strip():
            raise InputError(f"{target}: isolated_virtual_videos entry missing virtual_video_id")
        isolated_virtuals.add(vid)

    if require_nonempty and (not excluded_sources or not excluded_candidates or not isolated_virtuals):
        raise InputError(f"{target}: official DEC-007 exclusions file cannot be empty")

    try:
        display_path = str(target.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        display_path = str(target)

    return DevExclusions(
        path=display_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        decision_id=decision_id,
        excluded_source_ids=frozenset(excluded_sources),
        excluded_candidate_ids=frozenset(excluded_candidates),
        isolated_virtual_ids=frozenset(isolated_virtuals),
    )


def load_dev_exclusions(path: Path | str | None = None) -> DevExclusions:
    """Load and validate ``data/splits/dev-exclusions.json`` fail-closed.

    A custom ``path`` can only *extend* the official DEC-007 exclusions (union),
    never drop or weaken them; bypassing DEC-007 requires explicit ``--allow-excluded``.
    """
    official = _parse_dev_exclusions_file(DEFAULT_EXCLUSIONS_PATH, require_nonempty=True)
    if path is None:
        return official
    target = Path(path)
    if target.resolve() == DEFAULT_EXCLUSIONS_PATH.resolve():
        return official
    extra = _parse_dev_exclusions_file(target, require_nonempty=False)
    return DevExclusions(
        path=official.path,
        sha256=official.sha256,
        decision_id=official.decision_id,
        excluded_source_ids=official.excluded_source_ids | extra.excluded_source_ids,
        excluded_candidate_ids=official.excluded_candidate_ids | extra.excluded_candidate_ids,
        isolated_virtual_ids=official.isolated_virtual_ids | extra.isolated_virtual_ids,
        extra_path=extra.path,
        extra_sha256=extra.sha256,
    )


def load_candidate_selection(path: Path | str) -> CandidateSelection:
    """Load candidate IDs and frozen-subset manifest digest binding."""
    target = Path(path)
    obj = decode_file(target.read_text(encoding="utf-8"), str(target))
    expected_manifest_sha256: str | None = None
    subset_id: str | None = None
    manifest_path: str | None = None
    source_type: str | None = None
    if isinstance(obj, list):
        ids = obj
    elif isinstance(obj, dict) and obj.get("schema") == EVAL_SUBSET_SCHEMA:
        ids = obj.get("candidate_ids")
        if not isinstance(ids, list):
            raise InputError(f"{target}: frozen eval subset missing candidate_ids array")
        inputs = obj.get("inputs")
        manifest_sha = inputs.get("manifest_sha256") if isinstance(inputs, dict) else None
        if not isinstance(manifest_sha, str) or not SHA256_RE.fullmatch(manifest_sha):
            raise InputError(
                f"{target}: frozen eval subset missing valid inputs.manifest_sha256"
            )
        expected_manifest_sha256 = manifest_sha
        raw_sid = obj.get("subset_id")
        subset_id = raw_sid if isinstance(raw_sid, str) and raw_sid.strip() else None
        raw_mpath = inputs.get("manifest_path") if isinstance(inputs, dict) else None
        manifest_path = raw_mpath if isinstance(raw_mpath, str) and raw_mpath.strip() else None
        raw_stype = obj.get("source_type")
        source_type = raw_stype if isinstance(raw_stype, str) and raw_stype.strip() else None
    else:
        raise InputError(
            f"{target}: candidate IDs must be a JSON array or {EVAL_SUBSET_SCHEMA!r} object"
        )
    if not ids or any(not isinstance(cid, str) or not cid.strip() for cid in ids):
        raise InputError(f"{target}: candidate IDs must be a nonempty array of strings")
    if expected_manifest_sha256 is not None:
        virtual_ids = [cid.startswith("veval_") for cid in ids]
        if source_type == "virtual" or any(virtual_ids) or subset_id == VIRTUAL_SUBSET:
            if (source_type != "virtual" or not all(virtual_ids) or subset_id != VIRTUAL_SUBSET
                    or manifest_path != VIRTUAL_MANIFEST or len(ids) != len(set(ids))):
                raise InputError("virtual frozen subset identity or membership mismatch")
            for key in ("review_ids", "input_ids", "full_labels_sha256", "input_fields_sha256"):
                values = obj.get(key)
                if (not isinstance(values, dict) or set(values) != set(ids)
                        or not all(isinstance(v, str) and v for v in values.values())):
                    raise InputError(f"virtual frozen subset requires complete {key}")
            from .score import validate_pairs
            validate_pairs(obj.get("eval_pairs"), {cid: {"source_type": "virtual"} for cid in ids})
            return CandidateSelection(ids, expected_manifest_sha256, subset_id, manifest_path, source_type,
                                      obj["eval_pairs"], obj["review_ids"], obj["input_ids"],
                                      obj["full_labels_sha256"], obj["input_fields_sha256"])
    if subset_id in V1_PINNED_MEMBERS:
        pin = V1_PINNED_MEMBERS[subset_id]
        if expected_manifest_sha256 != V1_PINNED_INPUTS["manifest_sha256"]:
            raise InputError(
                f"{target}: frozen subset {subset_id!r} manifest_sha256 mismatch "
                f"(expected {V1_PINNED_INPUTS['manifest_sha256']}, got {expected_manifest_sha256!r})"
            )
        if len(ids) != pin["candidate_count"] or candidate_ids_sha256(ids) != pin["candidate_ids_sha256"]:
            raise InputError(
                f"{target}: frozen subset {subset_id!r} member fingerprint mismatch "
                f"(expected count={pin['candidate_count']} sha256={pin['candidate_ids_sha256']}, "
                f"got count={len(ids)} sha256={candidate_ids_sha256(ids)})"
            )
    return CandidateSelection(
        candidate_ids=ids,
        expected_manifest_sha256=expected_manifest_sha256,
        subset_id=subset_id,
        manifest_path=manifest_path,
        source_type=source_type,
    )


def verify_frozen_subset_samples(
    subset_id: str | None,
    samples: Iterable[dict[str, Any]],
    *,
    context: str = "selection",
    repo_root: Path | None = None,
) -> CandidateSelection | None:
    """Single canonical validator for official frozen v1 subsets across build_manifest/infer/score.

    Checks exact pinned member set, source-manifest SHA-256, and per-sample
    ``manifest_sha256``, ``clip_sha256``, ``source_id``, and ``source_type``.
    """
    repo_root = REPO_ROOT if repo_root is None else repo_root
    if subset_id == VIRTUAL_SUBSET:
        selection = load_candidate_selection(repo_root / "data/eval-subsets" / (VIRTUAL_SUBSET + ".json"))
        samples = list(samples)
        if selection.subset_id != VIRTUAL_SUBSET or sorted(row["candidate_id"] for row in samples) != sorted(selection.candidate_ids):
            raise InputError(f"{context}: virtual frozen members differ")
        selection.assert_samples_match_source_manifest(samples, context=context, repo_root=repo_root)
        if any(row.get("review_id") != selection.review_ids[row["candidate_id"]] for row in samples):
            raise InputError(f"{context}: virtual frozen review revisions differ")
        return selection
    if subset_id not in V1_PINNED_MEMBERS:
        return
    sample_list = list(samples)
    pin = V1_PINNED_MEMBERS[subset_id]
    cids = sorted(
        s["candidate_id"]
        for s in sample_list
        if isinstance(s, dict) and isinstance(s.get("candidate_id"), str)
    )
    if len(sample_list) != pin["candidate_count"] or len(cids) != pin["candidate_count"] or candidate_ids_sha256(cids) != pin["candidate_ids_sha256"]:
        raise InputError(
            f"{context}: manifest samples do not match frozen subset {subset_id!r} "
            f"(expected count={pin['candidate_count']} sha256={pin['candidate_ids_sha256']}, "
            f"got count={len(sample_list)} sha256={candidate_ids_sha256(cids)})"
        )
    CandidateSelection(
        candidate_ids=cids,
        expected_manifest_sha256=V1_PINNED_INPUTS["manifest_sha256"],
        subset_id=subset_id,
        manifest_path="data/sub_video/manifest.json",
        source_type="real",
    ).assert_samples_match_source_manifest(sample_list, context=context, repo_root=repo_root)


def load_candidate_ids_input(path: Path | str) -> list[str]:
    """Load candidate IDs from either a JSON array or a frozen eval-subset JSON file."""
    return load_candidate_selection(path).candidate_ids
