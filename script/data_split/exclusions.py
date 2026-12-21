"""Shared DEC-007 exclusion guard for real development sources and virtual eval IDs.

Loads ``data/splits/dev-exclusions.json`` (schema ``tensile-dev-exclusions/1``) and
prevents excluded dev sources (``video_0006``, ``video_0079``), their 20 derived
sub-videos, and the 15 isolated virtual videos from entering training or evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

EXCLUSIONS_SCHEMA = "tensile-dev-exclusions/1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUSIONS_PATH = REPO_ROOT / "data" / "splits" / "dev-exclusions.json"


def _decode_json_object(text: str, label: str, error_cls: type[Exception] = ValueError) -> Any:
    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise error_cls(f"{label}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates)
    except error_cls:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise error_cls(f"{label}: invalid JSON ({exc})") from exc


FORBIDDEN_TRAINING_ID_PREFIXES: tuple[str, ...] = ("veval_", "t1b_", "vval_", "vtest_")


def assert_training_ids_allowed(*identifiers: Any, error_cls: type[Exception] = ValueError) -> None:
    """Virtual eval/test and Track 1B diagnostic namespaces are permanently held out of training."""
    for value in identifiers:
        if isinstance(value, str) and value.startswith(FORBIDDEN_TRAINING_ID_PREFIXES):
            raise error_cls(f"virtual eval ID permanently forbidden in training: {value}")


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
    error_cls: type[Exception] = ValueError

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

    def _extract_source_id(self, row: dict[str, Any]) -> str | None:
        sid = row.get("source_id")
        svid = row.get("source_video_id")
        if (
            isinstance(sid, str)
            and sid.strip()
            and isinstance(svid, str)
            and svid.strip()
            and sid != svid
        ):
            raise self.error_cls(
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
        """Raise ``error_cls`` if any item violates DEC-007 exclusions."""
        violations = self.find_violations(items)
        if not violations:
            return
        preview = ", ".join(
            f"{v['candidate_id'] or v['source_id']}({';'.join(v['reasons'])})"
            for v in violations[:10]
        )
        suffix = f" ... (+{len(violations) - 10} more)" if len(violations) > 10 else ""
        source_hint = self.path or "data/splits/dev-exclusions.json"
        raise self.error_cls(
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


def _parse_dev_exclusions_file(
    target: Path,
    *,
    require_nonempty: bool = False,
    error_cls: type[Exception] = ValueError,
    repo_root: Path = REPO_ROOT,
) -> DevExclusions:
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise error_cls(f"cannot read DEC-007 dev-exclusions file {target}: {exc}") from exc
    obj = _decode_json_object(raw.decode("utf-8"), str(target), error_cls=error_cls)
    if not isinstance(obj, dict):
        raise error_cls(f"{target}: expected JSON object")
    if obj.get("schema") != EXCLUSIONS_SCHEMA:
        raise error_cls(
            f"{target}: unexpected schema {obj.get('schema')!r}; expected {EXCLUSIONS_SCHEMA!r}"
        )
    decision_id = obj.get("decision_id")
    if not isinstance(decision_id, str) or not decision_id.strip():
        raise error_cls(f"{target}: missing decision_id")

    raw_sources = obj.get("excluded_dev_sources")
    if not isinstance(raw_sources, list):
        raise error_cls(f"{target}: excluded_dev_sources must be a list")
    excluded_sources: set[str] = set()
    excluded_candidates: set[str] = set()
    for entry in raw_sources:
        if not isinstance(entry, dict):
            raise error_cls(f"{target}: excluded_dev_sources entry must be object")
        sid = entry.get("source_id")
        if not isinstance(sid, str) or not sid.strip():
            raise error_cls(f"{target}: excluded_dev_sources entry missing source_id")
        excluded_sources.add(sid)
        cids = entry.get("excluded_subvideo_ids")
        if not isinstance(cids, list):
            raise error_cls(f"{target}: {sid}: excluded_subvideo_ids must be a list")
        for cid in cids:
            if not isinstance(cid, str) or not cid.strip():
                raise error_cls(f"{target}: {sid}: invalid candidate_id in excluded_subvideo_ids")
            excluded_candidates.add(cid)

    raw_virtuals = obj.get("isolated_virtual_videos")
    if not isinstance(raw_virtuals, list):
        raise error_cls(f"{target}: isolated_virtual_videos must be a list")
    isolated_virtuals: set[str] = set()
    for entry in raw_virtuals:
        if not isinstance(entry, dict):
            raise error_cls(f"{target}: isolated_virtual_videos entry must be object")
        vid = entry.get("virtual_video_id")
        if not isinstance(vid, str) or not vid.strip():
            raise error_cls(f"{target}: isolated_virtual_videos entry missing virtual_video_id")
        isolated_virtuals.add(vid)

    if require_nonempty and (not excluded_sources or not excluded_candidates or not isolated_virtuals):
        raise error_cls(f"{target}: official DEC-007 exclusions file cannot be empty")

    try:
        display_path = str(target.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        display_path = str(target)

    return DevExclusions(
        path=display_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        decision_id=decision_id,
        excluded_source_ids=frozenset(excluded_sources),
        excluded_candidate_ids=frozenset(excluded_candidates),
        isolated_virtual_ids=frozenset(isolated_virtuals),
        error_cls=error_cls,
    )


def load_dev_exclusions(
    path: Path | str | None = None,
    *,
    default_path: Path = DEFAULT_EXCLUSIONS_PATH,
    error_cls: type[Exception] = ValueError,
    repo_root: Path = REPO_ROOT,
) -> DevExclusions:
    """Load and validate ``data/splits/dev-exclusions.json`` fail-closed.

    A custom ``path`` can only *extend* the official DEC-007 exclusions (union),
    never drop or weaken them.
    """
    official = _parse_dev_exclusions_file(
        default_path, require_nonempty=True, error_cls=error_cls, repo_root=repo_root
    )
    if path is None:
        return official
    target = Path(path)
    if target.resolve() == default_path.resolve():
        return official
    extra = _parse_dev_exclusions_file(
        target, require_nonempty=False, error_cls=error_cls, repo_root=repo_root
    )
    return DevExclusions(
        path=official.path,
        sha256=official.sha256,
        decision_id=official.decision_id,
        excluded_source_ids=official.excluded_source_ids | extra.excluded_source_ids,
        excluded_candidate_ids=official.excluded_candidate_ids | extra.excluded_candidate_ids,
        isolated_virtual_ids=official.isolated_virtual_ids | extra.isolated_virtual_ids,
        extra_path=extra.path,
        extra_sha256=extra.sha256,
        error_cls=error_cls,
    )
