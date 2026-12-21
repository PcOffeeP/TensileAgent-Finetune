"""Strictly read-only B3 stratified coverage dashboard, stratified ``pre`` review queue
recommender, and anti-drift re-check CLI.

Authoritative invariants:
- Reuses ``ReviewApp`` and ``ReviewApp.matches`` from ``script/five_label/subvideo_review/server.py``
  so revision/subject/manifest/clip/label_rules/split identity hashes are never bypassed;
  historical or mismatched revisions are counted separately and never leak into active counts.
- Loads ``data/splits/dev-exclusions.json`` via ``script.five_label.five_label_eval.exclusions.load_dev_exclusions``
  so DEC-007 excluded sources (``video_0006``, ``video_0079``) and their sub-videos are strictly
  separated from clean counts and never double-counted.
- Loads ``data/splits/three-fold/fold_{k}_{train,val}.json`` (via ``ReviewApp``) and
  ``data/eval-subsets/eval-test-v1.json`` so sealed ``test`` / ``eval-test-v1`` clips are
  strictly isolated from dev coverage and ``recommend-pre``.
- Reuses ``script.five_label.five_label_eval.frames.size_bucket`` (``w_le_200``, ``w_200_400``, ``w_gt_400``)
  and ``script.five_label.five_label_eval.score`` canonical 5-category 11-leaf fields (``FIELDS``,
  ``flatten``, ``allowed``).
- Enforces ``docs/eval/eval-subset.md`` §3 low-source ratio suppression (``sources < 3`` or
  ``clips == 0`` -> ``null`` ratio in JSON, no percentage/ratio in Markdown; counts & cases only).
- Strictly read-only on ``data/`` with fail-closed output guards refusing symlinks, writes
  inside ``data/``, or overwriting any loaded input file.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import stat
import sys
from typing import Any

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.exclusions import (
    DevExclusions,
    load_candidate_selection,
    load_dev_exclusions,
)
from script.five_label.five_label_eval.frames import SIZE_BUCKET_SOURCE, size_bucket
from script.five_label.five_label_eval.score import FIELDS, MULTIS, SINGLES, allowed, decode_file, flatten
from script.five_label.subvideo_review.errors import ReviewError
from script.five_label.subvideo_review.server import ReviewApp, STORE_SCHEMA, canonical, digest

REPO_ROOT = Path(__file__).resolve().parents[3]
COVERAGE_SCHEMA = "subvideo-b3-coverage-report/1"
RECOMMEND_PRE_SCHEMA = "subvideo-b3-recommend-pre/1"
DRIFT_SAMPLE_SCHEMA = "subvideo-drift-sample/1"
DRIFT_DIFF_SCHEMA = "subvideo-drift-diff/1"

WIDTH_BANDS = ("w_le_200", "w_200_400", "w_gt_400")
WIDTH_BAND_RANGES = {
    "w_le_200": "宽 ≤ 200",
    "w_200_400": "200 < 宽 < 400",
    "w_gt_400": "宽 ≥ 400",
}
CANONICAL_ROLES = ("pre", "fracture", "post", "coverage", "no_fracture", "unclamped")
REVIEW_STATUSES = ("confirmed", "unreviewed", "draft", "question", "returned")
SMALL_SAMPLE_MIN_SOURCES = 3
SMALL_SAMPLE_REASON = "来源数 < 3 或片段数为 0，按 eval-subset.md §3 只报计数与个案、不报比例"
CROSS_BAND_POOLING_REASON = "按 eval-subset.md §3 禁止跨画幅档合并计算一致率；总览仅报计数，一致率仅在来源数 ≥ 3 的单个画幅档内报告"
DEFAULT_SEED = 20261201
DEFAULT_DRIFT_COUNT = 24
_OS_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})
_PRE_INDEX_RE = re.compile(r"_pre_(\d+)$")
_TRAILING_INT_RE = re.compile(r"_(\d+)$")


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    source_id: str
    source_type: str
    scope: str
    folds: dict[str, str]
    role: str
    width: int
    height: int | None
    width_band: str
    clip_sha256: str
    manifest_sha256: str
    review_subject_sha256: str
    sequence: int | None
    start_frame: int | None
    end_frame: int | None
    start_time: float | None
    end_time: float | None
    duration: float | None
    is_dec007_excluded: bool
    is_test: bool
    review_status: str
    latest_revision: dict[str, Any] | None
    matched_revision_count: int
    isolated_revision_count: int
    flat_labels: dict[str, str] | None


@dataclass(frozen=True)
class SnapshotContext:
    app: ReviewApp
    exclusions: DevExclusions
    exclusions_path: Path | None
    eval_test_path: Path | None
    eval_test_candidate_ids: frozenset[str]
    eval_test_source_ids: frozenset[str]
    reviews_sha256: str | None
    reviews_latest_created_at: str | None
    total_revisions: int
    active_matching_revisions: int
    historical_or_mismatched_revisions: int
    revisions: tuple[dict[str, Any], ...]
    records: dict[str, CandidateRecord]
    protected_inputs: frozenset[Path]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_role(raw_item: dict[str, Any]) -> str:
    role = raw_item.get("role")
    if isinstance(role, str) and role.strip():
        return role.strip()
    window_role = raw_item.get("window_role")
    if isinstance(window_role, str) and window_role.strip():
        mapping = {
            "pre_event": "pre",
            "fracture_event": "fracture",
            "post_event": "post",
            "coverage": "coverage",
            "no_fracture": "no_fracture",
            "unclamped": "unclamped",
        }
        return mapping.get(window_role.strip(), window_role.strip())
    raise InputError(f"candidate {raw_item.get('candidate_id')!r} missing valid role / window_role")


def _extract_media_dimensions(raw_item: dict[str, Any]) -> tuple[int, int | None]:
    cid = raw_item.get("candidate_id")
    output = raw_item.get("output")
    media = output.get("media") if isinstance(output, dict) else None
    if not isinstance(media, dict):
        raise InputError(f"candidate {cid!r} missing output.media dimensions")
    width = media.get("width")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise InputError(f"candidate {cid!r} missing positive integer output.media.width (got {width!r})")
    height = media.get("height")
    norm_height = height if isinstance(height, int) and not isinstance(height, bool) and height > 0 else None
    return width, norm_height


def _validate_confirmed_labels(labels: Any, *, context: str) -> dict[str, str]:
    if not isinstance(labels, dict):
        raise InputError(f"{context}: labels must be a JSON object")
    expected_top = set(SINGLES) | set(MULTIS)
    extra_top = set(labels) - expected_top
    if extra_top:
        raise InputError(f"{context}: unexpected top-level label keys {sorted(extra_top)}")
    for group, expected_items in MULTIS.items():
        if group in labels:
            if not isinstance(labels[group], dict):
                raise InputError(f"{context}: {group} must be an object")
            extra_sub = set(labels[group]) - set(expected_items)
            if extra_sub:
                raise InputError(f"{context}: unexpected keys in {group}: {sorted(extra_sub)}")
    flat = flatten(labels)
    out: dict[str, str] = {}
    for field in FIELDS:
        val = flat.get(field)
        if not isinstance(val, str) or val not in allowed(field):
            raise InputError(f"{context}: invalid or missing value for {field!r}: {val!r}")
        out[field] = val
    return out


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InputError(f"{name} must be a positive integer, got {value!r}")
    return value


def _parse_review_store_bytes(raw: bytes) -> tuple[list[dict[str, Any]], str]:
    """Validate and parse a ``reviews.json`` byte snapshot with exact ``ReviewApp.read_store`` rules."""
    sha = hashlib.sha256(raw).hexdigest()
    try:
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict) or value.get("schema") != STORE_SCHEMA or not isinstance(value.get("revisions"), list):
            raise ValueError("schema mismatch")
        revisions = value["revisions"]
        ids: set[str] = set()
        for row in revisions:
            if not isinstance(row, dict):
                raise ValueError("revision row must be object")
            recorded = row.get("revision_sha256")
            if (
                not recorded
                or recorded != digest(canonical({k: v for k, v in row.items() if k != "revision_sha256"}))
                or row.get("review_id") in ids
            ):
                raise ValueError("revision integrity mismatch")
            ids.add(row["review_id"])
        return revisions, sha
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeDecodeError) as error:
        raise ReviewError("审核记录格式或修订完整性异常；拒绝覆盖", 409) from error


def _read_review_store_snapshot(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Single-read atomic snapshot of ``reviews.json`` returning ``(revisions, sha256)``."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return [], None
    return _parse_review_store_bytes(raw)


def _raw_anchored_path(path: Path) -> Path:
    """Reject ``..`` traversal components and anchor relative paths onto CWD without collapsing links."""
    raw = Path(path)
    if ".." in raw.parts:
        raise InputError(f"refusing output path containing '..' component: {path}")
    if raw.is_absolute():
        return raw
    cwd = Path.cwd()
    if ".." in cwd.parts:
        raise InputError(f"refusing working directory containing '..' component: {cwd}")
    return cwd.joinpath(*raw.parts)


def _check_no_symlink_components(path: Path) -> Path:
    """Walk every raw component (never collapsing ``..``) and refuse symlinks on target or ancestors."""
    anchored = _raw_anchored_path(path)
    current = Path(anchored.anchor)
    for part in anchored.parts[1:]:
        if part in ("", "."):
            continue
        current = current / part
        if str(current) in _OS_ROOT_SYMLINKS:
            continue
        if current.is_symlink():
            raise InputError(f"refusing symlink path or ancestor: {current}")
    return anchored


def _resolve_without_creating(path: Path) -> Path:
    anchored = _check_no_symlink_components(path)
    existing = anchored
    tail: list[str] = []
    while not existing.exists() and existing != existing.parent:
        tail.append(existing.name)
        existing = existing.parent
    resolved = existing.resolve()
    for part in reversed(tail):
        resolved = resolved / part
    return resolved


def _assert_not_in_data_dir(path: Path, *, project_root: Path) -> Path:
    resolved = _resolve_without_creating(path)
    for base in (project_root.resolve(), REPO_ROOT.resolve()):
        data_dir = base / "data"
        if resolved == data_dir or resolved.is_relative_to(data_dir):
            raise InputError(f"refusing to write inside protected data/ directory: {path}")
    return resolved


def _protected_inodes(protected_inputs: frozenset[Path]) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for inp in protected_inputs:
        try:
            st = inp.stat()
        except OSError:
            continue
        inodes.add((st.st_dev, st.st_ino))
    return inodes


def _assert_safe_output_path(
    path: Path,
    *,
    project_root: Path,
    protected_inputs: frozenset[Path],
    protected_inode_set: set[tuple[int, int]] | None = None,
) -> Path:
    _check_no_symlink_components(path)
    resolved = _assert_not_in_data_dir(path, project_root=project_root)
    if resolved in protected_inputs:
        raise InputError(f"refusing to overwrite loaded input file: {path}")
    if path.exists() and path.is_dir():
        raise InputError(f"output path is an existing directory: {path}")
    try:
        lst = path.lstat()
    except FileNotFoundError:
        lst = None
    if lst is not None:
        if not stat.S_ISREG(lst.st_mode):
            raise InputError(f"output path exists and is not a regular file: {path}")
        inodes = protected_inode_set if protected_inode_set is not None else _protected_inodes(protected_inputs)
        if (lst.st_dev, lst.st_ino) in inodes:
            raise InputError(f"refusing to write output sharing inode (hard link) with protected input: {path}")
    return resolved


def _data_dir_inodes(project_root: Path) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for base in (project_root.resolve(), REPO_ROOT.resolve()):
        data_dir = base / "data"
        try:
            st = data_dir.stat()
        except OSError:
            continue
        inodes.add((st.st_dev, st.st_ino))
    return inodes


def _normalize_os_root_prefix(anchored: Path) -> Path:
    """Translate only OS-level root symlinks (e.g. macOS /var -> /private/var) so all walks use O_NOFOLLOW."""
    parts = anchored.parts
    if len(parts) >= 2:
        top = Path(parts[0]) / parts[1]
        if str(top) in _OS_ROOT_SYMLINKS and top.is_symlink():
            return Path(os.path.realpath(str(top))).joinpath(*parts[2:])
    return anchored


def _open_verified_dir_fd(
    directory: Path,
    *,
    project_root: Path,
    create: bool,
) -> int:
    """Walk component-by-component from ``/`` with ``O_NOFOLLOW``, checking ``data/`` inodes at every hop."""
    anchored = _normalize_os_root_prefix(_raw_anchored_path(directory))
    data_inodes = _data_dir_inodes(project_root)
    cur_fd = os.open(anchored.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        st_root = os.fstat(cur_fd)
        if (st_root.st_dev, st_root.st_ino) in data_inodes:
            raise InputError(f"refusing to write inside protected data/ directory: {directory}")
        for part in anchored.parts[1:]:
            if part in ("", "."):
                continue
            if part == "..":
                raise InputError(f"refusing output path containing '..' component: {directory}")
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
            except FileNotFoundError as exc:
                if not create:
                    raise InputError(f"output directory does not exist: {directory}") from exc
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                except OSError as mk_exc:
                    raise InputError(f"cannot safely create directory {directory}: {mk_exc}") from mk_exc
                try:
                    next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
                except OSError as open_exc:
                    raise InputError(f"refusing symlink or non-directory component while creating {directory}: {open_exc}") from open_exc
            except OSError as exc:
                raise InputError(f"refusing symlink or inaccessible directory component in {directory}: {exc}") from exc
            os.close(cur_fd)
            cur_fd = next_fd
            st = os.fstat(cur_fd)
            if (st.st_dev, st.st_ino) in data_inodes:
                raise InputError(f"refusing to write inside protected data/ directory: {directory}")
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _safe_mkdir(directory: Path, *, project_root: Path) -> Path:
    _check_no_symlink_components(directory)
    resolved = _assert_not_in_data_dir(directory, project_root=project_root)
    dir_fd = _open_verified_dir_fd(directory, project_root=project_root, create=True)
    os.close(dir_fd)
    return resolved


def safe_write_text(
    path: Path | str,
    content: str,
    *,
    project_root: Path,
    protected_inputs: frozenset[Path],
    overwrite: bool = False,
) -> Path:
    target = Path(path)
    inodes = _protected_inodes(protected_inputs)
    _assert_safe_output_path(
        target,
        project_root=project_root,
        protected_inputs=protected_inputs,
        protected_inode_set=inodes,
    )
    resolved_target = _assert_not_in_data_dir(target, project_root=project_root)
    if not target.name or target.name in (".", ".."):
        raise InputError(f"refusing ambiguous output path: {target}")

    dir_fd = _open_verified_dir_fd(target.parent, project_root=project_root, create=True)
    try:
        try:
            existing_st = os.lstat(target.name, dir_fd=dir_fd)
        except FileNotFoundError:
            existing_st = None
        if existing_st is not None:
            if not stat.S_ISREG(existing_st.st_mode):
                raise InputError(f"output path exists and is not a regular file: {target}")
            if (existing_st.st_dev, existing_st.st_ino) in inodes:
                raise InputError(f"refusing to write output sharing inode (hard link) with protected input: {target}")
            if not overwrite:
                raise InputError(f"output file already exists (pass --overwrite to replace): {target}")

        if not overwrite:
            try:
                fd = os.open(
                    target.name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o644,
                    dir_fd=dir_fd,
                )
            except FileExistsError as exc:
                raise InputError(f"output file already exists (pass --overwrite to replace): {target}") from exc
            except OSError as exc:
                raise InputError(f"cannot safely open output file {target}: {exc}") from exc
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise InputError(f"output path is not a regular file: {target}")
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    fd = -1
                    stream.write(content)
            finally:
                if fd >= 0:
                    os.close(fd)
            return resolved_target

        # Overwrite via private temp file (0600 throughout write+fsync) + atomic os.replace inside verified dir_fd.
        # Final mode is capped by the intersection of existing permissions and current umask policy
        # (never widens 0600 under umask 022, and tightens 0644 -> 0600 under umask 077).
        tmp_name = f".{target.name}.tmp-{secrets.token_hex(8)}"
        tmp_created = False
        fd = -1
        try:
            fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=dir_fd,
            )
            tmp_created = True
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                fd = -1
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
                cur_umask = os.umask(0o077)
                os.umask(cur_umask)
                allowed_by_umask = 0o644 & ~cur_umask
                final_mode = (
                    stat.S_IMODE(existing_st.st_mode) & allowed_by_umask
                    if existing_st is not None
                    else allowed_by_umask
                )
                if final_mode != 0o600:
                    os.fchmod(stream.fileno(), final_mode)
            os.replace(tmp_name, target.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            tmp_created = False
        except OSError as exc:
            raise InputError(f"cannot safely write output file {target}: {exc}") from exc
        finally:
            if fd >= 0:
                os.close(fd)
            if tmp_created:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
    finally:
        os.close(dir_fd)
    return resolved_target


def _load_eval_test_isolation(
    project_root: Path,
    eval_test_path: Path | str | None,
) -> tuple[Path | None, frozenset[str], frozenset[str], str | None]:
    if eval_test_path is not None:
        target = Path(eval_test_path)
        if not target.is_file():
            raise InputError(f"eval-test subset file not found: {target}")
    else:
        default_path = project_root / "data/eval-subsets/eval-test-v1.json"
        if not default_path.is_file():
            return None, frozenset(), frozenset(), None
        target = default_path
    selection = load_candidate_selection(target)
    raw = decode_file(target.read_text(encoding="utf-8"), str(target))
    raw_sources = raw.get("source_ids") if isinstance(raw, dict) else None
    source_ids: set[str] = set()
    if isinstance(raw_sources, list):
        for sid in raw_sources:
            if isinstance(sid, str) and sid.strip():
                source_ids.add(sid.strip())
    return target.resolve(), frozenset(selection.candidate_ids), frozenset(source_ids), selection.expected_manifest_sha256


def load_snapshot(
    project_root: Path | str = REPO_ROOT,
    *,
    manifest_path: Path | str | None = None,
    reviews_path: Path | str | None = None,
    exclusions_path: Path | str | None = None,
    eval_test_path: Path | str | None = None,
) -> SnapshotContext:
    """Load and verify all read-only inputs using ``ReviewApp`` & ``exclusions.py``."""
    root = Path(project_root).resolve(strict=True)
    resolved_manifest: Path | None = None
    if manifest_path is not None:
        mpath = Path(manifest_path)
        if not mpath.is_file():
            raise InputError(f"manifest file not found: {mpath}")
        resolved_manifest = mpath.resolve()

    resolved_reviews: Path | None = None
    if reviews_path is not None:
        rpath = Path(reviews_path)
        if not rpath.is_file():
            raise InputError(f"reviews file not found: {rpath}")
        resolved_reviews = rpath.resolve()

    app = ReviewApp(root, manifest=resolved_manifest, records=resolved_reviews)
    app.assert_manifest()
    revisions, reviews_sha = _read_review_store_snapshot(app.records_path)

    if exclusions_path is not None:
        epath = Path(exclusions_path)
        if not epath.is_file():
            raise InputError(f"dev-exclusions file not found: {epath}")
        exclusions = load_dev_exclusions(epath)
        resolved_exclusions: Path | None = epath.resolve()
    else:
        default_excl = root / "data/splits/dev-exclusions.json"
        if default_excl.is_file():
            exclusions = load_dev_exclusions(default_excl)
            resolved_exclusions = default_excl.resolve()
        else:
            exclusions = load_dev_exclusions(None)
            resolved_exclusions = None

    et_path, et_cids, et_sources, et_manifest_sha = _load_eval_test_isolation(root, eval_test_path)
    if et_path is not None and et_manifest_sha is not None and et_manifest_sha == app.manifest_sha256:
        leaked_sources = et_sources & app.development_ids
        if leaked_sources:
            raise InputError(f"eval-test-v1 source(s) leaked into development splits: {sorted(leaked_sources)}")

    raw_by_cid: dict[str, dict[str, Any]] = {}
    for item in app.manifest.get("candidates", []):
        if isinstance(item, dict) and isinstance(item.get("candidate_id"), str):
            raw_by_cid[item["candidate_id"]] = item

    matched_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    isolated_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    active_matching_revisions = 0
    historical_or_mismatched_revisions = 0
    latest_created_at: str | None = None

    for row in revisions:
        cid = row.get("candidate_id")
        cand = app.candidates.get(cid) if isinstance(cid, str) else None
        if cand is not None and ReviewApp.matches(row, cand) and row.get("manifest_sha256") == app.manifest_sha256:
            matched_by_cid[cid].append(row)
            active_matching_revisions += 1
            created_at = row.get("created_at")
            if isinstance(created_at, str) and created_at.strip():
                if latest_created_at is None or created_at > latest_created_at:
                    latest_created_at = created_at
        else:
            if isinstance(cid, str):
                isolated_by_cid[cid].append(row)
            historical_or_mismatched_revisions += 1

    records: dict[str, CandidateRecord] = {}
    for cid, cand in app.candidates.items():
        raw_item = raw_by_cid.get(cid)
        if raw_item is None:
            raise InputError(f"candidate {cid!r} missing raw manifest entry")
        role = _normalize_role(raw_item)
        width, height = _extract_media_dimensions(raw_item)
        wb = size_bucket(width)
        source_id = cand["source_id"]
        source_type = cand["source_type"]
        scope = cand["scope"]
        is_excluded = exclusions.is_excluded(
            candidate_id=cid,
            source_id=source_id,
            source_type=source_type,
        )
        in_eval_test = (cid in et_cids) or (source_id in et_sources)
        if scope == "development" and in_eval_test:
            raise InputError(f"development candidate {cid!r} ({source_id}) collides with sealed eval-test subset")
        is_test = (scope == "test") or (source_id in app.test_ids) or in_eval_test

        history = matched_by_cid.get(cid, [])
        latest = history[-1] if history else None
        status = latest["review_status"] if latest is not None else "unreviewed"
        if status not in REVIEW_STATUSES:
            raise InputError(f"candidate {cid!r} has unsupported review_status {status!r}")
        flat_labels = (
            _validate_confirmed_labels(latest.get("labels"), context=f"confirmed review {cid}")
            if status == "confirmed" and latest is not None
            else None
        )
        seq = raw_item.get("sequence")
        seq_val = seq if isinstance(seq, int) and not isinstance(seq, bool) else None
        sf = raw_item.get("start_frame")
        ef = raw_item.get("end_frame")
        st = raw_item.get("start_time")
        et = raw_item.get("end_time")
        dur = raw_item.get("duration")

        records[cid] = CandidateRecord(
            candidate_id=cid,
            source_id=source_id,
            source_type=source_type,
            scope=scope,
            folds=dict(cand["folds"]),
            role=role,
            width=width,
            height=height,
            width_band=wb,
            clip_sha256=cand["clip_sha256"],
            manifest_sha256=cand["manifest_sha256"],
            review_subject_sha256=cand["review_subject_sha256"],
            sequence=seq_val,
            start_frame=sf if isinstance(sf, int) and not isinstance(sf, bool) else None,
            end_frame=ef if isinstance(ef, int) and not isinstance(ef, bool) else None,
            start_time=float(st) if isinstance(st, (int, float)) and not isinstance(st, bool) else None,
            end_time=float(et) if isinstance(et, (int, float)) and not isinstance(et, bool) else None,
            duration=float(dur) if isinstance(dur, (int, float)) and not isinstance(dur, bool) else None,
            is_dec007_excluded=is_excluded,
            is_test=is_test,
            review_status=status,
            latest_revision=latest,
            matched_revision_count=len(history),
            isolated_revision_count=len(isolated_by_cid.get(cid, [])),
            flat_labels=flat_labels,
        )

    protected: set[Path] = {
        app.manifest_path.resolve(),
        app.records_path.resolve(),
        (root / "data/annotation-table-full.csv").resolve(),
        (root / "data/roi/manifest.json").resolve(),
        (root / "data/subvideo-review/batches.json").resolve(),
    }
    if app.label_rules_path.exists():
        protected.add(app.label_rules_path.resolve())
    if app.audit_path.exists():
        protected.add(app.audit_path.resolve())
    for spath in app.split_snapshots:
        protected.add(spath.resolve())
    if resolved_exclusions is not None:
        protected.add(resolved_exclusions)
    if et_path is not None:
        protected.add(et_path)

    return SnapshotContext(
        app=app,
        exclusions=exclusions,
        exclusions_path=resolved_exclusions,
        eval_test_path=et_path,
        eval_test_candidate_ids=et_cids,
        eval_test_source_ids=et_sources,
        reviews_sha256=reviews_sha,
        reviews_latest_created_at=latest_created_at,
        total_revisions=len(revisions),
        active_matching_revisions=active_matching_revisions,
        historical_or_mismatched_revisions=historical_or_mismatched_revisions,
        revisions=tuple(revisions),
        records=records,
        protected_inputs=frozenset(protected),
    )


def _status_counts(items: list[CandidateRecord]) -> dict[str, int]:
    counts = Counter(r.review_status for r in items)
    return {status: counts[status] for status in REVIEW_STATUSES}


def _partition_summary(items: list[CandidateRecord]) -> dict[str, Any]:
    return {
        "total_clips": len(items),
        "total_sources": len({r.source_id for r in items}),
        "status_counts": _status_counts(items),
        "confirmed_sources": len({r.source_id for r in items if r.review_status == "confirmed"}),
    }


def _ordered_roles(items: list[CandidateRecord]) -> list[str]:
    extras = sorted({r.role for r in items if r.role not in CANONICAL_ROLES})
    return list(CANONICAL_ROLES) + extras


def _inputs_metadata(ctx: SnapshotContext) -> dict[str, Any]:
    return {
        "project_root": str(ctx.app.root),
        "manifest_path": str(ctx.app.manifest_path),
        "manifest_sha256": ctx.app.manifest_sha256,
        "reviews_path": str(ctx.app.records_path),
        "reviews_sha256": ctx.reviews_sha256,
        "reviews_latest_created_at": ctx.reviews_latest_created_at,
        "dev_exclusions": ctx.exclusions.metadata(),
        "split_identity_sha256": ctx.app.split_identity_sha256,
        "label_rules_sha256": ctx.app.label_rules_sha256,
        "eval_test_subset_path": str(ctx.eval_test_path) if ctx.eval_test_path else None,
        "eval_test_candidate_count": len(ctx.eval_test_candidate_ids),
        "size_bucket_source": SIZE_BUCKET_SOURCE,
    }


def _global_inventory(ctx: SnapshotContext) -> dict[str, Any]:
    all_recs = list(ctx.records.values())
    sealed_test = [r for r in all_recs if r.is_test]
    dec007_dev = [r for r in all_recs if not r.is_test and r.is_dec007_excluded]
    clean_dev = [r for r in all_recs if not r.is_test and not r.is_dec007_excluded]
    assert len(sealed_test) + len(dec007_dev) + len(clean_dev) == len(all_recs)
    return {
        "clean_dev": _partition_summary(clean_dev),
        "dec007_excluded_dev": {
            **_partition_summary(dec007_dev),
            "source_ids": sorted({r.source_id for r in dec007_dev}),
        },
        "sealed_test": _partition_summary(sealed_test),
        "all_manifest_active": _partition_summary(all_recs),
    }


# ---------------------------------------------------------------------------
# Subcommand 1: coverage
# ---------------------------------------------------------------------------


def build_coverage_report(
    ctx: SnapshotContext,
    *,
    fold: int | None = None,
    split: str | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    """Build stratified coverage dashboard report (strictly dev; clean vs DEC-007 separate)."""
    if scope is not None:
        if scope != "all_clean_dev":
            raise InputError(f"unsupported coverage --scope {scope!r}; expected 'all_clean_dev'")
        if fold is not None or split is not None:
            raise InputError("cannot combine --scope all_clean_dev with --fold or --split")
        scope_info = {"kind": "all_clean_dev", "fold": None, "split": None, "label": "all_clean_dev"}
        in_scope = [r for r in ctx.records.values() if not r.is_test and r.scope == "development"]
    else:
        eff_fold = 0 if fold is None else fold
        eff_split = "train" if split is None else split
        if eff_fold not in (0, 1, 2):
            raise InputError(f"fold must be 0, 1, or 2; got {eff_fold!r}")
        if eff_split not in ("train", "val", "all"):
            raise InputError(f"split must be 'train', 'val', or 'all'; got {eff_split!r}")
        scope_info = {
            "kind": "fold_split",
            "fold": eff_fold,
            "split": eff_split,
            "label": f"fold_{eff_fold}_{eff_split}",
        }
        fold_key = str(eff_fold)
        in_scope = [
            r
            for r in ctx.records.values()
            if not r.is_test
            and r.scope == "development"
            and (eff_split == "all" or r.folds.get(fold_key) == eff_split)
        ]

    clean_recs = [r for r in in_scope if not r.is_dec007_excluded]
    excluded_recs = [r for r in in_scope if r.is_dec007_excluded]

    # Overall progress (clean vs DEC-007 excluded, zero double counting)
    clean_pre = [r for r in clean_recs if r.role == "pre"]
    clean_non_pre = [r for r in clean_recs if r.role != "pre"]
    progress = {
        "clean": {
            **_partition_summary(clean_recs),
            "confirmed_pre_clips": sum(r.review_status == "confirmed" for r in clean_pre),
            "unreviewed_pre_clips": sum(r.review_status == "unreviewed" for r in clean_pre),
            "total_pre_clips": len(clean_pre),
            "confirmed_non_pre_clips": sum(r.review_status == "confirmed" for r in clean_non_pre),
            "unreviewed_non_pre_clips": sum(r.review_status == "unreviewed" for r in clean_non_pre),
            "total_non_pre_clips": len(clean_non_pre),
        },
        "dec007_excluded": {
            **_partition_summary(excluded_recs),
            "source_ids": sorted({r.source_id for r in excluded_recs}),
            "candidate_ids": sorted(r.candidate_id for r in excluded_recs),
        },
    }

    # role x width_band coverage matrix (clean only)
    roles = _ordered_roles(clean_recs)
    role_matrix: dict[str, dict[str, Any]] = {}
    for role in roles:
        role_recs = [r for r in clean_recs if r.role == role]
        by_wb: dict[str, Any] = {}
        for wb in WIDTH_BANDS:
            cell = [r for r in role_recs if r.width_band == wb]
            confirmed = [r for r in cell if r.review_status == "confirmed"]
            conf_sources = sorted({r.source_id for r in confirmed})
            tot_sources = sorted({r.source_id for r in cell})
            sc = _status_counts(cell)
            by_wb[wb] = {
                "confirmed_clips": len(confirmed),
                "confirmed_sources": len(conf_sources),
                "unreviewed_clips": sc["unreviewed"],
                "draft_clips": sc["draft"],
                "question_clips": sc["question"],
                "returned_clips": sc["returned"],
                "total_clips": len(cell),
                "total_sources": len(tot_sources),
                "sparse_warning": bool(cell) and (len(confirmed) == 0 or len(conf_sources) < SMALL_SAMPLE_MIN_SOURCES),
            }
        role_confirmed = [r for r in role_recs if r.review_status == "confirmed"]
        role_matrix[role] = {
            "by_width_band": by_wb,
            "counts_across_widths": {
                "confirmed_clips": len(role_confirmed),
                "confirmed_sources": len({r.source_id for r in role_confirmed}),
                "unreviewed_clips": sum(r.review_status == "unreviewed" for r in role_recs),
                "total_clips": len(role_recs),
                "total_sources": len({r.source_id for r in role_recs}),
            },
        }

    total_by_width_band: dict[str, Any] = {}
    for wb in WIDTH_BANDS:
        wb_recs = [r for r in clean_recs if r.width_band == wb]
        wb_conf = [r for r in wb_recs if r.review_status == "confirmed"]
        total_by_width_band[wb] = {
            "confirmed_clips": len(wb_conf),
            "confirmed_sources": len({r.source_id for r in wb_conf}),
            "unreviewed_clips": sum(r.review_status == "unreviewed" for r in wb_recs),
            "total_clips": len(wb_recs),
            "total_sources": len({r.source_id for r in wb_recs}),
        }

    # All 11 leaf fields x value x width_band distribution (clean confirmed only)
    confirmed_clean = [r for r in clean_recs if r.review_status == "confirmed"]
    field_distributions: dict[str, dict[str, Any]] = {}
    sparse_field_cells: list[dict[str, Any]] = []
    for field in FIELDS:
        values_order = list(allowed(field))
        by_value: dict[str, Any] = {}
        for val in values_order:
            by_wb = {}
            all_matching_val = [
                r for r in confirmed_clean if r.flat_labels is not None and r.flat_labels.get(field) == val
            ]
            for wb in WIDTH_BANDS:
                cell = [r for r in all_matching_val if r.width_band == wb]
                srcs = sorted({r.source_id for r in cell})
                if len(cell) == 0:
                    flag = "empty"
                elif len(srcs) < SMALL_SAMPLE_MIN_SOURCES:
                    flag = "sparse_lt3_sources"
                else:
                    flag = "ok"
                low_flag = flag != "ok"
                entry: dict[str, Any] = {
                    "confirmed_clips": len(cell),
                    "confirmed_sources": len(srcs),
                    "flag": flag,
                    "low_source_or_empty": low_flag,
                }
                if len(srcs) < SMALL_SAMPLE_MIN_SOURCES:
                    entry["source_ids"] = srcs
                by_wb[wb] = entry
                if low_flag:
                    sparse_field_cells.append(
                        {
                            "field": field,
                            "value": val,
                            "width_band": wb,
                            "confirmed_clips": len(cell),
                            "confirmed_sources": len(srcs),
                            "flag": flag,
                            "source_ids": srcs,
                        }
                    )
            by_value[val] = {
                "by_width_band": by_wb,
                "total_confirmed_clips": len(all_matching_val),
                "total_confirmed_sources": len({r.source_id for r in all_matching_val}),
            }
        field_distributions[field] = by_value

    # Per-source readiness summary (clean sources in scope)
    by_source_map: dict[str, list[CandidateRecord]] = defaultdict(list)
    for rec in clean_recs:
        by_source_map[rec.source_id].append(rec)

    per_source: list[dict[str, Any]] = []
    readiness_counts: Counter[str] = Counter()
    for sid in sorted(by_source_map):
        srecs = by_source_map[sid]
        sc = _status_counts(srecs)
        pre_s = [r for r in srecs if r.role == "pre"]
        non_pre_s = [r for r in srecs if r.role != "pre"]
        non_pre_rem = sum(r.review_status != "confirmed" for r in non_pre_s)
        pre_rem = sum(r.review_status != "confirmed" for r in pre_s)
        if non_pre_rem > 0:
            readiness = "non_pre_remaining"
        elif pre_rem > 0:
            readiness = "non_pre_done_pre_remaining"
        else:
            readiness = "all_done"
        readiness_counts[readiness] += 1
        role_breakdown: dict[str, dict[str, int]] = {}
        for role in _ordered_roles(srecs):
            r_items = [r for r in srecs if r.role == role]
            if r_items:
                role_breakdown[role] = {
                    "total": len(r_items),
                    "confirmed": sum(r.review_status == "confirmed" for r in r_items),
                    "unreviewed": sum(r.review_status == "unreviewed" for r in r_items),
                }
        widths = sorted({r.width for r in srecs})
        wbs = sorted({r.width_band for r in srecs})
        per_source.append(
            {
                "source_id": sid,
                "width": widths[0] if len(widths) == 1 else widths,
                "width_band": wbs[0] if len(wbs) == 1 else wbs,
                "folds": srecs[0].folds,
                "total_clips": len(srecs),
                "confirmed_clips": sc["confirmed"],
                "unreviewed_clips": sc["unreviewed"],
                "draft_clips": sc["draft"],
                "question_clips": sc["question"],
                "returned_clips": sc["returned"],
                "non_pre_total": len(non_pre_s),
                "non_pre_confirmed": sum(r.review_status == "confirmed" for r in non_pre_s),
                "non_pre_unreviewed": sum(r.review_status == "unreviewed" for r in non_pre_s),
                "non_pre_other": sum(r.review_status in ("draft", "question", "returned") for r in non_pre_s),
                "pre_total": len(pre_s),
                "pre_confirmed": sum(r.review_status == "confirmed" for r in pre_s),
                "pre_unreviewed": sum(r.review_status == "unreviewed" for r in pre_s),
                "pre_other": sum(r.review_status in ("draft", "question", "returned") for r in pre_s),
                "by_role": role_breakdown,
                "readiness": readiness,
            }
        )

    return {
        "schema": COVERAGE_SCHEMA,
        "scope": scope_info,
        "inputs": _inputs_metadata(ctx),
        "revision_audit": {
            "total_revisions": ctx.total_revisions,
            "active_matching_revisions": ctx.active_matching_revisions,
            "historical_or_mismatched_revisions": ctx.historical_or_mismatched_revisions,
        },
        "global_inventory": _global_inventory(ctx),
        "progress": progress,
        "role_width_matrix": {
            "roles": role_matrix,
            "total_by_width_band": total_by_width_band,
        },
        "field_distributions": field_distributions,
        "sparse_field_cells": {
            "min_sources_threshold": SMALL_SAMPLE_MIN_SOURCES,
            "count": len(sparse_field_cells),
            "empty_count": sum(c["flag"] == "empty" for c in sparse_field_cells),
            "lt3_sources_count": sum(c["flag"] == "sparse_lt3_sources" for c in sparse_field_cells),
            "cells": sparse_field_cells,
        },
        "per_source_readiness": {
            "total_clean_sources": len(per_source),
            "readiness_counts": {
                "all_done": readiness_counts["all_done"],
                "non_pre_done_pre_remaining": readiness_counts["non_pre_done_pre_remaining"],
                "non_pre_remaining": readiness_counts["non_pre_remaining"],
            },
            "sources": per_source,
        },
        "policy_notes": [
            "Clean counts strictly exclude DEC-007 excluded sources/candidates and sealed eval-test-v1/test clips.",
            "No cross-width-band pooled ratios are computed; sparse cells (<3 sources or 0 clips) are explicitly flagged per eval-subset.md §3.",
        ],
    }


def render_coverage_markdown(report: dict[str, Any]) -> str:
    scope_label = report["scope"]["label"]
    inv = report["global_inventory"]
    prog = report["progress"]
    clean = prog["clean"]
    excl = prog["dec007_excluded"]
    rev = report["revision_audit"]

    lines = [
        f"# B3 分层覆盖率看板（`{scope_label}`）",
        "",
        f"- **Schema**：`{report['schema']}`",
        f"- **清单 SHA-256**：`{report['inputs']['manifest_sha256']}`",
        f"- **审核记录**：`{report['inputs']['reviews_path']}`（SHA-256 `{report['inputs']['reviews_sha256']}`，最新时间 `{report['inputs']['reviews_latest_created_at']}`）",
        f"- **修订核对**：总修订 `{rev['total_revisions']}` = 匹配当前身份 `{rev['active_matching_revisions']}` + 历史/身份不符已隔离 `{rev['historical_or_mismatched_revisions']}`",
        f"- **画幅分档口径**：`{report['inputs']['size_bucket_source']}`（`w_le_200`: 宽 ≤ 200；`w_200_400`: 200 < 宽 < 400；`w_gt_400`: 宽 ≥ 400）",
        "",
        "## 1. 全局分仓概览（严格不混算）",
        "",
        "| 分仓 | 总片段 | 来源数 | confirmed | unreviewed | draft | question | returned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("干净开发集（`clean_dev`）", "clean_dev"),
        ("DEC-007 排除开发源（`dec007_excluded_dev`）", "dec007_excluded_dev"),
        ("固定封存测试集（`sealed_test`）", "sealed_test"),
        ("清单合计（三仓互斥）", "all_manifest_active"),
    ):
        p = inv[key]
        sc = p["status_counts"]
        lines.append(
            f"| {label} | {p['total_clips']} | {p['total_sources']} | {sc['confirmed']} | "
            f"{sc['unreviewed']} | {sc['draft']} | {sc['question']} | {sc['returned']} |"
        )

    lines.extend(
        [
            "",
            f"## 2. 目标范围进度（`{scope_label}`：干净 vs DEC-007 排除）",
            "",
            "| 分类 | 总片段 | 来源数 | confirmed | unreviewed | draft | question | returned | 备注 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            f"| 干净范围（clean） | {clean['total_clips']} | {clean['total_sources']} | "
            f"{clean['status_counts']['confirmed']} | {clean['status_counts']['unreviewed']} | "
            f"{clean['status_counts']['draft']} | {clean['status_counts']['question']} | "
            f"{clean['status_counts']['returned']} | "
            f"非 `pre` 已审 {clean['confirmed_non_pre_clips']}/{clean['total_non_pre_clips']}（未审 {clean['unreviewed_non_pre_clips']}）；"
            f"`pre` 已审 {clean['confirmed_pre_clips']}/{clean['total_pre_clips']}（未审 {clean['unreviewed_pre_clips']}） |",
            f"| DEC-007 排除（单列不计入 clean） | {excl['total_clips']} | {excl['total_sources']} | "
            f"{excl['status_counts']['confirmed']} | {excl['status_counts']['unreviewed']} | "
            f"{excl['status_counts']['draft']} | {excl['status_counts']['question']} | "
            f"{excl['status_counts']['returned']} | "
            f"排除源：{', '.join(excl['source_ids']) if excl['source_ids'] else '无'} |",
            "",
            "## 3. `role × width_band` 覆盖矩阵（仅干净范围，格式：`已确认片段(源) / 总片段(源)`）",
            "",
            "| 角色 | `w_le_200` (宽≤200) | `w_200_400` (200<宽<400) | `w_gt_400` (宽≥400) | 跨档计数汇总（不合并比例） |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for role, row in report["role_width_matrix"]["roles"].items():
        cells = []
        for wb in WIDTH_BANDS:
            c = row["by_width_band"][wb]
            warn = " [!稀疏]" if c["sparse_warning"] else ""
            cells.append(f"{c['confirmed_clips']}({c['confirmed_sources']}) / {c['total_clips']}({c['total_sources']}){warn}")
        tot = row["counts_across_widths"]
        cells.append(f"{tot['confirmed_clips']}({tot['confirmed_sources']}) / {tot['total_clips']}({tot['total_sources']})")
        lines.append(f"| `{role}` | " + " | ".join(cells) + " |")
    tot_wb = report["role_width_matrix"]["total_by_width_band"]
    wb_totals = [
        f"{tot_wb[wb]['confirmed_clips']}({tot_wb[wb]['confirmed_sources']}) / "
        f"{tot_wb[wb]['total_clips']}({tot_wb[wb]['total_sources']})"
        for wb in WIDTH_BANDS
    ]
    lines.append(
        f"| **合计（仅计数）** | " + " | ".join(wb_totals) +
        f" | {clean['status_counts']['confirmed']}({clean['confirmed_sources']}) / {clean['total_clips']}({clean['total_sources']}) |"
    )

    sparse = report["sparse_field_cells"]
    lines.extend(
        [
            "",
            "## 4. 全部 11 个叶字段 × 取值 × 画幅三档分布（仅干净已确认片段）",
            "",
            f"> 按 `eval-subset.md` §3，标 `[0]` 为已确认 0 片段，标 `[<3源]` 为已确认来源数 < 3；当前共 **{sparse['count']}** 个稀疏/空单元格（0 片段 `{sparse['empty_count']}`，1–2 源 `{sparse['lt3_sources_count']}`）。",
            "",
            "| 字段 | 取值 | `w_le_200` 片段(源) | `w_200_400` 片段(源) | `w_gt_400` 片段(源) | 合计片段(源) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for field, vals in report["field_distributions"].items():
        for val, entry in vals.items():
            parts = []
            for wb in WIDTH_BANDS:
                c = entry["by_width_band"][wb]
                tag = " [0]" if c["flag"] == "empty" else (" [<3源]" if c["flag"] == "sparse_lt3_sources" else "")
                parts.append(f"{c['confirmed_clips']}({c['confirmed_sources']}){tag}")
            lines.append(
                f"| `{field}` | {val} | " + " | ".join(parts) +
                f" | {entry['total_confirmed_clips']}({entry['total_confirmed_sources']}) |"
            )

    readiness = report["per_source_readiness"]
    rc = readiness["readiness_counts"]
    lines.extend(
        [
            "",
            f"## 5. 逐来源就绪度汇总（共 {readiness['total_clean_sources']} 个干净来源）",
            "",
            f"- 全部完成（`all_done`）：**{rc['all_done']}** 源",
            f"- 非 `pre` 已清零、仅余 `pre`（`non_pre_done_pre_remaining`）：**{rc['non_pre_done_pre_remaining']}** 源",
            f"- 仍有未审非 `pre`（`non_pre_remaining`）：**{rc['non_pre_remaining']}** 源",
            "",
            "| 来源 | 画幅档 | 状态 | 非 `pre` (已审/总, 未审) | `pre` (已审/总, 未审) | 总计 (已审/总) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for src in readiness["sources"]:
        lines.append(
            f"| `{src['source_id']}` | `{src['width_band']}` | `{src['readiness']}` | "
            f"{src['non_pre_confirmed']}/{src['non_pre_total']} (未审 {src['non_pre_unreviewed']}) | "
            f"{src['pre_confirmed']}/{src['pre_total']} (未审 {src['pre_unreviewed']}) | "
            f"{src['confirmed_clips']}/{src['total_clips']} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand 2: recommend-pre
# ---------------------------------------------------------------------------


def _temporal_sort_key(rec: CandidateRecord) -> tuple[Any, ...]:
    m = _PRE_INDEX_RE.search(rec.candidate_id) or _TRAILING_INT_RE.search(rec.candidate_id)
    idx = int(m.group(1)) if m else 10**9
    return (
        rec.start_frame if rec.start_frame is not None else 10**9,
        rec.end_frame if rec.end_frame is not None else 10**9,
        rec.start_time if rec.start_time is not None else float("inf"),
        rec.end_time if rec.end_time is not None else float("inf"),
        rec.sequence if rec.sequence is not None else 10**9,
        idx,
        rec.candidate_id,
    )


def _valid_time_interval(rec: CandidateRecord) -> tuple[float, float] | None:
    if rec.start_time is not None and rec.end_time is not None and rec.end_time > rec.start_time:
        return (rec.start_time, rec.end_time)
    return None


def _temporal_distance(
    pos_a: int,
    rec_a: CandidateRecord,
    pos_b: int,
    rec_b: CandidateRecord,
    *,
    total_len: int,
    time_span: float | None,
) -> float:
    """Interval-overlap-aware temporal separation between two ``pre`` clips of the same source.

    When both clips carry valid ``[start_time, end_time]`` intervals over a positive source span,
    returns ``(1 - IoU) + |mid_a - mid_b| / span`` so non-overlapping windows are strictly
    preferred over heavily overlapping same-start windows (e.g. ``0-2s`` vs ``0-3s`` vs ``25-35s``).
    Falls back to normalized ordinal index distance when timestamps are unavailable.
    """
    iv_a = _valid_time_interval(rec_a)
    iv_b = _valid_time_interval(rec_b)
    if iv_a is not None and iv_b is not None and time_span is not None and time_span > 0.0:
        inter = max(0.0, min(iv_a[1], iv_b[1]) - max(iv_a[0], iv_b[0]))
        union = (iv_a[1] - iv_a[0]) + (iv_b[1] - iv_b[0]) - inter
        iou = inter / union if union > 0.0 else 0.0
        mid_a = 0.5 * (iv_a[0] + iv_a[1])
        mid_b = 0.5 * (iv_b[0] + iv_b[1])
        return (1.0 - iou) + (abs(mid_a - mid_b) / time_span)
    return abs(pos_a - pos_b) / max(1, total_len - 1)


def _select_temporally_spread(
    all_source_pre: list[CandidateRecord],
    k: int,
) -> list[tuple[int, CandidateRecord]]:
    """Pick ``k`` unreviewed ``pre`` clips spread across the source's temporal span.

    Uses interval-overlap-aware maximin temporal distance (``(1 - IoU) + normalized_midpoint_gap``,
    falling back to normalized ordinal rank when timestamps are absent) so same-start overlapping
    windows are deprioritized in favor of temporally distinct windows.

    Returns ``[(temporal_pos_0_based, CandidateRecord), ...]`` sorted by temporal position.
    """
    ordered = sorted(all_source_pre, key=_temporal_sort_key)
    total_len = len(ordered)
    confirmed = [(i, r) for i, r in enumerate(ordered) if r.review_status == "confirmed"]
    unreviewed = [(i, r) for i, r in enumerate(ordered) if r.review_status == "unreviewed"]
    if k <= 0 or not unreviewed:
        return []
    if k >= len(unreviewed):
        return unreviewed

    intervals = [iv for r in ordered if (iv := _valid_time_interval(r)) is not None]
    time_span: float | None = None
    if len(intervals) == total_len and total_len > 0:
        span = max(e for _, e in intervals) - min(s for s, _ in intervals)
        if span > 0.0:
            time_span = span

    if not confirmed:
        if k == 1:
            return [unreviewed[len(unreviewed) // 2]]
        # Seed initial pair maximizing interval-overlap-aware temporal distance (O(1) endpoints when timestamps absent).
        n_unrev = len(unreviewed)
        if time_span is None:
            best_i, best_j = 0, n_unrev - 1
        else:
            best_i, best_j = max(
                ((i, j) for i in range(n_unrev) for j in range(i + 1, n_unrev)),
                key=lambda pair: (
                    round(
                        _temporal_distance(
                            unreviewed[pair[0]][0],
                            unreviewed[pair[0]][1],
                            unreviewed[pair[1]][0],
                            unreviewed[pair[1]][1],
                            total_len=total_len,
                            time_span=time_span,
                        ),
                        9,
                    ),
                    -unreviewed[pair[0]][0],
                    unreviewed[pair[1]][0],
                ),
            )
        first = unreviewed[best_i]
        second = unreviewed[best_j]
        remaining = [item for idx, item in enumerate(unreviewed) if idx not in (best_i, best_j)]
        chosen: list[tuple[int, CandidateRecord]] = [first, second]
        anchors: list[tuple[int, CandidateRecord]] = [first, second]
        mid_pos = (total_len - 1) / 2.0
        for _ in range(k - 2):
            best_idx = max(
                range(len(remaining)),
                key=lambda i: (
                    round(
                        min(
                            _temporal_distance(
                                remaining[i][0],
                                remaining[i][1],
                                a_pos,
                                a_rec,
                                total_len=total_len,
                                time_span=time_span,
                            )
                            for a_pos, a_rec in anchors
                        ),
                        9,
                    ),
                    -abs(remaining[i][0] - mid_pos),
                    -remaining[i][0],
                ),
            )
            picked = remaining.pop(best_idx)
            anchors.append(picked)
            chosen.append(picked)
        chosen.sort(key=lambda pair: pair[0])
        return chosen

    # Greedy maximin distance from existing confirmed + already-chosen temporal windows.
    anchors = list(confirmed)
    remaining = list(unreviewed)
    chosen = []
    mid_pos = (total_len - 1) / 2.0
    for _ in range(k):
        best_idx = max(
            range(len(remaining)),
            key=lambda i: (
                round(
                    min(
                        _temporal_distance(
                            remaining[i][0],
                            remaining[i][1],
                            a_pos,
                            a_rec,
                            total_len=total_len,
                            time_span=time_span,
                        )
                        for a_pos, a_rec in anchors
                    ),
                    9,
                ),
                -abs(remaining[i][0] - mid_pos),
                -remaining[i][0],
            ),
        )
        picked = remaining.pop(best_idx)
        anchors.append(picked)
        chosen.append(picked)
    chosen.sort(key=lambda pair: pair[0])
    return chosen


def build_recommend_pre(
    ctx: SnapshotContext,
    *,
    fold: int = 0,
    split: str = "train",
    seed: int = DEFAULT_SEED,
    add_count: int | None = None,
    target_pre_total: int | None = None,
    max_per_source: int | None = None,
) -> dict[str, Any]:
    """Build deterministic, stratified unreviewed clean ``pre`` queue for ``fold_{k}_train`` ONLY."""
    if fold not in (0, 1, 2):
        raise InputError(f"fold must be 0, 1, or 2; got {fold!r}")
    if split != "train":
        raise InputError(
            f"recommend-pre strictly targets fold_{{k}}_train only (refused --split {split!r} to protect val/test)"
        )
    if (add_count is None) == (target_pre_total is None):
        raise InputError("exactly one of --add-count or --target-pre-total must be specified")
    if add_count is not None:
        _positive_int(add_count, "--add-count")
    if target_pre_total is not None:
        _positive_int(target_pre_total, "--target-pre-total")
    if max_per_source is not None:
        _positive_int(max_per_source, "--max-per-source")

    fold_key = str(fold)
    pool_all_pre = [
        r
        for r in ctx.records.values()
        if not r.is_test
        and not r.is_dec007_excluded
        and r.scope == "development"
        and r.folds.get(fold_key) == "train"
        and r.role == "pre"
    ]

    # Defense-in-depth assertions: zero test / val / DEC-007 leakage.
    for rec in pool_all_pre:
        if rec.is_test or rec.is_dec007_excluded or rec.folds.get(fold_key) != "train":
            raise InputError(f"internal guard violation: {rec.candidate_id} is outside clean fold_{fold}_train")

    by_source_all: dict[str, list[CandidateRecord]] = defaultdict(list)
    for rec in pool_all_pre:
        by_source_all[rec.source_id].append(rec)

    existing_confirmed_by_source: dict[str, int] = {}
    unreviewed_by_source: dict[str, list[CandidateRecord]] = {}
    source_width_band: dict[str, str] = {}
    source_width: dict[str, int] = {}
    for sid, srecs in sorted(by_source_all.items()):
        existing_confirmed_by_source[sid] = sum(r.review_status == "confirmed" for r in srecs)
        unreviewed_by_source[sid] = [r for r in srecs if r.review_status == "unreviewed"]
        source_width_band[sid] = srecs[0].width_band
        source_width[sid] = srecs[0].width

    existing_confirmed_total = sum(existing_confirmed_by_source.values())
    total_available_unreviewed = sum(len(v) for v in unreviewed_by_source.values())
    if add_count is not None:
        requested_add = add_count
        target_already_met = False
    else:
        assert target_pre_total is not None
        requested_add = max(0, target_pre_total - existing_confirmed_total)
        target_already_met = existing_confirmed_total >= target_pre_total

    # Seeded deterministic ordering of sources within each width band.
    rng = random.Random(seed)
    sources_by_wb: dict[str, list[str]] = {wb: [] for wb in WIDTH_BANDS}
    for sid in sorted(by_source_all):
        sources_by_wb[source_width_band[sid]].append(sid)
    for wb in WIDTH_BANDS:
        rng.shuffle(sources_by_wb[wb])
    source_rank = {
        sid: idx
        for wb in WIDTH_BANDS
        for idx, sid in enumerate(sources_by_wb[wb])
    }
    wb_tie_order = list(WIDTH_BANDS)
    rng.shuffle(wb_tie_order)
    wb_rank = {wb: idx for idx, wb in enumerate(wb_tie_order)}

    # Priority 1: minimize per-source total (confirmed + allocated) -> maximize clean source coverage.
    # Priority 2: among min-tier sources, pick width band with lowest current total -> balance width bands.
    allocated_by_source: Counter[str] = Counter()
    band_total: Counter[str] = Counter()
    for sid, cnt in existing_confirmed_by_source.items():
        band_total[source_width_band[sid]] += cnt

    def _source_eligible(sid: str) -> bool:
        if allocated_by_source[sid] >= len(unreviewed_by_source[sid]):
            return False
        if max_per_source is not None:
            if existing_confirmed_by_source[sid] + allocated_by_source[sid] >= max_per_source:
                return False
        return True

    for _ in range(requested_add):
        eligible = [sid for sid in by_source_all if _source_eligible(sid)]
        if not eligible:
            break
        min_source_total = min(existing_confirmed_by_source[s] + allocated_by_source[s] for s in eligible)
        tier_sources = [
            s for s in eligible if existing_confirmed_by_source[s] + allocated_by_source[s] == min_source_total
        ]
        avail_wbs = sorted({source_width_band[s] for s in tier_sources}, key=lambda w: (band_total[w], wb_rank[w]))
        chosen_wb = avail_wbs[0]
        wb_candidates = [s for s in tier_sources if source_width_band[s] == chosen_wb]
        wb_candidates.sort(key=lambda s: source_rank[s])
        chosen_source = wb_candidates[0]
        allocated_by_source[chosen_source] += 1
        band_total[chosen_wb] += 1

    # Priority 3: temporal spread within each source.
    # Priority 4: group final output by source (sorted by source_id matching review UI).
    by_source_output: list[dict[str, Any]] = []
    recommended_cids: list[str] = []
    after_band_clips: Counter[str] = Counter()
    after_band_sources: dict[str, set[str]] = {wb: set() for wb in WIDTH_BANDS}
    before_band_clips: Counter[str] = Counter()
    before_band_sources: dict[str, set[str]] = {wb: set() for wb in WIDTH_BANDS}
    rec_band_clips: Counter[str] = Counter()
    rec_band_sources: dict[str, set[str]] = {wb: set() for wb in WIDTH_BANDS}

    for sid, srecs in sorted(by_source_all.items()):
        conf_cnt = existing_confirmed_by_source[sid]
        for rec in srecs:
            if rec.review_status == "confirmed":
                before_band_clips[rec.width_band] += 1
                before_band_sources[rec.width_band].add(sid)
                after_band_clips[rec.width_band] += 1
                after_band_sources[rec.width_band].add(sid)
        k = allocated_by_source[sid]
        if k <= 0:
            continue
        picked = _select_temporally_spread(srecs, k)
        clips_out = []
        total_src_pre = len(srecs)
        for pos, rec in picked:
            recommended_cids.append(rec.candidate_id)
            rec_band_clips[rec.width_band] += 1
            rec_band_sources[rec.width_band].add(sid)
            after_band_clips[rec.width_band] += 1
            after_band_sources[rec.width_band].add(sid)
            clips_out.append(
                {
                    "candidate_id": rec.candidate_id,
                    "temporal_rank": pos + 1,
                    "total_source_pre": total_src_pre,
                    "start_frame": rec.start_frame,
                    "end_frame": rec.end_frame,
                    "start_time": rec.start_time,
                    "end_time": rec.end_time,
                    "clip_sha256": rec.clip_sha256,
                }
            )
        by_source_output.append(
            {
                "source_id": sid,
                "width": source_width[sid],
                "width_band": source_width_band[sid],
                "existing_confirmed_pre": conf_cnt,
                "total_pre": total_src_pre,
                "recommended_count": len(clips_out),
                "after_total_pre": conf_cnt + len(clips_out),
                "clips": clips_out,
            }
        )

    shortfall = requested_add - len(recommended_cids)
    shortfall_reason: str | None = None
    if shortfall > 0:
        if max_per_source is not None:
            shortfall_reason = (
                f"available unreviewed clean pre clips exhausted under --max-per-source {max_per_source} "
                f"(short by {shortfall})"
            )
        else:
            shortfall_reason = f"available unreviewed clean pre pool exhausted (short by {shortfall})"

    return {
        "schema": RECOMMEND_PRE_SCHEMA,
        "inputs": _inputs_metadata(ctx),
        "parameters": {
            "fold": fold,
            "split": "train",
            "seed": seed,
            "add_count": add_count,
            "target_pre_total": target_pre_total,
            "max_per_source": max_per_source,
            "max_per_source_applies_to": "confirmed_plus_recommended" if max_per_source is not None else None,
        },
        "summary": {
            "pool_total_clean_pre_clips": len(pool_all_pre),
            "pool_total_clean_pre_sources": len(by_source_all),
            "existing_confirmed_pre_clips": existing_confirmed_total,
            "existing_confirmed_pre_sources": sum(c > 0 for c in existing_confirmed_by_source.values()),
            "available_unreviewed_pre_clips": total_available_unreviewed,
            "requested_add": requested_add,
            "actual_recommended": len(recommended_cids),
            "recommended_unique_sources": len(by_source_output),
            "projected_confirmed_pre_clips": existing_confirmed_total + len(recommended_cids),
            "projected_confirmed_pre_sources": sum(len(s) for s in after_band_sources.values()),
            "target_already_met": target_already_met,
            "shortfall": shortfall,
            "shortfall_reason": shortfall_reason,
            "by_width_band": {
                wb: {
                    "before_confirmed_clips": before_band_clips[wb],
                    "before_confirmed_sources": len(before_band_sources[wb]),
                    "recommended_clips": rec_band_clips[wb],
                    "recommended_sources": len(rec_band_sources[wb]),
                    "after_projected_clips": after_band_clips[wb],
                    "after_projected_sources": len(after_band_sources[wb]),
                }
                for wb in WIDTH_BANDS
            },
        },
        "recommended_candidate_ids": recommended_cids,
        "by_source": by_source_output,
        "policy_notes": [
            f"Strictly restricted to clean fold_{fold}_train unreviewed pre clips (excludes val, test/eval-test-v1, DEC-007, and non-unreviewed clips).",
            "Stratification priority: (1) maximize clean source coverage, (2) balance width bands, (3) spread temporally within source, (4) source-clustered output order.",
        ],
    }


def render_recommend_pre_markdown(result: dict[str, Any]) -> str:
    params = result["parameters"]
    summ = result["summary"]
    lines = [
        f"# B3 `pre` 分层推荐审核队列（`fold_{params['fold']}_train`）",
        "",
        f"- **Schema**：`{result['schema']}`",
        f"- **随机种子**：`{params['seed']}`；**每源上限**：`{params['max_per_source']}`（{params['max_per_source_applies_to'] or '无上限'}）",
        f"- **当前干净 `pre` 已审**：`{summ['existing_confirmed_pre_clips']}` 片段 / `{summ['existing_confirmed_pre_sources']}` 源（池内总干净 `pre` `{summ['pool_total_clean_pre_clips']}` 片段 / `{summ['pool_total_clean_pre_sources']}` 源，未审 `{summ['available_unreviewed_pre_clips']}` 片段）",
        f"- **本次推荐新增**：**{summ['actual_recommended']}** 片段 / **{summ['recommended_unique_sources']}** 源（请求 `{summ['requested_add']}`；预计审后累计 `{summ['projected_confirmed_pre_clips']}` 片段 / `{summ['projected_confirmed_pre_sources']}` 源）",
    ]
    if summ["target_already_met"]:
        lines.append(f"- **说明**：当前已确认 `pre` 数已达到或超过目标 `{params['target_pre_total']}`，无需新增。")
    if summ["shortfall_reason"]:
        lines.append(f"- **缺口说明**：{summ['shortfall_reason']}")

    lines.extend(
        [
            "",
            "## 1. 画幅三档覆盖对比（审前 → 本次推荐 → 预计审后）",
            "",
            "| 画幅档 | 审前已确认 片段(源) | 本次推荐 片段(源) | 预计审后 片段(源) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for wb in WIDTH_BANDS:
        b = summ["by_width_band"][wb]
        lines.append(
            f"| `{wb}` | {b['before_confirmed_clips']}({b['before_confirmed_sources']}) | "
            f"+{b['recommended_clips']}({b['recommended_sources']}) | "
            f"{b['after_projected_clips']}({b['after_projected_sources']}) |"
        )

    lines.extend(["", "## 2. 按来源聚簇待审清单（同源按时间序展开）", ""])
    if not result["by_source"]:
        lines.append("（无待审推荐片段）")
    else:
        for group in result["by_source"]:
            lines.append(
                f"### `{group['source_id']}`（`{group['width_band']}`，宽 `{group['width']}`，"
                f"已审 `{group['existing_confirmed_pre']}` → 推荐 `+{group['recommended_count']}` / 共 `{group['total_pre']}` `pre`）"
            )
            for clip in group["clips"]:
                t_range = (
                    f"{clip['start_time']:.2f}s–{clip['end_time']:.2f}s"
                    if clip["start_time"] is not None and clip["end_time"] is not None
                    else "time=N/A"
                )
                lines.append(
                    f"- [ ] `{clip['candidate_id']}`（序位 {clip['temporal_rank']}/{clip['total_source_pre']}，{t_range}）"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Subcommand 3a: drift-sample
# ---------------------------------------------------------------------------


def _eligible_drift_records(ctx: SnapshotContext, scope: str) -> list[CandidateRecord]:
    allowed_scopes = ("dev_clean", "fold_0_train", "fold_1_train", "fold_2_train", "all_confirmed")
    if scope not in allowed_scopes:
        raise InputError(f"unsupported drift-sample --scope {scope!r}; expected one of {allowed_scopes}")

    out: list[CandidateRecord] = []
    for rec in ctx.records.values():
        if rec.review_status != "confirmed":
            continue
        # NEVER include DEC-007 excluded sources/candidates in any drift scope.
        if rec.is_dec007_excluded:
            continue
        if scope == "dev_clean":
            if rec.is_test or rec.scope != "development":
                continue
        elif scope.startswith("fold_") and scope.endswith("_train"):
            fold_key = scope.split("_")[1]
            if rec.is_test or rec.scope != "development" or rec.folds.get(fold_key) != "train":
                continue
        # scope == "all_confirmed": explicit opt-in allows confirmed test clips too (still excluding DEC-007).
        out.append(rec)
    return out


def build_drift_sample(
    ctx: SnapshotContext,
    *,
    scope: str = "dev_clean",
    count: int = DEFAULT_DRIFT_COUNT,
    seed: int = DEFAULT_SEED,
    blind: bool = True,
) -> dict[str, Any]:
    """Generate a deterministic, ``role × width_band`` stratified anti-drift re-review sample."""
    _positive_int(count, "--count")
    eligible = _eligible_drift_records(ctx, scope)

    # Group by (role, width_band) in canonical deterministic order.
    strata_map: dict[tuple[str, str], list[CandidateRecord]] = defaultdict(list)
    for rec in eligible:
        strata_map[(rec.role, rec.width_band)].append(rec)

    roles = _ordered_roles(eligible)
    ordered_strata = [
        (role, wb)
        for role in roles
        for wb in WIDTH_BANDS
        if strata_map.get((role, wb))
    ]

    rng = random.Random(seed)
    # Deterministic per-stratum tie-break order.
    cand_tie_rank: dict[str, int] = {}
    all_cids_shuffled = sorted(r.candidate_id for r in eligible)
    rng.shuffle(all_cids_shuffled)
    for idx, cid in enumerate(all_cids_shuffled):
        cand_tie_rank[cid] = idx

    # Shuffle stratum visit order within each round deterministically (seeded) so excess slots
    # don't systematically bias only the first role/width_band when count % len(strata) != 0.
    stratum_order = list(ordered_strata)
    rng.shuffle(stratum_order)

    remaining_by_stratum: dict[tuple[str, str], list[CandidateRecord]] = {
        key: list(strata_map[key]) for key in ordered_strata
    }
    selected: list[CandidateRecord] = []
    source_selected_count: Counter[str] = Counter()
    target_n = min(count, len(eligible))

    while len(selected) < target_n:
        progressed = False
        for key in stratum_order:
            if len(selected) >= target_n:
                break
            bucket = remaining_by_stratum[key]
            if not bucket:
                continue
            # Prefer diverse sources (fewest already selected across whole sample), deterministic tie-break.
            bucket.sort(key=lambda r: (source_selected_count[r.source_id], cand_tie_rank[r.candidate_id]))
            chosen = bucket.pop(0)
            selected.append(chosen)
            source_selected_count[chosen.source_id] += 1
            progressed = True
        if not progressed:
            break

    # Cluster final sample output by source_id, then candidate_id for practical re-review.
    selected.sort(key=lambda r: (r.source_id, r.candidate_id))

    samples_out: list[dict[str, Any]] = []
    strata_counts: dict[str, dict[str, Any]] = {}
    strata_buckets: dict[str, list[CandidateRecord]] = defaultdict(list)
    wb_buckets: dict[str, list[CandidateRecord]] = defaultdict(list)

    for rec in selected:
        assert rec.latest_revision is not None
        stratum_key = f"{rec.role}|{rec.width_band}"
        strata_buckets[stratum_key].append(rec)
        wb_buckets[rec.width_band].append(rec)
        entry: dict[str, Any] = {
            "candidate_id": rec.candidate_id,
            "source_id": rec.source_id,
            "source_type": rec.source_type,
            "scope": rec.scope,
            "folds": rec.folds,
            "role": rec.role,
            "width": rec.width,
            "width_band": rec.width_band,
            "stratum": stratum_key,
            "clip_sha256": rec.clip_sha256,
            "review_subject_sha256": rec.review_subject_sha256,
            "baseline_review_id": rec.latest_revision["review_id"],
            "baseline_created_at": rec.latest_revision["created_at"],
            "baseline_revision_sha256": rec.latest_revision["revision_sha256"],
        }
        if not blind:
            entry["baseline_labels"] = rec.latest_revision["labels"]
        samples_out.append(entry)

    for key in sorted(strata_buckets):
        items = strata_buckets[key]
        strata_counts[key] = {
            "clips": len(items),
            "sources": len({r.source_id for r in items}),
        }

    return {
        "schema": DRIFT_SAMPLE_SCHEMA,
        "inputs": _inputs_metadata(ctx),
        "parameters": {
            "scope": scope,
            "requested_count": count,
            "actual_count": len(samples_out),
            "seed": seed,
            "blind": bool(blind),
            "includes_test": scope == "all_confirmed",
        },
        "summary": {
            "eligible_confirmed_clips": len(eligible),
            "eligible_confirmed_sources": len({r.source_id for r in eligible}),
            "sampled_clips": len(samples_out),
            "sampled_sources": len({r.source_id for r in selected}),
            "by_width_band": {
                wb: {
                    "clips": len(wb_buckets[wb]),
                    "sources": len({r.source_id for r in wb_buckets[wb]}),
                }
                for wb in WIDTH_BANDS
            },
            "by_stratum": strata_counts,
        },
        "samples": samples_out,
        "policy_notes": [
            "DEC-007 excluded sources/candidates are strictly excluded from all drift-sample scopes.",
            "Test/eval-test-v1 clips are excluded by default unless --scope all_confirmed is explicitly requested.",
            "When blind=true, baseline labels are omitted from both JSON and Markdown to prevent anchoring.",
        ],
    }


def render_drift_sample_markdown(sample_doc: dict[str, Any]) -> str:
    params = sample_doc["parameters"]
    summ = sample_doc["summary"]
    blind = bool(params["blind"])
    lines = [
        f"# 防漂移盲审抽检清单（`{params['scope']}`）" if blind else f"# 防漂移抽检清单（非盲对照，`{params['scope']}`）",
        "",
        f"- **Schema**：`{sample_doc['schema']}`",
        f"- **盲审模式**：`{'blind=True（已隐藏原始标签，防锚定）' if blind else 'blind=False（含基线标签参考）'}`",
        f"- **随机种子**：`{params['seed']}`；**抽检规模**：`{summ['sampled_clips']}` 片段 / `{summ['sampled_sources']}` 源（候选池 `{summ['eligible_confirmed_clips']}` 片段 / `{summ['eligible_confirmed_sources']}` 源）",
        f"- **基线审核记录**：`{sample_doc['inputs']['reviews_path']}`（SHA-256 `{sample_doc['inputs']['reviews_sha256']}`）",
        "",
        "## 1. 画幅三档覆盖",
        "",
        "| 画幅档 | 抽检片段 | 抽检来源 |",
        "| --- | ---: | ---: |",
    ]
    for wb in WIDTH_BANDS:
        b = summ["by_width_band"][wb]
        lines.append(f"| `{wb}` | {b['clips']} | {b['sources']} |")

    lines.extend(["", "## 2. 抽检复核表", ""])
    if blind:
        lines.extend(
            [
                "| 复核 | 候选 ID | 来源 | 角色 | 画幅档 | 基线修订 ID |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in sample_doc["samples"]:
            lines.append(
                f"| [ ] | `{item['candidate_id']}` | `{item['source_id']}` | `{item['role']}` | "
                f"`{item['width_band']}` | `{item['baseline_review_id']}` |"
            )
    else:
        lines.extend(
            [
                "| 复核 | 候选 ID | 来源 | 角色 | 画幅档 | 基线修订 ID | 基线断裂状态 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in sample_doc["samples"]:
            state = item.get("baseline_labels", {}).get("断裂状态", "")
            lines.append(
                f"| [ ] | `{item['candidate_id']}` | `{item['source_id']}` | `{item['role']}` | "
                f"`{item['width_band']}` | `{item['baseline_review_id']}` | {state} |"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand 3b: drift-diff
# ---------------------------------------------------------------------------


def _load_sample_file(path: Path) -> tuple[dict[str, Any], str]:
    """Single-read loader for ``drift_sample.json`` returning ``(obj, sha256)``."""
    if not path.is_file():
        raise InputError(f"drift sample file not found: {path}")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: invalid UTF-8: {exc}") from exc
    obj = decode_file(text, str(path))
    if not isinstance(obj, dict) or obj.get("schema") != DRIFT_SAMPLE_SCHEMA:
        raise InputError(f"{path}: expected schema {DRIFT_SAMPLE_SCHEMA!r}")
    samples = obj.get("samples")
    if not isinstance(samples, list) or not samples:
        raise InputError(f"{path}: samples must be a non-empty list")
    seen: set[str] = set()
    for idx, entry in enumerate(samples):
        if not isinstance(entry, dict):
            raise InputError(f"{path}: samples[{idx}] must be an object")
        cid = entry.get("candidate_id")
        if not isinstance(cid, str) or not cid.strip():
            raise InputError(f"{path}: samples[{idx}] missing candidate_id")
        if cid in seen:
            raise InputError(f"{path}: duplicate candidate_id {cid!r} in drift sample")
        seen.add(cid)
    return obj, sha


def _resolve_baseline_labels(
    sample_doc: dict[str, Any],
    ctx: SnapshotContext,
    baseline_reviews_path: Path | None,
) -> tuple[dict[str, dict[str, str]], str, str | None]:
    """Resolve verified 11-field baseline labels for every sampled candidate."""
    if baseline_reviews_path is not None:
        if not baseline_reviews_path.is_file():
            raise InputError(f"baseline reviews file not found: {baseline_reviews_path}")
        resolved_bp = baseline_reviews_path.resolve()
        base_revisions, baseline_sha = _read_review_store_snapshot(resolved_bp)
        baseline_source = str(resolved_bp)
    else:
        base_revisions = list(ctx.revisions)
        baseline_sha = ctx.reviews_sha256
        baseline_source = str(ctx.app.records_path)

    base_app = ctx.app
    sample_inputs = sample_doc.get("inputs")
    if not isinstance(sample_inputs, dict):
        raise InputError("drift sample missing required inputs object")
    sample_manifest_sha = sample_inputs.get("manifest_sha256")
    if not isinstance(sample_manifest_sha, str) or not sample_manifest_sha.strip():
        raise InputError("drift sample missing required inputs.manifest_sha256")
    if sample_manifest_sha != base_app.manifest_sha256:
        raise InputError(
            f"drift sample manifest_sha256 mismatch: sample={sample_manifest_sha!r} != current={base_app.manifest_sha256!r}"
        )

    rev_by_id: dict[str, dict[str, Any]] = {r["review_id"]: r for r in base_revisions}
    resolved: dict[str, dict[str, str]] = {}
    used_embedded_only = True

    for item in sample_doc["samples"]:
        cid = item["candidate_id"]
        cand = base_app.candidates.get(cid)
        if cand is None:
            raise InputError(f"drift sample candidate {cid!r} not found in current manifest")
        if ctx.exclusions.is_excluded(
            candidate_id=cid,
            source_id=cand["source_id"],
            source_type=cand["source_type"],
        ):
            raise InputError(f"drift sample contains DEC-007 excluded candidate {cid!r}")

        # Always verify subject & clip identity hashes before accepting any baseline branch (including embedded labels).
        for id_key in ("review_subject_sha256", "clip_sha256", "source_id", "source_type"):
            recorded_val = item.get(id_key)
            if not isinstance(recorded_val, str) or not recorded_val.strip():
                raise InputError(f"drift sample {cid!r} missing required identity field {id_key!r}")
            if recorded_val != cand[id_key]:
                raise InputError(
                    f"drift sample {cid!r} identity mismatch on {id_key!r}: "
                    f"sample={recorded_val!r} != current={cand[id_key]!r}"
                )

        embedded = item.get("baseline_labels")
        embedded_flat = (
            _validate_confirmed_labels(embedded, context=f"sample embedded baseline {cid}")
            if embedded is not None
            else None
        )

        if baseline_reviews_path is not None or embedded_flat is None:
            used_embedded_only = False
            rid = item.get("baseline_review_id")
            if not isinstance(rid, str) or not rid.strip():
                raise InputError(f"drift sample {cid!r} missing baseline_review_id")
            row = rev_by_id.get(rid)
            if row is None:
                raise InputError(f"baseline review_id {rid!r} for {cid!r} not found in {baseline_source}")
            if not ReviewApp.matches(row, cand) or row.get("manifest_sha256") != base_app.manifest_sha256:
                raise InputError(f"baseline review {rid!r} for {cid!r} fails ReviewApp.matches identity check")
            exp_rev_sha = item.get("baseline_revision_sha256")
            if isinstance(exp_rev_sha, str) and row.get("revision_sha256") != exp_rev_sha:
                raise InputError(f"baseline revision_sha256 mismatch for {cid!r} ({rid})")
            if row.get("review_status") != "confirmed":
                raise InputError(f"baseline review {rid!r} for {cid!r} is not confirmed")
            flat = _validate_confirmed_labels(row.get("labels"), context=f"baseline review {cid}/{rid}")
            if embedded_flat is not None and embedded_flat != flat:
                raise InputError(f"sample embedded baseline_labels diverge from baseline reviews for {cid!r}")
            resolved[cid] = flat
        else:
            resolved[cid] = embedded_flat

    return (
        resolved,
        ("drift_sample_embedded" if used_embedded_only else baseline_source),
        (None if used_embedded_only else baseline_sha),
    )


def _load_rereviews(
    rereview_path: Path,
    sample_doc: dict[str, Any],
    ctx: SnapshotContext,
) -> tuple[dict[str, dict[str, Any]], str, str]:
    """Single-read loader for re-review labels (full ``reviews.json`` or lightweight JSON)."""
    if not rereview_path.is_file():
        raise InputError(f"rereview JSON file not found: {rereview_path}")
    raw_bytes = rereview_path.read_bytes()
    rr_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(f"{rereview_path}: invalid UTF-8: {exc}") from exc
    raw = decode_file(raw_text, str(rereview_path))
    sample_by_cid = {item["candidate_id"]: item for item in sample_doc["samples"]}

    # Format 1: Full reviews.json store (schema == tensile-subvideo-human-review/2)
    if isinstance(raw, dict) and raw.get("schema") == STORE_SCHEMA:
        revisions, _ = _parse_review_store_bytes(raw_bytes)
        matched_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in revisions:
            cid = row.get("candidate_id")
            cand = ctx.app.candidates.get(cid) if isinstance(cid, str) else None
            if cand is not None and ReviewApp.matches(row, cand) and row.get("manifest_sha256") == ctx.app.manifest_sha256:
                matched_by_cid[cid].append(row)

        out: dict[str, dict[str, Any]] = {}
        for cid, sitem in sample_by_cid.items():
            base_rid = sitem.get("baseline_review_id")
            base_created = sitem.get("baseline_created_at") or ""
            history = matched_by_cid.get(cid, [])
            if not history:
                continue
            base_idx = next((idx for idx, row in enumerate(history) if row.get("review_id") == base_rid), None)
            if base_idx is not None:
                after_baseline = history[base_idx + 1 :]
            else:
                after_baseline = [
                    row
                    for row in history
                    if row.get("review_id") != base_rid
                    and isinstance(row.get("created_at"), str)
                    and bool(base_created)
                    and row["created_at"] > base_created
                ]
            confirmed_after = [row for row in after_baseline if row.get("review_status") == "confirmed"]
            if not confirmed_after:
                continue
            latest_rr = confirmed_after[-1]
            out[cid] = {
                "flat_labels": _validate_confirmed_labels(
                    latest_rr.get("labels"), context=f"rereview store {cid}/{latest_rr['review_id']}"
                ),
                "rereview_id": latest_rr["review_id"],
                "rereview_created_at": latest_rr.get("created_at"),
                "has_later_non_confirmed_revision": after_baseline[-1]["review_id"] != latest_rr["review_id"],
            }
        return out, "reviews_store_v2", rr_sha

    # Format 2: Lightweight list or dict of {candidate_id, labels}
    entries: list[tuple[str, Any, str | None]] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise InputError(f"{rereview_path}: entry[{idx}] must be an object")
            cid = item.get("candidate_id")
            if not isinstance(cid, str) or not cid.strip():
                raise InputError(f"{rereview_path}: entry[{idx}] missing candidate_id")
            if "labels" not in item:
                raise InputError(f"{rereview_path}: entry[{idx}] ({cid}) missing labels")
            rr_id = item.get("rereview_id") or item.get("review_id")
            entries.append((cid.strip(), item["labels"], str(rr_id) if rr_id is not None else None))
    elif isinstance(raw, dict):
        list_key = next((k for k in ("items", "entries", "rereviews", "samples") if isinstance(raw.get(k), list)), None)
        if list_key is not None:
            for idx, item in enumerate(raw[list_key]):
                if not isinstance(item, dict):
                    raise InputError(f"{rereview_path}: {list_key}[{idx}] must be an object")
                cid = item.get("candidate_id")
                if not isinstance(cid, str) or not cid.strip():
                    raise InputError(f"{rereview_path}: {list_key}[{idx}] missing candidate_id")
                if "labels" not in item:
                    raise InputError(f"{rereview_path}: {list_key}[{idx}] ({cid}) missing labels")
                rr_id = item.get("rereview_id") or item.get("review_id")
                entries.append((cid.strip(), item["labels"], str(rr_id) if rr_id is not None else None))
        else:
            for cid, val in raw.items():
                if not isinstance(cid, str) or not cid.strip():
                    raise InputError(f"{rereview_path}: invalid candidate_id key {cid!r}")
                if isinstance(val, dict) and "labels" in val and set(val) - {"断裂状态", "断裂模式", "断裂位置", "异常情况", "断裂现象"}:
                    rr_id = val.get("rereview_id") or val.get("review_id")
                    entries.append((cid.strip(), val["labels"], str(rr_id) if rr_id is not None else None))
                else:
                    entries.append((cid.strip(), val, None))
    else:
        raise InputError(f"{rereview_path}: unsupported rereview JSON structure")

    out = {}
    for cid, labels, rr_id in entries:
        if cid in out:
            raise InputError(f"{rereview_path}: duplicate rereview entry for candidate_id {cid!r}")
        cand = ctx.app.candidates.get(cid)
        if cand is not None and ctx.exclusions.is_excluded(
            candidate_id=cid,
            source_id=cand["source_id"],
            source_type=cand["source_type"],
        ):
            raise InputError(f"{rereview_path}: contains DEC-007 excluded candidate {cid!r}")
        out[cid] = {
            "flat_labels": _validate_confirmed_labels(labels, context=f"rereview {cid}"),
            "rereview_id": rr_id,
            "rereview_created_at": None,
            "has_later_non_confirmed_revision": False,
        }
    return out, "lightweight_json", rr_sha


def _compute_agreement_block(
    compared: list[dict[str, Any]],
    *,
    suppress_cross_band: bool = False,
) -> dict[str, Any]:
    clips = len(compared)
    source_ids = sorted({row["source_id"] for row in compared})
    sources = len(source_ids)
    low_sample = clips == 0 or sources < SMALL_SAMPLE_MIN_SOURCES
    suppressed = suppress_cross_band or low_sample
    if suppress_cross_band:
        reason: str | None = CROSS_BAND_POOLING_REASON
        suppression_kind: str | None = "cross_band_pooling_forbidden"
    elif low_sample:
        reason = SMALL_SAMPLE_REASON
        suppression_kind = "low_source_or_empty"
    else:
        reason = None
        suppression_kind = None

    all_11_matches = sum(row["all_11_exact_match"] for row in compared)
    per_field: dict[str, Any] = {}
    for field in FIELDS:
        matches = sum(row["baseline"][field] == row["rereview"][field] for row in compared)
        mismatches = clips - matches
        mm_cids = [row["candidate_id"] for row in compared if row["baseline"][field] != row["rereview"][field]]
        mm_sources = sorted({row["source_id"] for row in compared if row["baseline"][field] != row["rereview"][field]})
        per_field[field] = {
            "compared_clips": clips,
            "compared_sources": sources,
            "exact_match_count": matches,
            "mismatch_count": mismatches,
            "agreement_rate": None if suppressed else round(matches / clips, 6),
            "ratio_suppressed": suppressed,
            "suppression_kind": suppression_kind,
            "suppression_reason": reason,
            "mismatch_candidate_ids": mm_cids,
            "mismatch_sources": mm_sources,
        }

    return {
        "compared_clips": clips,
        "compared_sources": sources,
        "compared_source_ids": source_ids,
        "compared_candidate_ids": [row["candidate_id"] for row in compared],
        "ratio_suppressed": suppressed,
        "suppression_kind": suppression_kind,
        "suppression_reason": reason,
        "all_11_exact_match_count": all_11_matches,
        "all_11_exact_match_rate": None if suppressed else round(all_11_matches / clips, 6),
        "per_field": per_field,
    }


def build_drift_diff(
    ctx: SnapshotContext,
    *,
    sample_path: Path | str,
    rereview_path: Path | str,
    baseline_reviews_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compare baseline confirmed labels against re-review labels with §3 low-source suppression."""
    sp = Path(sample_path)
    rp = Path(rereview_path)
    bp = Path(baseline_reviews_path) if baseline_reviews_path is not None else None

    sample_doc, sample_sha = _load_sample_file(sp)
    baseline_map, baseline_source, baseline_sha = _resolve_baseline_labels(sample_doc, ctx, bp)
    rereview_map, rereview_format, rereview_sha = _load_rereviews(rp, sample_doc, ctx)

    sample_cids = [item["candidate_id"] for item in sample_doc["samples"]]
    extra_rereview_ids = sorted(cid for cid in rereview_map if cid not in set(sample_cids))

    compared_rows: list[dict[str, Any]] = []
    missing_rereview_ids: list[str] = []
    mismatches: list[dict[str, Any]] = []

    for item in sample_doc["samples"]:
        cid = item["candidate_id"]
        rec = ctx.records.get(cid)
        if rec is None:
            raise InputError(f"sampled candidate {cid!r} missing from current manifest")
        if cid not in rereview_map:
            missing_rereview_ids.append(cid)
            continue
        base_flat = baseline_map[cid]
        rr_entry = rereview_map[cid]
        rr_flat = rr_entry["flat_labels"]
        field_diffs = []
        for field in FIELDS:
            if base_flat[field] != rr_flat[field]:
                mm = {
                    "candidate_id": cid,
                    "source_id": rec.source_id,
                    "role": rec.role,
                    "width_band": rec.width_band,
                    "field": field,
                    "baseline_value": base_flat[field],
                    "rereview_value": rr_flat[field],
                    "baseline_review_id": item.get("baseline_review_id"),
                    "rereview_id": rr_entry.get("rereview_id"),
                }
                mismatches.append(mm)
                field_diffs.append(field)
        compared_rows.append(
            {
                "candidate_id": cid,
                "source_id": rec.source_id,
                "role": rec.role,
                "width_band": rec.width_band,
                "baseline": base_flat,
                "rereview": rr_flat,
                "all_11_exact_match": len(field_diffs) == 0,
                "mismatch_fields": field_diffs,
            }
        )

    # Strictly enforce eval-subset.md §3: never pool ratios across width bands in overall;
    # report ratios ONLY inside individual width bands with sources >= 3.
    overall = _compute_agreement_block(compared_rows, suppress_cross_band=True)
    by_width_band = {
        wb: _compute_agreement_block([r for r in compared_rows if r["width_band"] == wb], suppress_cross_band=False)
        for wb in WIDTH_BANDS
    }

    return {
        "schema": DRIFT_DIFF_SCHEMA,
        "inputs": {
            **_inputs_metadata(ctx),
            "sample_path": str(sp.resolve()),
            "sample_sha256": sample_sha,
            "baseline_source": baseline_source,
            "baseline_reviews_sha256": baseline_sha,
            "rereview_path": str(rp.resolve()),
            "rereview_sha256": rereview_sha,
            "rereview_format": rereview_format,
        },
        "coverage": {
            "sampled_clips": len(sample_cids),
            "compared_clips": len(compared_rows),
            "compared_sources": overall["compared_sources"],
            "missing_rereview_count": len(missing_rereview_ids),
            "missing_rereview_ids": missing_rereview_ids,
            "extra_unmatched_rereview_ids": extra_rereview_ids,
        },
        "overall": overall,
        "by_width_band": by_width_band,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "policy_notes": [
            "Strictly enforces eval-subset.md §3: overall is counts-only (no cross-width-band pooled ratios); per-band ratios are null/suppressed whenever sources < 3 or clips == 0.",
            "When rereview_json is a full reviews.json store, selects the latest confirmed revision strictly after baseline_review_id (not masked by a subsequent draft).",
        ],
    }


def _fmt_agreement_cell(block_or_field: dict[str, Any], *, rate_key: str, match_key: str) -> str:
    clips = block_or_field["compared_clips"]
    matches = block_or_field[match_key]
    if block_or_field["ratio_suppressed"]:
        if block_or_field.get("suppression_kind") == "cross_band_pooling_forbidden":
            return f"{matches}/{clips}（仅报计数，不跨画幅档合并比例）"
        why = "片段数为 0" if clips == 0 else f"来源数 {block_or_field['compared_sources']} < 3"
        return f"{matches}/{clips}（不报比例：{why}）"
    rate = block_or_field[rate_key]
    return f"{matches}/{clips} ({rate * 100:.2f}%)"


def render_drift_diff_markdown(diff: dict[str, Any]) -> str:
    cov = diff["coverage"]
    overall = diff["overall"]
    lines = [
        "# 防漂移抽检差异报告",
        "",
        f"- **Schema**：`{diff['schema']}`",
        f"- **抽检清单**：`{diff['inputs']['sample_path']}`",
        f"- **基线来源**：`{diff['inputs']['baseline_source']}`",
        f"- **复核来源**：`{diff['inputs']['rereview_path']}`（格式 `{diff['inputs']['rereview_format']}`）",
        f"- **已比对**：`{cov['compared_clips']}/{cov['sampled_clips']}` 片段 / `{cov['compared_sources']}` 来源（缺复核 `{cov['missing_rereview_count']}` 条）",
        f"- **11 项全一致（总览仅计数）**：{_fmt_agreement_cell(overall, rate_key='all_11_exact_match_rate', match_key='all_11_exact_match_count')}",
        f"- **字段级分歧总数**：`{diff['mismatch_count']}`",
        "- **口径说明（`eval-subset.md` §3）**：总览严禁跨画幅档合并计算一致率；一致率仅在下方来源数 ≥ 3 的单个画幅档内给出。",
    ]
    if cov["missing_rereview_ids"]:
        lines.append(f"- **缺少复核的候选**：`{', '.join(cov['missing_rereview_ids'])}`")

    lines.extend(
        [
            "",
            "## 1. 逐字段计数总览（不跨画幅档合并比例）",
            "",
            "| 字段 | 一致 / 比对（仅计数） | 分歧数 | 分歧来源 |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for field in FIELDS:
        fm = overall["per_field"][field]
        lines.append(
            f"| `{field}` | {_fmt_agreement_cell(fm, rate_key='agreement_rate', match_key='exact_match_count')} | "
            f"{fm['mismatch_count']} | {', '.join(fm['mismatch_sources']) if fm['mismatch_sources'] else '—'} |"
        )

    lines.extend(["", "## 2. 分画幅档一致率（严守 `eval-subset.md` §3 小样本禁报比例）", ""])
    for wb in WIDTH_BANDS:
        b = diff["by_width_band"][wb]
        lines.append(
            f"### `{wb}`（片段 `{b['compared_clips']}`，来源 `{b['compared_sources']}`；"
            f"11 项全一致：{_fmt_agreement_cell(b, rate_key='all_11_exact_match_rate', match_key='all_11_exact_match_count')}）"
        )
        if b["ratio_suppressed"]:
            lines.append(
                f"- 仅报计数与个案：来源 `{', '.join(b['compared_source_ids']) or '无'}`；"
                f"片段 `{', '.join(b['compared_candidate_ids']) or '无'}`"
            )
        lines.extend(
            [
                "",
                "| 字段 | 一致 / 比对 | 分歧数 |",
                "| --- | --- | ---: |",
            ]
        )
        for field in FIELDS:
            fm = b["per_field"][field]
            lines.append(
                f"| `{field}` | {_fmt_agreement_cell(fm, rate_key='agreement_rate', match_key='exact_match_count')} | {fm['mismatch_count']} |"
            )
        lines.append("")

    lines.extend(["## 3. 逐条分歧明细", ""])
    if not diff["mismatches"]:
        lines.append("（无分歧条目）")
    else:
        lines.extend(
            [
                "| 候选 ID | 来源 | 角色 | 画幅档 | 字段 | 基线值 | 复核值 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for mm in diff["mismatches"]:
            lines.append(
                f"| `{mm['candidate_id']}` | `{mm['source_id']}` | `{mm['role']}` | `{mm['width_band']}` | "
                f"`{mm['field']}` | {mm['baseline_value']} | {mm['rereview_value']} |"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common_io_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project-root", default=str(REPO_ROOT), help="Project root directory (read-only)")
    parser.add_argument("--manifest", default=None, help="Optional override path to data/sub_video/manifest.json (read-only)")
    parser.add_argument("--reviews", default=None, help="Optional override path to reviews.json snapshot (read-only)")
    parser.add_argument("--exclusions", default=None, help="Optional override path to dev-exclusions.json (read-only)")
    parser.add_argument("--eval-test", default=None, help="Optional override path to eval-test-v1.json (read-only)")
    parser.add_argument("--output-dir", default=None, help="Optional output directory for standard JSON + Markdown outputs")
    parser.add_argument("--output-json", default=None, help="Optional explicit JSON output file path")
    parser.add_argument("--output-md", default=None, help="Optional explicit Markdown output file path")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing non-input output files")


def _emit_outputs(
    payload: dict[str, Any],
    markdown: str,
    *,
    args: argparse.Namespace,
    default_stem: str,
    project_root: Path,
    protected_inputs: frozenset[Path],
) -> None:
    json_path: Path | None = Path(args.output_json) if args.output_json else None
    md_path: Path | None = Path(args.output_md) if args.output_md else None
    if args.output_dir:
        out_dir = Path(args.output_dir)
        _safe_mkdir(out_dir, project_root=project_root)
        if json_path is None:
            json_path = out_dir / f"{default_stem}.json"
        if md_path is None:
            md_path = out_dir / f"{default_stem}.md"

    if json_path is None and md_path is None:
        sys.stdout.write(markdown)
        return

    if json_path is not None:
        safe_write_text(
            json_path,
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            project_root=project_root,
            protected_inputs=protected_inputs,
            overwrite=bool(args.overwrite),
        )
    if md_path is not None:
        safe_write_text(
            md_path,
            markdown,
            project_root=project_root,
            protected_inputs=protected_inputs,
            overwrite=bool(args.overwrite),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m script.five_label.subvideo_review.b3_coverage",
        description="Read-only B3 stratified coverage dashboard, pre queue recommender, and anti-drift re-check CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cov = sub.add_parser("coverage", help="Stratified coverage dashboard (clean dev vs DEC-007 excluded)")
    _add_common_io_args(p_cov)
    p_cov.add_argument("--fold", type=int, choices=(0, 1, 2), default=None, help="Target fold (default 0 unless --scope is set)")
    p_cov.add_argument("--split", choices=("train", "val", "all"), default=None, help="Target split (default train unless --scope is set)")
    p_cov.add_argument("--scope", choices=("all_clean_dev",), default=None, help="Inspect all clean dev clips across folds")

    p_rec = sub.add_parser("recommend-pre", help="Deterministic stratified unreviewed clean pre queue for fold_{k}_train")
    _add_common_io_args(p_rec)
    p_rec.add_argument("--fold", type=int, choices=(0, 1, 2), default=0, help="Target fold (default 0)")
    p_rec.add_argument("--split", default="train", help="Target split (must be 'train'; refuses val/test/all)")
    p_rec.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic RNG seed (default {DEFAULT_SEED})")
    budget = p_rec.add_mutually_exclusive_group(required=True)
    budget.add_argument("--add-count", type=int, default=None, help="Number of unreviewed clean pre clips to add")
    budget.add_argument("--target-pre-total", type=int, default=None, help="Target total confirmed clean pre clips in fold_{k}_train")
    p_rec.add_argument("--max-per-source", type=int, default=None, help="Optional cap on confirmed + recommended pre clips per source")

    p_ds = sub.add_parser("drift-sample", help="Deterministic stratified anti-drift re-review sample")
    _add_common_io_args(p_ds)
    p_ds.add_argument(
        "--scope",
        choices=("dev_clean", "fold_0_train", "fold_1_train", "fold_2_train", "all_confirmed"),
        default="dev_clean",
        help="Sampling pool over confirmed clips (default dev_clean; excludes test unless all_confirmed)",
    )
    p_ds.add_argument("--count", type=int, default=DEFAULT_DRIFT_COUNT, help=f"Sample count (default {DEFAULT_DRIFT_COUNT})")
    p_ds.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic RNG seed (default {DEFAULT_SEED})")
    p_ds.add_argument(
        "--blind",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Omit baseline labels from output sample & checklist (default: --blind)",
    )

    p_dd = sub.add_parser("drift-diff", help="Compare baseline confirmed labels vs re-review labels")
    _add_common_io_args(p_dd)
    p_dd.add_argument("--sample", required=True, help="Path to drift_sample.json generated by drift-sample")
    p_dd.add_argument("--rereview-json", required=True, help="Path to re-review JSON (full reviews.json or lightweight list/dict)")
    p_dd.add_argument("--baseline-reviews", default=None, help="Optional baseline reviews.json path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        ctx = load_snapshot(
            args.project_root,
            manifest_path=args.manifest,
            reviews_path=args.reviews,
            exclusions_path=args.exclusions,
            eval_test_path=args.eval_test,
        )
        protected = set(ctx.protected_inputs)
        if args.command == "coverage":
            payload = build_coverage_report(ctx, fold=args.fold, split=args.split, scope=args.scope)
            md = render_coverage_markdown(payload)
            stem = f"coverage_{payload['scope']['label']}"
        elif args.command == "recommend-pre":
            payload = build_recommend_pre(
                ctx,
                fold=args.fold,
                split=args.split,
                seed=args.seed,
                add_count=args.add_count,
                target_pre_total=args.target_pre_total,
                max_per_source=args.max_per_source,
            )
            md = render_recommend_pre_markdown(payload)
            stem = f"recommend_pre_fold_{args.fold}_train"
        elif args.command == "drift-sample":
            payload = build_drift_sample(
                ctx,
                scope=args.scope,
                count=args.count,
                seed=args.seed,
                blind=bool(args.blind),
            )
            md = render_drift_sample_markdown(payload)
            stem = "drift_sample"
        elif args.command == "drift-diff":
            sample_p = Path(args.sample)
            rereview_p = Path(args.rereview_json)
            if sample_p.exists():
                protected.add(sample_p.resolve())
            if rereview_p.exists():
                protected.add(rereview_p.resolve())
            if args.baseline_reviews and Path(args.baseline_reviews).exists():
                protected.add(Path(args.baseline_reviews).resolve())
            payload = build_drift_diff(
                ctx,
                sample_path=sample_p,
                rereview_path=rereview_p,
                baseline_reviews_path=args.baseline_reviews,
            )
            md = render_drift_diff_markdown(payload)
            stem = "drift_diff"
        else:
            raise InputError(f"unknown command: {args.command}")

        _emit_outputs(
            payload,
            md,
            args=args,
            default_stem=stem,
            project_root=ctx.app.root,
            protected_inputs=frozenset(protected),
        )
        return 0
    except (InputError, ReviewError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
