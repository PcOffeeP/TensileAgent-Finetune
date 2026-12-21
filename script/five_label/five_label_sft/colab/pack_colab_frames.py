"""Fail-closed portable L3 frame packager & verifier for Google Colab A100 SFT/eval.

Packs verified ``frames.py`` (``five-label-input-record/3``) L3 PNG frames and ``records.jsonl``
into a portable ``.tar.gz`` with cryptographic SHA-256 manifest, strictly enforcing DEC-007
(near-duplicate exclusions) and DEC-008 §5 (three-fold isolation & sealed ``eval-test-v1``
zero-touch red line):

- ``--pack-kind train``: ONLY clean Fold ``k`` training sources (``fold_{k}_train - DEC-007``).
  Refuses ANY ``fold_{k}_val``, ``test.json``, ``eval-dev-v1 ∩ fold_{k}_val``,
  ``eval-test-v1.json``, or ``dev-exclusions.json`` record.
- ``--pack-kind eval-dev-val``: ONLY ``eval-dev-v1 ∩ fold_{k}_val`` (29 clean val sources).
  Refuses ANY ``fold_{k}_train``, ``test.json``, ``eval-test-v1.json``, or ``dev-exclusions.json``
  record, and refuses any candidate outside ``eval-dev-v1 ∩ fold_{k}_val``.

Because ``frames.py`` records already store basename-only ``frames[i]["image"]`` filenames,
both ``script.five_label.five_label_sft.build_dataset`` and ``script.five_label.five_label_eval.infer`` consume an
unpacked archive directly via:
  - ``--frames-manifest <unpack_dir>/records.jsonl --frames-dir <unpack_dir>/frames``
  - ``--input-config <unpack_dir>/records.jsonl --frames-dir <unpack_dir>/frames``
"""
from __future__ import annotations

import argparse
import copy
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from typing import Any

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.exclusions import candidate_ids_sha256, load_candidate_selection
from script.five_label.five_label_eval.frames import (
    DEFAULT_RESIZE,
    RECORD_SCHEMA,
    SAMPLING_RULE,
    SHORT_CLIP_POLICY,
    compute_record_input_id,
    read_records,
    sample_frame_indices,
    verify_lineage,
)
from script.five_label.five_label_eval.score import decode_file

from ..constants import (
    COLAB_PACK_MANIFEST_SCHEMA,
    REPO_ROOT,
    SUPPORTED_FOLDS,
    SUPPORTED_NUM_FRAMES,
)
from ..data_guards import (
    FoldIsolationContext,
    assert_no_fold_leakage,
    assert_no_input_output_collision,
    assert_no_symlink_components,
    load_fold_isolation_context,
    safe_write_bytes,
    sha256_bytes,
    validate_fold,
    validate_safe_output_path,
    validate_safe_path_component,
)

SUPPORTED_PACK_KINDS = ("train", "eval-dev-val")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


WHOLE_SUBSET_REBIND_MAP: tuple[tuple[str, str], ...] = (
    ("eval_subset_id", "derived_from_eval_subset_id"),
    ("eval_subset_sha256", "derived_from_eval_subset_sha256"),
    ("candidate_ids_sha256", "derived_from_candidate_ids_sha256"),
)


def _sanitize_record_for_portable_pack(
    record: dict[str, Any],
    *,
    rebind_eval_subset: bool = False,
    derived_pack_scope: str | None = None,
) -> dict[str, Any]:
    """Strip host-local directory prefixes and optionally rebind whole-subset identity on derived fold slices.

    When ``rebind_eval_subset=True`` (used for fold-scoped packs), whole-subset fields such as
    ``eval_subset_id="eval-dev-v1"`` are removed from the derived record and preserved under
    ``derived_from_*`` provenance keys so downstream ``infer._resolve_and_verify_frozen_subset``
    never mistakes a 69/73/68-clip fold-val slice for the full 210-clip frozen subset.
    """
    cid = record.get("candidate_id")
    cloned = copy.deepcopy(record)

    # Belt-and-suspenders zero-touch guard against sealed eval-test-v1 metadata on any record.
    for test_key in ("eval_subset_id", "derived_from_eval_subset_id"):
        raw_val = cloned.get(test_key)
        if raw_val is not None:
            if not isinstance(raw_val, str) or not raw_val.strip():
                raise InputError(f"{cid!r}: record {test_key} must be a non-empty string when set, got {raw_val!r}")
            if raw_val.strip() == "eval-test-v1":
                raise InputError(
                    f"{cid!r}: LEAKAGE DETECTED — refusing record carrying sealed {test_key}='eval-test-v1'"
                )

    if rebind_eval_subset:
        for src_key, dst_key in WHOLE_SUBSET_REBIND_MAP:
            if src_key not in cloned:
                continue
            raw_val = cloned.pop(src_key)
            if raw_val is None:
                continue
            if not isinstance(raw_val, str) or not raw_val.strip():
                raise InputError(f"{cid!r}: record {src_key} must be a non-empty string when set, got {raw_val!r}")
            clean_val = raw_val.strip()
            existing_dst = cloned.get(dst_key)
            if existing_dst is not None and existing_dst != clean_val:
                raise InputError(
                    f"{cid!r}: conflicting provenance {src_key}={clean_val!r} != existing {dst_key}={existing_dst!r}"
                )
            cloned[dst_key] = clean_val
        if derived_pack_scope is not None:
            cloned["derived_pack_scope"] = derived_pack_scope

    media = cloned.get("media")
    if isinstance(media, dict) and isinstance(media.get("path"), str) and media["path"].strip():
        media["path"] = Path(media["path"]).name
    lineage_media = cloned.get("lineage_media")
    if isinstance(lineage_media, dict):
        for layer in ("l0", "l1", "l2"):
            entry = lineage_media.get(layer)
            if isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"].strip():
                entry["path"] = Path(entry["path"]).name
    # Fail-closed invariance proof: sanitization/rebinding must NEVER alter input_id or lineage.
    if compute_record_input_id(cloned) != record.get("input_id"):
        raise InputError(f"{cid!r}: internal error — portable sanitization altered input_id")
    if failures := verify_lineage(cloned):
        raise InputError(f"{cid!r}: portable sanitization broke verify_lineage: {failures}")
    return cloned


def rewrite_records_frame_paths(
    records_jsonl: Path | str,
    frames_dir: Path | str,
    *,
    output_jsonl: Path | str | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Verify every frame referenced in ``records_jsonl`` exists under ``frames_dir`` and optionally emit a clean copy.

    Note: ``build_dataset.py --frames-dir`` and ``infer.py --frames-dir`` resolve L3 PNGs directly
    at ``<frames_dir>/<candidate_id>/<frame["image"]>`` where ``frame["image"]`` is basename-only.
    This helper additionally ensures ``frames[i]["image"]`` is basename-only, re-verifies every
    PNG digest against ``frames_dir``, and preserves ``input_id`` verbatim.
    """
    rec_path = Path(records_jsonl)
    if rec_path.is_symlink() or not rec_path.is_file():
        raise InputError(f"missing non-symlink records JSONL: {rec_path}")
    f_root = Path(frames_dir)
    if f_root.is_symlink() or not f_root.is_dir():
        raise InputError(f"missing non-symlink frames_dir: {f_root}")
    resolved_root = f_root.resolve()

    rows = read_records(rec_path)
    if not rows:
        raise InputError(f"{rec_path}: records JSONL is empty")

    rewritten: list[dict[str, Any]] = []
    for row in rows:
        cid = validate_safe_path_component(row.get("candidate_id"), "candidate_id")
        if row.get("input_id") != compute_record_input_id(row):
            raise InputError(f"{cid}: record input_id mismatch against computed digest")
        if failures := verify_lineage(row):
            raise InputError(f"{cid}: verify_lineage failed: {' | '.join(failures)}")
        clip_dir_raw = f_root / cid
        if clip_dir_raw.is_symlink() or not clip_dir_raw.is_dir():
            raise InputError(f"{cid}: candidate frames directory missing or symlink: {clip_dir_raw}")
        clip_dir = clip_dir_raw.resolve()
        try:
            clip_dir.relative_to(resolved_root)
        except ValueError as exc:
            raise InputError(f"{cid}: candidate frames directory escapes frames_dir: {clip_dir}") from exc

        cleaned = _sanitize_record_for_portable_pack(row)
        raw_frames = cleaned.get("frames")
        if not isinstance(raw_frames, list) or not raw_frames:
            raise InputError(f"{cid}: missing frames list")
        for idx, frame in enumerate(raw_frames):
            if not isinstance(frame, dict):
                raise InputError(f"{cid}: frames[{idx}] must be object")
            img_raw = frame.get("image")
            if not isinstance(img_raw, str) or not img_raw.strip():
                raise InputError(f"{cid}: frames[{idx}].image missing")
            img_name = validate_safe_path_component(Path(img_raw).name, f"{cid}: frames[{idx}].image")
            frame["image"] = img_name
            png_raw = clip_dir / img_name
            if png_raw.is_symlink() or not png_raw.is_file():
                raise InputError(f"{cid}: L3 frame PNG missing or symlink: {png_raw}")
            png_resolved = png_raw.resolve()
            try:
                png_resolved.relative_to(clip_dir)
            except ValueError as exc:
                raise InputError(f"{cid}: L3 frame PNG escapes candidate directory: {png_resolved}") from exc
            data = png_resolved.read_bytes()
            if not data.startswith(PNG_MAGIC):
                raise InputError(f"{cid}: L3 frame is not a valid PNG: {png_resolved}")
            expected_sha = frame.get("sha256")
            if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
                raise InputError(f"{cid}: frames[{idx}].sha256 invalid")
            actual_sha = sha256_bytes(data)
            if actual_sha != expected_sha:
                raise InputError(
                    f"{cid}: L3 frame PNG sha256 mismatch for {png_resolved}: expected {expected_sha}, got {actual_sha}"
                )
        if compute_record_input_id(cleaned) != cleaned.get("input_id"):
            raise InputError(f"{cid}: rewritten record input_id mismatch")
        rewritten.append(cleaned)

    if output_jsonl is not None:
        out_path = Path(output_jsonl)
        assert_no_input_output_collision([out_path], [rec_path], context="rewrite_records_frame_paths")
        payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rewritten).encode("utf-8")
        safe_write_bytes(out_path, payload, overwrite=overwrite, label="rewritten_records_jsonl")
    return rewritten


def _assert_eval_dev_val_isolation(
    ctx: FoldIsolationContext,
    items: list[dict[str, Any]],
    *,
    context: str,
) -> dict[str, Any]:
    """Fail-closed isolation guard for ``eval-dev-v1 ∩ fold_{k}_val`` packs."""
    seen_cids: set[str] = set()
    exported_cids: set[str] = set()
    exported_sources: set[str] = set()
    for row in items:
        cid = row["candidate_id"]
        sid = row["source_id"]
        if cid in seen_cids:
            raise InputError(f"{context}: duplicate candidate_id {cid!r}")
        seen_cids.add(cid)
        exported_cids.add(cid)
        exported_sources.add(sid)

    # 1. DEC-007 exclusions (sources, sub-videos, isolated virtual videos).
    ctx.exclusions.assert_no_excluded(items, context=context)

    # 2. Sealed eval-test-v1 and fixed test.json zero-touch red line.
    test_src_overlap = sorted(exported_sources & ctx.test_sources)
    if test_src_overlap:
        raise InputError(f"{context}: LEAKAGE DETECTED — test.json sources present in eval-dev-val pack: {test_src_overlap}")
    eval_test_src_overlap = sorted(exported_sources & ctx.eval_test_sources)
    if eval_test_src_overlap:
        raise InputError(
            f"{context}: LEAKAGE DETECTED — eval-test-v1 sources present in eval-dev-val pack: {eval_test_src_overlap}"
        )
    eval_test_cid_overlap = sorted(exported_cids & ctx.eval_test_cids)
    if eval_test_cid_overlap:
        raise InputError(
            f"{context}: LEAKAGE DETECTED — eval-test-v1 candidates present in eval-dev-val pack: {eval_test_cid_overlap[:10]}"
        )

    # 3. Zero overlap with Fold k train sources.
    train_src_overlap = sorted(exported_sources & ctx.fold_train_sources)
    if train_src_overlap:
        raise InputError(
            f"{context}: LEAKAGE DETECTED — fold_{ctx.fold}_train sources present in eval-dev-val pack: {train_src_overlap}"
        )

    # 4. Every candidate MUST belong to eval-dev-v1 ∩ fold_{k}_val.
    outside_eval_val = sorted(exported_cids - ctx.eval_dev_fold_val_cids)
    if outside_eval_val:
        raise InputError(
            f"{context}: candidates outside eval-dev-v1 ∩ fold_{ctx.fold}_val: {outside_eval_val[:10]}"
        )

    for row in items:
        cid = row["candidate_id"]
        rc = ctx.review_candidates.get(cid)
        if rc is None:
            raise InputError(f"{context}:{cid}: unknown candidate_id absent from verified manifest")
        if row["source_id"] != rc["source_id"]:
            raise InputError(f"{context}:{cid}: source_id {row['source_id']!r} != manifest {rc['source_id']!r}")
        if rc["scope"] != "development" or rc["folds"].get(str(ctx.fold)) != "val":
            raise InputError(
                f"{context}:{cid}: manifest scope/fold mismatch "
                f"(scope={rc['scope']!r}, folds={rc['folds']!r}, expected fold {ctx.fold} val)"
            )

    return {
        "fold": ctx.fold,
        "pack_kind": "eval-dev-val",
        "eval_dev_fold_val_pool_count": len(ctx.eval_dev_fold_val_cids),
        "exported_source_count": len(exported_sources),
        "exported_candidate_count": len(exported_cids),
        "candidate_ids_sha256": candidate_ids_sha256(sorted(exported_cids)),
        "fold_train_source_overlap": 0,
        "test_source_overlap": 0,
        "eval_test_v1_source_overlap": 0,
        "eval_test_v1_candidate_overlap": 0,
        "dec007_excluded_overlap": 0,
    }


def _atomic_write_tar_gz(
    output_path: Path,
    members: list[tuple[str, bytes]],
    *,
    overwrite: bool,
) -> None:
    validate_safe_output_path(output_path, label="output_tar_gz")
    assert_no_symlink_components(output_path, label="output_tar_gz")
    if output_path.exists() and not overwrite:
        raise InputError(f"refusing to overwrite existing output archive (pass --overwrite): {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_symlink_components(output_path, label="output_tar_gz")
    validate_safe_output_path(output_path, label="output_tar_gz")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6, format=tarfile.PAX_FORMAT) as tf:
        for arcname, payload in members:
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            info.mode = 0o644
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(payload))
    safe_write_bytes(output_path, buf.getvalue(), overwrite=overwrite, label="colab_pack_tar_gz")


def pack_colab_frames(
    *,
    fold: int,
    frames_manifest: Path | str,
    frames_dir: Path | str,
    output_tar_gz: Path | str,
    pack_kind: str = "train",
    num_frames: int | None = None,
    candidate_ids: list[str] | None = None,
    repo_root: Path = REPO_ROOT,
    manifest_path: Path | None = None,
    reviews_path: Path | None = None,
    exclusions_path: Path | None = None,
    eval_dev_path: Path | None = None,
    eval_test_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build a fail-closed, leakage-free portable ``.tar.gz`` L3 frame pack for Colab."""
    fold = validate_fold(fold)
    if pack_kind not in SUPPORTED_PACK_KINDS:
        raise InputError(f"pack_kind must be one of {SUPPORTED_PACK_KINDS}, got {pack_kind!r}")
    if num_frames is not None and (isinstance(num_frames, bool) or num_frames not in SUPPORTED_NUM_FRAMES):
        raise InputError(f"num_frames must be one of {SUPPORTED_NUM_FRAMES}, got {num_frames!r}")

    rec_path = Path(frames_manifest)
    if rec_path.is_symlink() or not rec_path.is_file():
        raise InputError(f"missing non-symlink --frames-manifest: {rec_path}")
    f_dir = Path(frames_dir)
    if f_dir.is_symlink() or not f_dir.is_dir():
        raise InputError(f"missing non-symlink --frames-dir: {f_dir}")
    out_path = Path(output_tar_gz)
    if not str(out_path).endswith(".tar.gz"):
        raise InputError(f"output archive path must end with '.tar.gz', got {out_path!r}")
    validate_safe_output_path(out_path, label="output_tar_gz")
    assert_no_symlink_components(out_path, label="output_tar_gz")

    ctx = load_fold_isolation_context(
        fold,
        repo_root=repo_root,
        manifest_path=manifest_path,
        reviews_path=reviews_path,
        exclusions_path=exclusions_path,
        eval_dev_path=eval_dev_path,
        eval_test_path=eval_test_path,
    )

    raw_rows = read_records(rec_path)
    if not raw_rows:
        raise InputError(f"{rec_path}: frames manifest is empty")

    by_cid: dict[str, dict[str, Any]] = {}
    for lineno, row in enumerate(raw_rows, 1):
        cid = validate_safe_path_component(row.get("candidate_id"), f"{rec_path}:{lineno}.candidate_id")
        if cid in by_cid:
            raise InputError(f"{rec_path}:{lineno}: duplicate candidate_id {cid!r}")
        by_cid[cid] = row

    if candidate_ids is not None:
        if not isinstance(candidate_ids, list) or not candidate_ids:
            raise InputError("candidate_ids must be a non-empty list")
        seen_req: set[str] = set()
        selected_cids: list[str] = []
        for cid in candidate_ids:
            cid_safe = validate_safe_path_component(cid, "candidate_id")
            if cid_safe in seen_req:
                raise InputError(f"duplicate candidate_id in selection: {cid_safe!r}")
            if cid_safe not in by_cid:
                raise InputError(f"selected candidate_id missing from {rec_path}: {cid_safe!r}")
            seen_req.add(cid_safe)
            selected_cids.append(cid_safe)
        selected_cids = sorted(selected_cids)
    else:
        selected_cids = sorted(by_cid.keys())

    # Resolve source_id/source_type from verified manifest & run strict DEC-007 + DEC-008 §5 isolation.
    isolation_items: list[dict[str, Any]] = []
    for cid in selected_cids:
        rc = ctx.review_candidates.get(cid)
        manifest_row = ctx.manifest_by_id.get(cid)
        if rc is None or manifest_row is None:
            raise InputError(f"colab_pack: unknown candidate_id absent from verified manifest: {cid!r}")
        isolation_items.append(
            {
                "candidate_id": cid,
                "source_id": rc["source_id"],
                "source_type": rc["source_type"],
            }
        )

    if pack_kind == "train":
        isolation_checks = assert_no_fold_leakage(
            ctx,
            isolation_items,
            context=f"colab_pack_fold_{fold}_train",
        )
    else:
        isolation_checks = _assert_eval_dev_val_isolation(
            ctx,
            isolation_items,
            context=f"colab_pack_fold_{fold}_eval_dev_val",
        )

    resolved_root = f_dir.resolve()
    detected_num_frames: int | None = num_frames
    sanitized_records: list[dict[str, Any]] = []
    frame_members: list[tuple[str, bytes]] = []
    frame_sha256s: dict[str, str] = {}
    input_files_for_collision: list[Path] = [rec_path]
    derived_from_subset_ids: set[str] = set()
    derived_from_subset_shas: set[str] = set()
    derived_from_cids_shas: set[str] = set()
    rebound_any_subset = False
    derived_scope = f"fold_{fold}_{pack_kind}"

    for cid in selected_cids:
        record = by_cid[cid]
        manifest_row = ctx.manifest_by_id[cid]
        rc = ctx.review_candidates[cid]

        if record.get("record_schema") != RECORD_SCHEMA:
            raise InputError(f"{cid}: record_schema {record.get('record_schema')!r} != {RECORD_SCHEMA!r}")
        if record.get("manifest_sha256") != ctx.manifest_sha256:
            raise InputError(
                f"{cid}: record manifest_sha256 {record.get('manifest_sha256')!r} != {ctx.manifest_sha256!r}"
            )
        if record.get("clip_sha256") != rc["clip_sha256"]:
            raise InputError(
                f"{cid}: record clip_sha256 {record.get('clip_sha256')!r} != manifest {rc['clip_sha256']!r}"
            )
        recorded_input_id = record.get("input_id")
        if not isinstance(recorded_input_id, str) or not recorded_input_id.startswith("input@sha256:"):
            raise InputError(f"{cid}: record missing valid input_id")
        if recorded_input_id != compute_record_input_id(record):
            raise InputError(f"{cid}: record input_id mismatch against computed digest")
        if failures := verify_lineage(record):
            raise InputError(f"{cid}: frames.verify_lineage failed: {' | '.join(failures)}")

        sampling = record.get("sampling")
        if not isinstance(sampling, dict):
            raise InputError(f"{cid}: record missing sampling metadata")
        rec_k = sampling.get("target_frame_count")
        if isinstance(rec_k, bool) or rec_k not in SUPPORTED_NUM_FRAMES:
            raise InputError(f"{cid}: unsupported sampling.target_frame_count={rec_k!r}; expected {SUPPORTED_NUM_FRAMES}")
        if detected_num_frames is None:
            detected_num_frames = rec_k
        elif rec_k != detected_num_frames:
            raise InputError(
                f"{cid}: mixed target_frame_count in pack ({rec_k} != expected {detected_num_frames})"
            )
        expected_sampling = {
            "sampling_rule": SAMPLING_RULE,
            "target_frame_count": detected_num_frames,
            "short_clip_policy": SHORT_CLIP_POLICY,
            "resize": DEFAULT_RESIZE,
        }
        actual_sampling = {k: sampling.get(k) for k in expected_sampling}
        if actual_sampling != expected_sampling:
            raise InputError(f"{cid}: sampling policy {actual_sampling!r} != required {expected_sampling!r}")

        raw_frames = record.get("frames")
        if not isinstance(raw_frames, list) or len(raw_frames) != detected_num_frames:
            raise InputError(f"{cid}: expected exactly {detected_num_frames} frames in record")
        ordered = sorted(
            raw_frames,
            key=lambda item: item.get("display_order", -1) if isinstance(item, dict) else -1,
        )
        media_block = manifest_row.get("output", {}).get("media")
        if isinstance(media_block, dict) and isinstance(media_block.get("total_frames"), int):
            expected_indices = sample_frame_indices(media_block["total_frames"], detected_num_frames)
            actual_indices = [item.get("clip_frame_index") if isinstance(item, dict) else None for item in ordered]
            if actual_indices != expected_indices:
                raise InputError(
                    f"{cid}: clip_frame_index sequence {actual_indices} != {expected_indices}"
                )

        clip_dir_raw = f_dir / cid
        if clip_dir_raw.is_symlink() or not clip_dir_raw.is_dir():
            raise InputError(f"{cid}: candidate frame directory missing or symlink: {clip_dir_raw}")
        clip_dir = clip_dir_raw.resolve()
        try:
            clip_dir.relative_to(resolved_root)
        except ValueError as exc:
            raise InputError(f"{cid}: candidate frame directory escapes frames_dir: {clip_dir}") from exc

        seen_imgs: set[str] = set()
        for expected_order, frame in enumerate(ordered):
            if not isinstance(frame, dict):
                raise InputError(f"{cid}: frames[{expected_order}] must be object")
            if frame.get("display_order") != expected_order:
                raise InputError(f"{cid}: frames display_order must be contiguous 0..{detected_num_frames - 1}")
            img_name = validate_safe_path_component(frame.get("image"), f"{cid}: frames[{expected_order}].image")
            if img_name in seen_imgs:
                raise InputError(f"{cid}: duplicate frame image filename {img_name!r}")
            seen_imgs.add(img_name)
            expected_sha = frame.get("sha256")
            if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
                raise InputError(f"{cid}: frames[{expected_order}].sha256 missing or invalid")

            raw_img = clip_dir / img_name
            if raw_img.is_symlink() or not raw_img.is_file():
                raise InputError(f"{cid}: L3 frame PNG missing or symlink: {raw_img}")
            resolved_img = raw_img.resolve()
            try:
                resolved_img.relative_to(clip_dir)
            except ValueError as exc:
                raise InputError(f"{cid}: L3 frame PNG escapes candidate directory: {resolved_img}") from exc
            png_bytes = resolved_img.read_bytes()
            if not png_bytes.startswith(PNG_MAGIC):
                raise InputError(f"{cid}: L3 frame is not a valid PNG: {resolved_img}")
            actual_sha = sha256_bytes(png_bytes)
            if actual_sha != expected_sha:
                raise InputError(
                    f"{cid}: L3 frame PNG sha256 mismatch for {resolved_img}: expected {expected_sha}, got {actual_sha}"
                )

            arcname = f"frames/{cid}/{img_name}"
            frame_members.append((arcname, png_bytes))
            frame_sha256s[arcname] = actual_sha
            input_files_for_collision.append(resolved_img)

        if any(record.get(k) is not None for k, _ in WHOLE_SUBSET_REBIND_MAP):
            rebound_any_subset = True
        sanitized = _sanitize_record_for_portable_pack(
            record,
            rebind_eval_subset=True,
            derived_pack_scope=derived_scope,
        )
        if isinstance(sanitized.get("derived_from_eval_subset_id"), str):
            derived_from_subset_ids.add(sanitized["derived_from_eval_subset_id"])
        if isinstance(sanitized.get("derived_from_eval_subset_sha256"), str):
            derived_from_subset_shas.add(sanitized["derived_from_eval_subset_sha256"])
        if isinstance(sanitized.get("derived_from_candidate_ids_sha256"), str):
            derived_from_cids_shas.add(sanitized["derived_from_candidate_ids_sha256"])
        sanitized_records.append(sanitized)

    assert detected_num_frames is not None
    assert_no_input_output_collision([out_path], input_files_for_collision, context="pack_colab_frames")

    records_bytes = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for row in sanitized_records
    ).encode("utf-8")
    records_sha = sha256_bytes(records_bytes)

    pack_manifest: dict[str, Any] = {
        "schema": COLAB_PACK_MANIFEST_SCHEMA,
        "pack_kind": pack_kind,
        "fold": fold,
        "derived_pack_scope": derived_scope,
        "num_frames": detected_num_frames,
        "manifest_sha256": ctx.manifest_sha256,
        "record_count": len(sanitized_records),
        "source_count": isolation_checks["exported_source_count"],
        "frame_file_count": len(frame_members),
        "candidate_ids": selected_cids,
        "candidate_ids_sha256": candidate_ids_sha256(selected_cids),
        "records_jsonl_sha256": records_sha,
        "frame_sha256s": dict(sorted(frame_sha256s.items())),
        "isolation_checks": isolation_checks,
        "source_eval_subset_provenance": {
            "rebound_whole_subset_identity": rebound_any_subset,
            "derived_from_eval_subset_ids": sorted(derived_from_subset_ids),
            "derived_from_eval_subset_sha256s": sorted(derived_from_subset_shas),
            "derived_from_candidate_ids_sha256s": sorted(derived_from_cids_shas),
        },
        "layout": {
            "records_jsonl": "records.jsonl",
            "frames_dir": "frames",
        },
        "usage_note": (
            "Unpack via `python -m script.five_label.five_label_sft.colab.pack_colab_frames --unpack <tar.gz> --dest-dir <dir>` "
            "then pass `--frames-manifest <dir>/records.jsonl --frames-dir <dir>/frames` to build_dataset.py "
            "(or `--input-config <dir>/records.jsonl --frames-dir <dir>/frames` to infer.py)."
        ),
    }
    manifest_bytes = (json.dumps(pack_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")

    all_members: list[tuple[str, bytes]] = [
        ("pack_manifest.json", manifest_bytes),
        ("records.jsonl", records_bytes),
        *sorted(frame_members, key=lambda pair: pair[0]),
    ]
    _atomic_write_tar_gz(out_path, all_members, overwrite=overwrite)
    return pack_manifest


def unpack_colab_pack(
    archive_path: Path | str,
    dest_dir: Path | str,
    *,
    expected_pack_kind: str | None = None,
    expected_fold: int | None = None,
    expected_num_frames: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Safely unpack and cryptographically verify a portable Colab L3 frame pack."""
    tar_path = Path(archive_path)
    if tar_path.is_symlink() or not tar_path.is_file():
        raise InputError(f"missing non-symlink pack archive: {tar_path}")
    dest = Path(dest_dir)
    validate_safe_output_path(dest, label="dest_dir")
    assert_no_symlink_components(dest, label="dest_dir")
    if dest.exists() and not dest.is_dir():
        raise InputError(f"dest_dir exists as non-directory file: {dest}")
    if dest.exists() and any(dest.iterdir()) and not overwrite:
        raise InputError(f"refusing to unpack into non-empty dest_dir (pass --overwrite): {dest}")

    extracted_blobs: dict[str, bytes] = {}
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            if not member.isfile() or member.issym() or member.islnk():
                raise InputError(f"{tar_path}: refusing non-regular/link tar member {name!r}")
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
                raise InputError(f"{tar_path}: refusing unsafe tar member path {name!r}")
            if name in extracted_blobs:
                raise InputError(f"{tar_path}: duplicate tar member {name!r}")
            handle = tf.extractfile(member)
            if handle is None:
                raise InputError(f"{tar_path}: unreadable tar member {name!r}")
            extracted_blobs[name] = handle.read()

    if "pack_manifest.json" not in extracted_blobs or "records.jsonl" not in extracted_blobs:
        raise InputError(f"{tar_path}: missing required pack_manifest.json or records.jsonl")

    manifest = decode_file(extracted_blobs["pack_manifest.json"].decode("utf-8"), f"{tar_path}:pack_manifest.json")
    if not isinstance(manifest, dict) or manifest.get("schema") != COLAB_PACK_MANIFEST_SCHEMA:
        raise InputError(f"{tar_path}: invalid pack_manifest.json schema")
    if expected_pack_kind is not None and manifest.get("pack_kind") != expected_pack_kind:
        raise InputError(
            f"{tar_path}: pack_kind={manifest.get('pack_kind')!r} != expected {expected_pack_kind!r}"
        )
    if expected_fold is not None and manifest.get("fold") != expected_fold:
        raise InputError(f"{tar_path}: fold={manifest.get('fold')!r} != expected {expected_fold!r}")
    if expected_num_frames is not None and manifest.get("num_frames") != expected_num_frames:
        raise InputError(
            f"{tar_path}: num_frames={manifest.get('num_frames')!r} != expected {expected_num_frames!r}"
        )

    actual_rec_sha = sha256_bytes(extracted_blobs["records.jsonl"])
    if actual_rec_sha != manifest.get("records_jsonl_sha256"):
        raise InputError(
            f"{tar_path}: records.jsonl sha256 mismatch (expected {manifest.get('records_jsonl_sha256')!r}, got {actual_rec_sha!r})"
        )

    expected_frames = manifest.get("frame_sha256s")
    if not isinstance(expected_frames, dict) or not expected_frames:
        raise InputError(f"{tar_path}: pack_manifest.json missing non-empty frame_sha256s")

    expected_member_names = {"pack_manifest.json", "records.jsonl", *expected_frames.keys()}
    actual_member_names = set(extracted_blobs.keys())
    if actual_member_names != expected_member_names:
        extra = sorted(actual_member_names - expected_member_names)
        missing = sorted(expected_member_names - actual_member_names)
        raise InputError(f"{tar_path}: archive member mismatch (extra={extra[:5]}, missing={missing[:5]})")

    for rel_path, expected_sha in expected_frames.items():
        parts = Path(rel_path).parts
        if len(parts) != 3 or parts[0] != "frames":
            raise InputError(f"{tar_path}: unexpected frame archive path {rel_path!r}")
        validate_safe_path_component(parts[1], "candidate_id")
        validate_safe_path_component(parts[2], "frame_image")
        blob = extracted_blobs[rel_path]
        if not blob.startswith(PNG_MAGIC):
            raise InputError(f"{tar_path}: {rel_path} is not a valid PNG")
        actual_sha = sha256_bytes(blob)
        if actual_sha != expected_sha:
            raise InputError(f"{tar_path}: {rel_path} sha256 mismatch (expected {expected_sha}, got {actual_sha})")

    dest.mkdir(parents=True, exist_ok=True)
    for rel_path in sorted(extracted_blobs):
        target = dest / rel_path
        safe_write_bytes(target, extracted_blobs[rel_path], overwrite=overwrite, label=rel_path)

    # Re-verify records.jsonl against unpacked frames/ on disk, and verify no stale whole-subset
    # eval_subset_id remains on fold-scoped records (prevents infer.py 210 vs 69/73/68 rejection).
    verified_rows = rewrite_records_frame_paths(dest / "records.jsonl", dest / "frames")
    for row in verified_rows:
        if row.get("eval_subset_id") is not None:
            raise InputError(
                f"{tar_path}: unpacked fold-scoped record {row.get('candidate_id')!r} still carries whole-subset "
                f"eval_subset_id={row.get('eval_subset_id')!r}; repack with pack_colab_frames.py"
            )
    return {
        "verified": True,
        "dest_dir": str(dest.resolve()),
        "records_jsonl": str((dest / "records.jsonl").resolve()),
        "frames_dir": str((dest / "frames").resolve()),
        "pack_manifest": manifest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unpack", help="Unpack & SHA-256 verify an existing portable Colab .tar.gz pack")
    parser.add_argument("--dest-dir", help="Destination directory for --unpack")
    parser.add_argument("--fold", type=int, choices=SUPPORTED_FOLDS, help="CV fold (0, 1, or 2)")
    parser.add_argument(
        "--pack-kind",
        choices=SUPPORTED_PACK_KINDS,
        default=None,
        help="Pack scope: 'train' (clean fold_k_train, default when packing) or 'eval-dev-val' (eval-dev-v1 ∩ fold_k_val)",
    )
    parser.add_argument("--frames-manifest", help="Verified frames.py records_*.jsonl")
    parser.add_argument("--frames-dir", help="Directory containing <candidate_id>/frame_*.png")
    parser.add_argument("--output", help="Output portable .tar.gz archive path")
    parser.add_argument("--num-frames", type=int, choices=SUPPORTED_NUM_FRAMES, help="Expected frame count per clip (8 or 16)")
    parser.add_argument(
        "--candidate-ids",
        help="Optional JSON array (or frozen eval-subset JSON) selecting a subset of candidates (still strictly isolation-checked)",
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root (default: current repo)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output archive or destination files")
    args = parser.parse_args(argv)

    try:
        if args.unpack:
            if not args.dest_dir:
                raise InputError("--unpack requires --dest-dir")
            res = unpack_colab_pack(
                args.unpack,
                args.dest_dir,
                expected_pack_kind=args.pack_kind,
                expected_fold=args.fold,
                expected_num_frames=args.num_frames,
                overwrite=args.overwrite,
            )
            pm = res["pack_manifest"]
            print(
                f"OK: unpacked & verified {pm['pack_kind']} fold_{pm['fold']} ({pm['num_frames']}f, "
                f"{pm['record_count']} records, {pm['frame_file_count']} PNGs) -> {res['dest_dir']}"
            )
            return 0

        missing = [
            flag
            for flag, val in (
                ("--fold", args.fold),
                ("--frames-manifest", args.frames_manifest),
                ("--frames-dir", args.frames_dir),
                ("--output", args.output),
            )
            if val is None
        ]
        if missing:
            raise InputError(f"missing required arguments: {', '.join(missing)}")

        selected_ids = None
        if args.candidate_ids:
            selected_ids = load_candidate_selection(args.candidate_ids).candidate_ids

        manifest = pack_colab_frames(
            fold=args.fold,
            frames_manifest=args.frames_manifest,
            frames_dir=args.frames_dir,
            output_tar_gz=args.output,
            pack_kind=args.pack_kind or "train",
            num_frames=args.num_frames,
            candidate_ids=selected_ids,
            repo_root=Path(args.repo_root),
            overwrite=args.overwrite,
        )
        print(
            f"Wrote {args.output} (pack_kind={manifest['pack_kind']}, fold={manifest['fold']}, "
            f"num_frames={manifest['num_frames']}, records={manifest['record_count']}, "
            f"sources={manifest['source_count']}, pngs={manifest['frame_file_count']}, "
            f"cids_sha256={manifest['candidate_ids_sha256'][:12]}...)"
        )
        return 0
    except (InputError, ValueError, OSError, UnicodeError, tarfile.TarError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
