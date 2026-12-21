"""Unit tests for portable Colab L3 frame packager, leakage guards, and Colab notebooks."""
from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import struct
import tarfile
from typing import Any
import zlib

import pytest

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.frames import (
    CLIP_TO_MODEL_INPUT,
    DEFAULT_RESIZE,
    RECORD_SCHEMA,
    SAMPLING_RULE,
    SHORT_CLIP_POLICY,
    compute_record_input_id,
    sample_frame_indices,
)
from script.five_label.five_label_sft.colab.pack_colab_frames import (
    main as pack_main,
    pack_colab_frames,
    rewrite_records_frame_paths,
    unpack_colab_pack,
)
from script.five_label.five_label_sft.constants import (
    COLAB_PACK_MANIFEST_SCHEMA,
    LLAMAFACTORY_PINNED_COMMIT,
    REPO_ROOT,
)
from script.five_label.five_label_sft.data_guards import load_fold_isolation_context


def _make_png(width: int, height: int, seed: int) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes([(seed * 17) & 0xFF, (seed * 31) & 0xFF, (seed * 53) & 0xFF]) * width
    idat = zlib.compress(row * height, level=1)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_verified_record_and_pngs(
    frames_dir: Path,
    *,
    ctx: Any,
    cid: str,
    num_frames: int,
) -> dict[str, Any]:
    manifest_row = ctx.manifest_by_id[cid]
    rc = ctx.review_candidates[cid]
    media = manifest_row["output"]["media"]
    width = int(media["width"])
    height = int(media["height"])
    total_frames = int(media["total_frames"])
    fps = float(media["fps"])
    clip_sha = rc["clip_sha256"]
    indices = sample_frame_indices(total_frames, num_frames)

    clip_dir = frames_dir / cid
    clip_dir.mkdir(parents=True, exist_ok=True)
    frame_entries: list[dict[str, Any]] = []
    c2m = {**CLIP_TO_MODEL_INPUT, "target_frame_count": num_frames}
    for order, clip_idx in enumerate(indices):
        img_name = f"frame_{order + 1:03d}.png"
        png_bytes = _make_png(4, 4, order + 1)
        (clip_dir / img_name).write_bytes(png_bytes)
        frame_entries.append(
            {
                "display_order": order,
                "decode_order": order,
                "clip_frame_index": clip_idx,
                "roi_frame_index": None,
                "original_source_frame_index": None,
                "is_anchor": False,
                "anchor_ref": None,
                "media_role": "clip",
                "image": img_name,
                "pts_seconds": round(clip_idx / fps, 6),
                "width": width,
                "height": height,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "frame_index_mapping": {
                    "clip_to_model_input": dict(c2m),
                    "clip_to_roi": {"kind": "unverified", "offset": None, "reason": "synthetic unit test"},
                    "roi_to_original": {
                        "kind": "unverified",
                        "offset": None,
                        "method": "unverified",
                        "reason": "synthetic unit test",
                    },
                },
            }
        )

    l0_sha = "a" * 64
    l1_sha = "b" * 64
    record: dict[str, Any] = {
        "record_schema": RECORD_SCHEMA,
        "candidate_id": cid,
        "clip_sha256": clip_sha,
        "manifest_sha256": ctx.manifest_sha256,
        "input_id": "",
        "frame_count_convention": "decoded",
        "sampling": {
            "sampling_rule": SAMPLING_RULE,
            "target_frame_count": num_frames,
            "short_clip_policy": SHORT_CLIP_POLICY,
            "resize": DEFAULT_RESIZE,
        },
        "verification": {
            "verdict_id": "unverified",
            "method": "unverified",
            "evidence_sha256": None,
            "checked_at": "2026-11-28T00:00:00+00:00",
            "conditions": {"explicit_pairs": [False, False, False], "source_replay": [False, False, False]},
            "failed_conditions": ["replay_unverified"],
        },
        "lineage_check": "pass",
        "media": {
            "role": "clip",
            "path": f"/Users/local_dev/private/{cid}.mp4",
            "sha256": clip_sha,
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "size_bucket": "w_le_200" if width <= 200 else "w_200_400" if width < 400 else "w_gt_400",
            "size_bucket_source": "width_rule_le200_lt400",
        },
        "lineage_media": {
            "l0": {
                "role": "source_video",
                "path": f"/Users/local_dev/private/src/{rc['source_id']}.mp4",
                "sha256": l0_sha,
                "declared_sha256": l0_sha,
                "total_frames": total_frames + 100,
                "total_frames_source": "decoded",
            },
            "l1": {
                "role": "roi_video",
                "path": f"/Users/local_dev/private/roi/{rc['source_id']}.mp4",
                "sha256": l1_sha,
                "declared_sha256": l1_sha,
                "total_frames": total_frames + 100,
                "total_frames_source": "decoded",
            },
            "l2": {
                "role": "sub_video",
                "path": f"/Users/local_dev/private/sub/{cid}.mp4",
                "sha256": clip_sha,
                "declared_sha256": clip_sha,
                "total_frames": total_frames,
                "total_frames_source": "decoded",
            },
        },
        "frames": frame_entries,
    }
    record["input_id"] = compute_record_input_id(record)
    return record


def _write_records_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def _pick_representative_cids(ctx: Any) -> dict[str, str]:
    train_cid = next(
        cid
        for cid, rc in sorted(ctx.review_candidates.items())
        if rc["scope"] == "development"
        and rc["folds"].get(str(ctx.fold)) == "train"
        and rc["source_id"] in ctx.clean_train_sources
    )
    val_cid = sorted(ctx.eval_dev_fold_val_cids)[0]
    test_cid = sorted(ctx.eval_test_cids)[0]
    dec007_cid = next(
        cid
        for cid, rc in sorted(ctx.review_candidates.items())
        if ctx.exclusions.is_excluded(candidate_id=cid, source_id=rc["source_id"], source_type=rc["source_type"])
    )
    return {
        "train": train_cid,
        "val": val_cid,
        "eval_test": test_cid,
        "dec007": dec007_cid,
    }


def test_pack_and_unpack_train_and_eval_dev_val_roundtrip(tmp_path: Path) -> None:
    ctx = load_fold_isolation_context(0, repo_root=REPO_ROOT)
    cids = _pick_representative_cids(ctx)

    # 1. Clean Fold 0 train pack (16f) -> pack, verify sanitized paths & input_id, unpack & re-verify.
    train_frames = tmp_path / "src_train_16f"
    train_rec = _make_verified_record_and_pngs(train_frames, ctx=ctx, cid=cids["train"], num_frames=16)
    train_manifest_jsonl = _write_records_jsonl(tmp_path / "train_records.jsonl", [train_rec])
    train_tar = tmp_path / "fold0_train_16f.tar.gz"

    pm = pack_colab_frames(
        fold=0,
        frames_manifest=train_manifest_jsonl,
        frames_dir=train_frames,
        output_tar_gz=train_tar,
        pack_kind="train",
        num_frames=16,
    )
    assert pm["schema"] == COLAB_PACK_MANIFEST_SCHEMA
    assert pm["pack_kind"] == "train"
    assert pm["fold"] == 0
    assert pm["num_frames"] == 16
    assert pm["candidate_ids"] == [cids["train"]]
    assert pm["frame_file_count"] == 16
    assert pm["isolation_checks"]["fold_val_source_overlap"] == 0
    assert pm["isolation_checks"]["eval_test_v1_candidate_overlap"] == 0
    assert pm["isolation_checks"]["dec007_excluded_overlap"] == 0

    unpack_dir = tmp_path / "unpacked_train"
    rc = pack_main(
        [
            "--unpack", str(train_tar),
            "--dest-dir", str(unpack_dir),
            "--pack-kind", "train",
            "--fold", "0",
            "--num-frames", "16",
        ]
    )
    assert rc == 0
    unpacked_rows = [
        json.loads(line)
        for line in (unpack_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(unpacked_rows) == 1
    assert unpacked_rows[0]["input_id"] == train_rec["input_id"]
    # Host private directory prefix was stripped cleanly.
    assert "/Users/local_dev/" not in unpacked_rows[0]["media"]["path"]
    assert "/Users/local_dev/" not in unpacked_rows[0]["lineage_media"]["l0"]["path"]

    # rewrite_records_frame_paths validates unpacked frames and preserves input_id.
    rewritten = rewrite_records_frame_paths(
        unpack_dir / "records.jsonl",
        unpack_dir / "frames",
        output_jsonl=tmp_path / "rewritten.jsonl",
    )
    assert rewritten[0]["input_id"] == train_rec["input_id"]

    # Unpacking with wrong expected fold or pack_kind fails closed.
    with pytest.raises(InputError, match="fold=0 != expected 1"):
        unpack_colab_pack(train_tar, tmp_path / "bad_fold_unpack", expected_fold=1)
    with pytest.raises(InputError, match="pack_kind='train' != expected 'eval-dev-val'"):
        unpack_colab_pack(train_tar, tmp_path / "bad_kind_unpack", expected_pack_kind="eval-dev-val")

    # 2. Clean eval-dev-v1 ∩ fold_0_val pack (8f) -> pack & unpack.
    val_frames = tmp_path / "src_val_8f"
    val_rec = _make_verified_record_and_pngs(val_frames, ctx=ctx, cid=cids["val"], num_frames=8)
    val_manifest_jsonl = _write_records_jsonl(tmp_path / "val_records.jsonl", [val_rec])
    val_tar = tmp_path / "fold0_eval_val_8f.tar.gz"
    val_pm = pack_colab_frames(
        fold=0,
        frames_manifest=val_manifest_jsonl,
        frames_dir=val_frames,
        output_tar_gz=val_tar,
        pack_kind="eval-dev-val",
        num_frames=8,
    )
    assert val_pm["pack_kind"] == "eval-dev-val"
    assert val_pm["candidate_ids"] == [cids["val"]]
    assert val_pm["isolation_checks"]["fold_train_source_overlap"] == 0
    assert val_pm["isolation_checks"]["eval_test_v1_candidate_overlap"] == 0
    unpacked_val = unpack_colab_pack(
        val_tar, tmp_path / "unpacked_val", expected_pack_kind="eval-dev-val", expected_fold=0, expected_num_frames=8
    )
    assert unpacked_val["verified"] is True


def test_pack_rejects_leakage_eval_test_fold_val_and_dec007(tmp_path: Path) -> None:
    ctx = load_fold_isolation_context(0, repo_root=REPO_ROOT)
    cids = _pick_representative_cids(ctx)
    frames_dir = tmp_path / "frames_all"
    rec_train = _make_verified_record_and_pngs(frames_dir, ctx=ctx, cid=cids["train"], num_frames=16)
    rec_val = _make_verified_record_and_pngs(frames_dir, ctx=ctx, cid=cids["val"], num_frames=16)
    rec_test = _make_verified_record_and_pngs(frames_dir, ctx=ctx, cid=cids["eval_test"], num_frames=16)
    rec_dec007 = _make_verified_record_and_pngs(frames_dir, ctx=ctx, cid=cids["dec007"], num_frames=16)

    # 1. Train pack containing fold_0_val MUST fail closed.
    bad_val_jsonl = _write_records_jsonl(tmp_path / "bad_val.jsonl", [rec_train, rec_val])
    with pytest.raises(InputError, match="LEAKAGE DETECTED|fold_0_val"):
        pack_colab_frames(
            fold=0, frames_manifest=bad_val_jsonl, frames_dir=frames_dir,
            output_tar_gz=tmp_path / "leak_val.tar.gz", pack_kind="train",
        )
    assert not (tmp_path / "leak_val.tar.gz").exists()

    # 2. Train pack containing eval-test-v1 MUST fail closed.
    bad_test_jsonl = _write_records_jsonl(tmp_path / "bad_test.jsonl", [rec_train, rec_test])
    with pytest.raises(InputError, match="LEAKAGE DETECTED|eval-test-v1|test.json"):
        pack_colab_frames(
            fold=0, frames_manifest=bad_test_jsonl, frames_dir=frames_dir,
            output_tar_gz=tmp_path / "leak_test.tar.gz", pack_kind="train",
        )
    assert not (tmp_path / "leak_test.tar.gz").exists()

    # 3. Train pack containing DEC-007 excluded source/candidate MUST fail closed.
    bad_dec007_jsonl = _write_records_jsonl(tmp_path / "bad_dec007.jsonl", [rec_train, rec_dec007])
    with pytest.raises(InputError, match="DEC-007|excluded|dev-exclusions"):
        pack_colab_frames(
            fold=0, frames_manifest=bad_dec007_jsonl, frames_dir=frames_dir,
            output_tar_gz=tmp_path / "leak_dec007.tar.gz", pack_kind="train",
        )
    assert not (tmp_path / "leak_dec007.tar.gz").exists()

    # 4. eval-dev-val pack containing eval-test-v1, fold_0_train, or DEC-007 MUST fail closed.
    for label, rows, out_name in (
        ("eval_test", [rec_val, rec_test], "eval_leak_test.tar.gz"),
        ("fold_train", [rec_val, rec_train], "eval_leak_train.tar.gz"),
        ("dec007", [rec_val, rec_dec007], "eval_leak_dec007.tar.gz"),
    ):
        jpath = _write_records_jsonl(tmp_path / f"bad_eval_{label}.jsonl", rows)
        with pytest.raises(InputError):
            pack_colab_frames(
                fold=0, frames_manifest=jpath, frames_dir=frames_dir,
                output_tar_gz=tmp_path / out_name, pack_kind="eval-dev-val",
            )
        assert not (tmp_path / out_name).exists()

    # 5. Tampered PNG sha256 on disk fails closed before writing tar.
    (frames_dir / cids["train"] / "frame_001.png").write_bytes(_make_png(4, 4, 255))
    good_jsonl = _write_records_jsonl(tmp_path / "good_train.jsonl", [rec_train])
    with pytest.raises(InputError, match="sha256 mismatch"):
        pack_colab_frames(
            fold=0, frames_manifest=good_jsonl, frames_dir=frames_dir,
            output_tar_gz=tmp_path / "tampered_png.tar.gz", pack_kind="train",
        )


def test_unpack_rejects_path_traversal_and_symlinks(tmp_path: Path) -> None:
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        data = b"pwned"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(InputError, match="unsafe tar member path"):
        unpack_colab_pack(evil_tar, tmp_path / "dest1")

    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="frames/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(InputError, match="non-regular/link tar member"):
        unpack_colab_pack(sym_tar, tmp_path / "dest2")


def test_colab_notebooks_valid_nbformat_v4_syntax_and_dec008_pins() -> None:
    colab_dir = REPO_ROOT / "script/five_label/five_label_sft/colab"
    train_nb_path = colab_dir / "colab_sft_train.ipynb"
    eval_nb_path = colab_dir / "colab_sft_eval.ipynb"

    for nb_path in (train_nb_path, eval_nb_path):
        assert nb_path.is_file(), f"missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 7
        for idx, cell in enumerate(nb["cells"]):
            assert cell["cell_type"] in ("markdown", "code")
            src = "".join(cell["source"])
            if cell["cell_type"] == "code":
                # Every code cell must be valid Python syntax.
                ast.parse(src, filename=f"{nb_path.name}:cell[{idx}]")

    train_text = "\n".join(
        "".join(c["source"]) for c in json.loads(train_nb_path.read_text(encoding="utf-8"))["cells"]
    )
    for required_pin in (
        "transformers==4.57.6",
        "peft==0.18.1",
        "accelerate==1.11.0",
        "trl==0.24.0",
        "bitsandbytes==0.49.2",
        "av==16.0.0",
        "datasets<=4.0.0",
        "torchdata<=0.11.0",
        "tyro<0.9.0",
        LLAMAFACTORY_PINNED_COMMIT,
        "--no-deps",
        "script.five_label.five_label_sft.build_dataset",
        "script.five_label.five_label_sft.render_config",
        "script.five_label.five_label_sft.verify_runtime_input",
        "--run-verified-train",
        "CUDA_VISIBLE_DEVICES",
        "sft_adapter_provenance.json",
        "Qwen/Qwen3-VL-8B-Instruct",
    ):
        assert required_pin in train_text, f"colab_sft_train.ipynb missing required DEC-008 item: {required_pin!r}"

    eval_nb = json.loads(eval_nb_path.read_text(encoding="utf-8"))
    eval_text = "\n".join("".join(c["source"]) for c in eval_nb["cells"])
    for required_eval_item in (
        "--enable-lora",
        "eval-dev-v1",
        "eval-dev-val",
        "eval_test_cids",
        "script.five_label.five_label_eval.infer",
        "script.five_label.five_label_eval.score",
        "sft_adapter_provenance.json",
        "five_label_v2.txt",
        "PURE_SYSTEM_PATH",
        "WIDTH_BUCKETS",
        "size_bucket",
        "per_width_bucket_summary.json",
        "SUPPORTED_EVAL_CHANNELS",
        "get_channel_preset(MODALITY, NUM_FRAMES)",
        "--modality",
        "--num-frames",
        "--media-io-kwargs",
        "--mm-processor-kwargs",
        "do_sample_frames",
        "cap_pixels_per_frame",
        "preset.vllm_max_model_len",
        "script.five_label.five_label_eval.width_band_report",
        "write_per_sample_results_archive",
        "FULL_RESULTS_JSON",
        "run_meta.json",
        "width_band_report.json",
        "width_band_report.md",
    ):
        assert required_eval_item in eval_text, f"colab_sft_eval.ipynb missing required item: {required_eval_item!r}"
    # Verify the legacy 8f-images-only hard block has been removed now that infer.py supports video/16f.
    assert 'MODALITY != "images" or NUM_FRAMES != 8' not in eval_text
    # Verify Cell 7 never copies raw full-run results.json (which carries cross-band pooled groups) verbatim.
    assert 'shutil.copy2(FULL_SCORE_STAGE_DIR / "results.json"' not in eval_text


def test_rebind_eval_subset_identity_for_fold0_eval_dev_val_and_infer_score_end_to_end(
    tmp_path: Path,
) -> None:
    """Regression test for PR #1 Codex finding: packing fold-val records from eval-dev-v1.json.

    When source records were generated with `frames --candidate-ids data/eval-subsets/eval-dev-v1.json`,
    every record carries `eval_subset_id="eval-dev-v1"`. Packing Fold 0's 69 validation records MUST
    rebind the whole-subset identity into `derived_from_*` provenance so `infer.py` and per-bucket
    `score.py` succeed cleanly instead of failing with `expected 210, got 69`.
    """
    from script.five_label.five_label_eval import build_manifest, infer, score
    from script.five_label.subvideo_review.server import ReviewApp

    ctx = load_fold_isolation_context(0, repo_root=REPO_ROOT)
    fold0_val_cids = sorted(ctx.eval_dev_fold_val_cids)
    assert len(fold0_val_cids) == 69

    # 1. Generate verified 8-frame records for all 69 Fold 0 val clips carrying whole-subset eval_subset_id.
    src_frames_dir = tmp_path / "src_eval_dev_8f"
    raw_records: list[dict[str, Any]] = []
    subset_sha = "c" * 64
    for cid in fold0_val_cids:
        rec = _make_verified_record_and_pngs(src_frames_dir, ctx=ctx, cid=cid, num_frames=8)
        rec["eval_subset_id"] = "eval-dev-v1"
        rec["eval_subset_sha256"] = subset_sha
        raw_records.append(rec)
    raw_jsonl = _write_records_jsonl(tmp_path / "raw_eval_dev_records.jsonl", raw_records)

    # 2. Build the exact 69-clip Fold 0 scoring manifest (mirroring colab_sft_eval.ipynb Cell 4).
    reviews_jsonl = tmp_path / "current_reviews.jsonl"
    reviews_jsonl.write_text(ReviewApp(REPO_ROOT).export(all_revisions=False), encoding="utf-8")
    cids_json = tmp_path / "fold0_val_cids.json"
    cids_json.write_text(json.dumps(fold0_val_cids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_json = tmp_path / "scoring_manifest_fold0_val.json"
    assert build_manifest.main(
        [
            "--reviews", str(reviews_jsonl),
            "--candidate-ids", str(cids_json),
            "--manifest-version", "eval-dev-v1-fold0-val",
            "--output", str(manifest_json),
        ]
    ) == 0
    manifest_obj = json.loads(manifest_json.read_text(encoding="utf-8"))
    manifest_samples = infer._validate_manifest_samples(manifest_obj)

    # Confirm the bug exists on raw unrebound records: infer._resolve_and_verify_frozen_subset rejects 69 vs 210!
    with pytest.raises(InputError, match=r"expected count=210.*got count=69"):
        infer._resolve_and_verify_frozen_subset(raw_records, manifest_samples, manifest_obj)

    # 3. Pack & unpack with pack_colab_frames (eval-dev-val, fold=0, 8f).
    pack_tar = tmp_path / "colab_fold0_eval_dev_val_8f.tar.gz"
    pm = pack_colab_frames(
        fold=0,
        frames_manifest=raw_jsonl,
        frames_dir=src_frames_dir,
        output_tar_gz=pack_tar,
        pack_kind="eval-dev-val",
        num_frames=8,
    )
    assert pm["record_count"] == 69
    assert pm["derived_pack_scope"] == "fold_0_eval-dev-val"
    assert pm["source_eval_subset_provenance"] == {
        "rebound_whole_subset_identity": True,
        "derived_from_eval_subset_ids": ["eval-dev-v1"],
        "derived_from_eval_subset_sha256s": [subset_sha],
        "derived_from_candidate_ids_sha256s": [],
    }

    unpack_dir = tmp_path / "unpacked_fold0_val"
    unpack_res = unpack_colab_pack(
        pack_tar,
        unpack_dir,
        expected_pack_kind="eval-dev-val",
        expected_fold=0,
        expected_num_frames=8,
    )
    assert unpack_res["verified"] is True

    unpacked_records = [
        json.loads(line)
        for line in (unpack_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(unpacked_records) == 69
    orig_input_ids = {r["candidate_id"]: r["input_id"] for r in raw_records}
    for urec in unpacked_records:
        assert "eval_subset_id" not in urec
        assert "eval_subset_sha256" not in urec
        assert urec["derived_from_eval_subset_id"] == "eval-dev-v1"
        assert urec["derived_from_eval_subset_sha256"] == subset_sha
        assert urec["derived_pack_scope"] == "fold_0_eval-dev-val"
        assert urec["input_id"] == orig_input_ids[urec["candidate_id"]]

    # 4. Run infer.main (fake backend) on the unpacked 69-clip pack -> MUST SUCCEED!
    preds_jsonl = tmp_path / "fold0_val_preds.jsonl"
    rc_infer = infer.main(
        [
            "--backend", "fake",
            "--model-id", "fake",
            "--run-id", "test-fold0-val-rebind",
            "--manifest", str(manifest_json),
            "--candidate-ids", str(cids_json),
            "--prompt-file", str(REPO_ROOT / "script/five_label/five_label_eval/prompts/five_label_v2.txt"),
            "--input-config", str(unpack_dir / "records.jsonl"),
            "--frames-dir", str(unpack_dir / "frames"),
            "--output", str(preds_jsonl),
        ]
    )
    assert rc_infer == 0
    pred_rows = [json.loads(line) for line in preds_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pred_rows) == 69
    assert all("eval_subset_id" not in p for p in pred_rows)

    # 5. Per-width-bucket score.main (mirroring colab_sft_eval.ipynb Cell 7) -> MUST SUCCEED!
    w_le_200_cids = [r["candidate_id"] for r in unpacked_records if r["media"]["size_bucket"] == "w_le_200"]
    assert w_le_200_cids
    b_cids_path = tmp_path / "cids_w_le_200.json"
    b_cids_path.write_text(json.dumps(w_le_200_cids) + "\n", encoding="utf-8")
    b_manifest_path = tmp_path / "manifest_w_le_200.json"
    assert build_manifest.main(
        [
            "--reviews", str(reviews_jsonl),
            "--candidate-ids", str(b_cids_path),
            "--manifest-version", "eval-dev-v1-fold0-val-w_le_200",
            "--output", str(b_manifest_path),
        ]
    ) == 0
    pred_by_cid = {p["candidate_id"]: json.dumps(p, ensure_ascii=False) for p in pred_rows}
    b_preds_path = tmp_path / "preds_w_le_200.jsonl"
    b_preds_path.write_text("\n".join(pred_by_cid[c] for c in w_le_200_cids) + "\n", encoding="utf-8")
    b_score_dir = tmp_path / "score_w_le_200"
    assert score.main(
        [
            "--manifest", str(b_manifest_path),
            "--reviews", str(reviews_jsonl),
            "--predictions", str(b_preds_path),
            "--output", str(b_score_dir),
        ]
    ) == 0
    assert (b_score_dir / "results.json").is_file()


def test_pack_train_rebinds_eval_subset_id_and_rejects_sealed_eval_test_id(tmp_path: Path) -> None:
    ctx = load_fold_isolation_context(0, repo_root=REPO_ROOT)
    cids = _pick_representative_cids(ctx)
    frames_dir = tmp_path / "train_frames"

    # Train record carrying eval_subset_id="eval-dev-v1" (e.g. sliced from shared dev extraction) is rebound cleanly.
    train_rec = _make_verified_record_and_pngs(frames_dir, ctx=ctx, cid=cids["train"], num_frames=16)
    train_rec["eval_subset_id"] = "eval-dev-v1"
    jsonl_ok = _write_records_jsonl(tmp_path / "train_with_dev_sid.jsonl", [train_rec])
    tar_ok = tmp_path / "train_rebound.tar.gz"
    pm = pack_colab_frames(
        fold=0, frames_manifest=jsonl_ok, frames_dir=frames_dir, output_tar_gz=tar_ok, pack_kind="train", num_frames=16
    )
    assert pm["source_eval_subset_provenance"]["rebound_whole_subset_identity"] is True
    assert pm["source_eval_subset_provenance"]["derived_from_eval_subset_ids"] == ["eval-dev-v1"]
    unpacked = unpack_colab_pack(tar_ok, tmp_path / "unpacked_train_rebound", expected_pack_kind="train", expected_fold=0)
    urows = [json.loads(l) for l in Path(unpacked["records_jsonl"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert "eval_subset_id" not in urows[0]
    assert urows[0]["derived_from_eval_subset_id"] == "eval-dev-v1"
    assert urows[0]["input_id"] == train_rec["input_id"]

    # Record carrying sealed eval_subset_id="eval-test-v1" is unconditionally refused even on a clean candidate ID!
    spoof_rec = _make_verified_record_and_pngs(frames_dir, ctx=ctx, cid=cids["train"], num_frames=16)
    spoof_rec["eval_subset_id"] = "eval-test-v1"
    jsonl_bad = _write_records_jsonl(tmp_path / "train_with_test_sid.jsonl", [spoof_rec])
    with pytest.raises(InputError, match="eval-test-v1"):
        pack_colab_frames(
            fold=0, frames_manifest=jsonl_bad, frames_dir=frames_dir,
            output_tar_gz=tmp_path / "train_bad_sid.tar.gz", pack_kind="train", num_frames=16,
        )
    assert not (tmp_path / "train_bad_sid.tar.gz").exists()


def test_colab_eval_run_dir_layout_directly_consumable_by_width_band_report_video16f(
    tmp_path: Path,
) -> None:
    """Two notebook-style video/16f Colab run dirs feed width_band_report --run directly with 3-band deltas."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import shutil
    import threading

    from script.five_label.five_label_eval import build_manifest, infer, score, width_band_report
    from script.five_label.five_label_eval.backends import (
        INPUT_MODALITY_VIDEO,
        MODALITY_VIDEO_TEXT,
        PAYLOAD_FORMAT_VIDEO_DATA_URL,
    )
    from script.five_label.five_label_eval.backends.fake_backend import LEGAL
    from script.five_label.subvideo_review.server import ReviewApp

    ctx = load_fold_isolation_context(0, repo_root=REPO_ROOT)
    fold0_val_cids = sorted(ctx.eval_dev_fold_val_cids)
    assert len(fold0_val_cids) == 69

    # 1. Pack & unpack real Fold 0 eval-dev-val 16f pack covering all 3 width bands.
    src_frames_dir = tmp_path / "src_eval_dev_16f"
    raw_records = [
        _make_verified_record_and_pngs(src_frames_dir, ctx=ctx, cid=cid, num_frames=16)
        for cid in fold0_val_cids
    ]
    raw_jsonl = _write_records_jsonl(tmp_path / "raw_eval_dev_16f.jsonl", raw_records)
    pack_tar = tmp_path / "colab_fold0_eval_dev_val_16f.tar.gz"
    pack_colab_frames(
        fold=0,
        frames_manifest=raw_jsonl,
        frames_dir=src_frames_dir,
        output_tar_gz=pack_tar,
        pack_kind="eval-dev-val",
        num_frames=16,
    )
    unpack_dir = tmp_path / "unpacked_fold0_val_16f"
    unpack_colab_pack(
        pack_tar,
        unpack_dir,
        expected_pack_kind="eval-dev-val",
        expected_fold=0,
        expected_num_frames=16,
    )

    reviews_jsonl = tmp_path / "current_reviews.jsonl"
    reviews_jsonl.write_text(ReviewApp(REPO_ROOT).export(all_revisions=False), encoding="utf-8")
    cids_json = tmp_path / "fold0_val_cids.json"
    cids_json.write_text(json.dumps(fold0_val_cids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_json = tmp_path / "scoring_manifest_fold0_val.json"
    assert build_manifest.main(
        [
            "--reviews", str(reviews_jsonl),
            "--candidate-ids", str(cids_json),
            "--manifest-version", "eval-dev-v1-fold0-val",
            "--output", str(manifest_json),
        ]
    ) == 0

    # 2. Local OpenAI-compatible mock server responding differently per model_id (base vs sft).
    alt_pred = json.loads(json.dumps(LEGAL))
    alt_pred["断裂状态"] = "未断裂"
    payload_by_model = {
        "qwen3-vl-8b-base": json.dumps(alt_pred, ensure_ascii=False),
        "qwen3-vl-8b-sft-fold0-video16f": json.dumps(LEGAL, ensure_ascii=False),
    }

    class _MockVllmHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model_name = body["model"]
            content = payload_by_model[model_name]
            resp = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVllmHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        run_dirs: dict[str, Path] = {}
        for label, run_id, model_id in (
            ("base", "colab-eval-fold0-video16f-base", "qwen3-vl-8b-base"),
            ("sft", "colab-eval-fold0-video16f-sft", "qwen3-vl-8b-sft-fold0-video16f"),
        ):
            work_dir = tmp_path / f"work_{label}"
            work_dir.mkdir(parents=True, exist_ok=True)
            preds_jsonl = work_dir / "predictions.jsonl"
            rc = infer.main(
                [
                    "--backend", "http",
                    "--modality", "video",
                    "--num-frames", "16",
                    "--endpoint", f"http://127.0.0.1:{port}/v1",
                    "--model-id", model_id,
                    "--api-model-name", model_id,
                    "--run-id", run_id,
                    "--manifest", str(manifest_json),
                    "--candidate-ids", str(cids_json),
                    "--prompt-file", str(REPO_ROOT / "script/five_label/five_label_eval/prompts/five_label_v2.txt"),
                    "--input-config", str(unpack_dir / "records.jsonl"),
                    "--frames-dir", str(unpack_dir / "frames"),
                    "--output", str(preds_jsonl),
                ]
            )
            assert rc == 0

            stage_dir = work_dir / "_full_score_stage"
            assert score.main(
                [
                    "--manifest", str(manifest_json),
                    "--reviews", str(reviews_jsonl),
                    "--predictions", str(preds_jsonl),
                    "--output", str(stage_dir),
                ]
            ) == 0

            # Mirror exact DRIVE_EVAL_OUT_DIR root archiving helper used by colab_sft_eval.ipynb Cell 7.
            raw_stage_results = json.loads((stage_dir / "results.json").read_text(encoding="utf-8"))
            assert "groups" in raw_stage_results  # score.py emits cross-band groups in staging output
            drive_dir = tmp_path / "drive_eval_runs" / run_id
            drive_dir.mkdir(parents=True, exist_ok=True)
            width_band_report.write_per_sample_results_archive(
                stage_dir / "results.json",
                drive_dir / "results.json",
                overwrite=True,
            )
            archived_results = json.loads((drive_dir / "results.json").read_text(encoding="utf-8"))
            assert "groups" not in archived_results
            assert len(archived_results["samples"]) == 69
            assert archived_results["scoring_version"] == score.VERSION
            assert archived_results["manifest_version"] == "eval-dev-v1-fold0-val"
            assert "groups_omitted_policy" in archived_results
            shutil.copy2(preds_jsonl, drive_dir / "predictions.jsonl")
            shutil.copy2(Path(f"{preds_jsonl}.meta.json"), drive_dir / "predictions.jsonl.meta.json")
            (drive_dir / "run_meta.json").write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "model_id": model_id,
                        "base_model_id": "Qwen/Qwen3-VL-8B-Instruct",
                        "fold": 0,
                        "eval_scope": "eval-dev-v1 ∩ fold_0_val",
                        "backend": "http",
                        "serving_engine": "vllm",
                        "modality": MODALITY_VIDEO_TEXT,
                        "input_modality": INPUT_MODALITY_VIDEO,
                        "num_frames": 16,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            run_dirs[label] = drive_dir
    finally:
        server.shutdown()
        server.server_close()

    # 3. Directly pass the two notebook run directories to width_band_report CLI with --require-paired.
    report_json = tmp_path / "colab_compare.json"
    report_md = tmp_path / "colab_compare.md"
    rc_report = width_band_report.main(
        [
            "--run", f"base={run_dirs['base']}",
            "--run", f"sft={run_dirs['sft']}",
            "--compare", "base:sft",
            "--require-paired",
            "--json-out", str(report_json),
            "--md-out", str(report_md),
        ]
    )
    assert rc_report == 0
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert len(payload["runs"]) == 2
    assert len(payload["comparisons"]) == 1

    # Verify video/16f provenance is preserved on both runs.
    for run in payload["runs"]:
        prov = run["provenance"]
        assert prov["modality"] == MODALITY_VIDEO_TEXT
        assert prov["input_modality"] == INPUT_MODALITY_VIDEO
        assert prov["num_frames"] == 16
        assert prov["payload_format"] == PAYLOAD_FORMAT_VIDEO_DATA_URL
        assert prov["backend"] == "http"
        assert prov["serving_engine"] == "vllm"
        bands = run["source_types"]["real"]["bands"]
        assert sum(bands[b]["clips"] for b in width_band_report.WIDTH_BANDS) == 69
        assert all(bands[b]["clips"] > 0 for b in width_band_report.WIDTH_BANDS)

    comp_bands = payload["comparisons"][0]["source_types"]["real"]["bands"]
    for b in width_band_report.WIDTH_BANDS:
        assert comp_bands[b]["paired_exact"] is True
        assert comp_bands[b]["clip_identity_aligned"] is True
        assert comp_bands[b]["attempted_aligned"] is True
        assert comp_bands[b]["clip_identity_mismatch"] == 0
        assert comp_bands[b]["attempted_mismatch"] == 0
        assert comp_bands[b]["fields"]["断裂状态"]["accuracy"]["delta_pp"] is not None
    md_text = report_md.read_text(encoding="utf-8")
    assert "`sft` vs `base`" in md_text
    assert "`input_modality=video`" in md_text
    assert "`num_frames=16`" in md_text
