"""Post-fracture copies reuse verified media and keep independent training-row identities."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.exclusions import candidate_ids_sha256
from script.five_label.five_label_sft.build_dataset import build_fold_sft_dataset, main as build_main
from script.five_label.five_label_sft.constants import (
    SAMPLE_KIND_REAL as REAL, SAMPLE_KIND_REAL_UPSAMPLE as COPY,
    SAMPLE_KIND_SYNTHETIC_NO_IMAGE_REFUSAL as TEXT, SAMPLE_KIND_SYNTHETIC_VISUAL_REFUSAL as VISUAL,
)
from script.five_label.five_label_sft.contact_sheet import build_contact_sheets_and_audit
from script.five_label.five_label_sft.data_guards import sha256_file
from script.five_label.five_label_sft.render_config import (
    ADAPTER_PROVENANCE_FILENAME, render_config_bundle, run_verified_training, verify_serve_launch,
)
from script.five_label.five_label_sft.tests.test_refusal_samples import build_args, read_json, verify
from script.five_label.five_label_sft.verify_runtime_input import load_frame_lineage_jsonl, run_runtime_verification
from script.five_label.subvideo_review.server import canonical, digest


def post_fracture_args(tmp_path, modality="video", k=16):
    args, ctx = build_args(tmp_path, modality, k)
    reviews = read_json(ctx.reviews_path)
    for rev in reviews["revisions"]:
        # Include targets on excluded, validation and test sources in this disposable fixture.
        rev["labels"]["断裂状态"] = "已断裂"
        del rev["revision_sha256"]
        rev["revision_sha256"] = digest(canonical(rev))
    ctx.reviews_path.write_text(json.dumps(reviews), encoding="utf-8")
    return args


def bucket_counts(candidates, sources, added):
    return dict(matched_candidates=candidates, matched_sources=sources, added_rows=added)


@pytest.mark.parametrize("modality,k", [("images", 8), ("video", 16)])
@pytest.mark.parametrize("factor", [2, 3])
def test_mixed_export(tmp_path, modality, k, factor):
    args = post_fracture_args(tmp_path, modality, k)
    bundle = args["output_dir"]
    opts = dict(visual_refusal_count=1, no_image_refusal_count=1)
    baseline = build_fold_sft_dataset(**args, **opts)
    original_rows = read_json(bundle / baseline["dataset_file"])
    original_lineage = load_frame_lineage_jsonl(bundle / "frame_lineage.jsonl")
    pngs = set(tmp_path.rglob("*.png"))

    summary = build_fold_sft_dataset(**args, **opts, post_fracture_upsample_factor=factor, overwrite=True)
    stats = summary["upsampling"]
    total = 2 * factor + 2
    assert stats == dict(
        target_field="断裂状态", target_value="已断裂", factor=factor, matched_real_candidate_count=2,
        matched_real_source_count=1, added_upsample_row_count=2 * (factor - 1), effective_target_row_count=2 * factor,
        total_real_and_upsampled_rows=2 * factor, total_dataset_rows=total,
        by_size_bucket=dict(w_le_200=bucket_counts(0, 0, 0), w_200_400=bucket_counts(1, 1, factor - 1),
                            w_gt_400=bucket_counts(1, 1, factor - 1)),
    )
    assert verify(args, summary)["upsampling"] == stats
    assert summary["isolation_checks"] == baseline["isolation_checks"]
    assert summary["distributions"] == baseline["distributions"]
    assert set(tmp_path.rglob("*.png")) == pngs
    assert summary["verified_frame_sha256s"] == baseline["verified_frame_sha256s"]
    rows = read_json(bundle / summary["dataset_file"])
    lineage = load_frame_lineage_jsonl(bundle / "frame_lineage.jsonl")
    pf = read_json(bundle / "preflight_report.json")
    ids = summary["exported_candidate_ids"]
    assert len(set(ids)) == len(rows) == total
    assert [r["candidate_id"] for r in lineage] == [r["candidate_id"] for r in pf["samples"]] == ids
    assert pf["scope"] == "confirmed_train_with_upsampling_and_refusals"
    assert [r["sample_kind"] for r in lineage] == [REAL] * 2 + [COPY] * (total - 4) + [VISUAL, TEXT]
    assert lineage[:2] == original_lineage[:2]
    assert rows == original_rows[:2] * factor + original_rows[2:]
    for idx, row in enumerate(lineage[2:-2], start=2):
        copy_index, original_index = divmod(idx, 2)
        original = original_lineage[original_index]
        cid = original["candidate_id"]
        assert row == {
            **original, "candidate_id": f"{cid}__upsample_{copy_index:02d}", "sample_index": idx, "sample_kind": COPY,
            "upsample_of_candidate_id": cid, "upsample_copy_index": copy_index, "upsample_reason": "断裂状态==已断裂",
        }
        assert pf["samples"][idx] == {**pf["samples"][original_index], "candidate_id": ids[idx], "sample_kind": COPY}


@pytest.mark.parametrize("factor", [0, -1, True, 1.5])
def test_invalid_factor(tmp_path, factor):
    with pytest.raises(InputError, match="post_fracture_upsample_factor"):
        build_fold_sft_dataset(fold=0, modality="images", num_frames=8, output_dir=tmp_path,
                               post_fracture_upsample_factor=factor)


def test_no_matches_and_reserved_id_fail_before_export(tmp_path):
    args, _ = build_args(tmp_path / "no-match")
    with pytest.raises(InputError, match="已断裂"):
        build_fold_sft_dataset(**args, post_fracture_upsample_factor=2)
    assert not args["output_dir"].exists()

    args = post_fracture_args(tmp_path / "collision")
    exclusions = tmp_path / "extra-exclusions.json"
    exclusions.write_text(json.dumps({
        "schema": "tensile-dev-exclusions/1", "decision_id": "collision-fixture", "isolated_virtual_videos": [],
        "excluded_dev_sources": [{"source_id": "reserved", "excluded_subvideo_ids": ["video_0002_pre_01__upsample_01"]}],
    }))
    with pytest.raises(InputError, match="upsample ID overlaps reserved ID: video_0002_pre_01__upsample_01"):
        build_fold_sft_dataset(**args, exclusions_path=exclusions, post_fracture_upsample_factor=2)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize("version", [1, 2])
def test_factor_one_and_legacy_bundles(tmp_path, version):
    args = post_fracture_args(tmp_path)
    bundle = args["output_dir"]
    opts = dict(visual_refusal_count=version - 1, no_image_refusal_count=version - 1)
    summary = build_fold_sft_dataset(**args, **opts)
    files = [summary["dataset_file"], "dataset_info.json", "frame_lineage.jsonl", "preflight_report.json"]
    before = {name: (bundle / name).read_bytes() for name in files}
    summary = build_fold_sft_dataset(**args, **opts, post_fracture_upsample_factor=1, overwrite=True)
    assert all((bundle / name).read_bytes() == data for name, data in before.items())
    assert summary["upsampling"]["added_upsample_row_count"] == 0
    expected_scope = "confirmed_train" if version == 1 else "confirmed_train_with_refusals"
    assert read_json(bundle / "preflight_report.json")["scope"] == expected_scope
    del summary["upsampling"]
    if version == 1:
        del summary["synthetic_samples"]
        path = bundle / "frame_lineage.jsonl"
        rows = load_frame_lineage_jsonl(path)
        for row in rows:
            del row["sample_kind"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        summary["fingerprints"]["frame_lineage_sha256"] = sha256_file(path)
    (bundle / "build_summary.json").write_text(json.dumps(summary))
    assert "upsampling" not in verify(args, summary)


def test_resealed_tampering(tmp_path):
    args = post_fracture_args(tmp_path)
    bundle = args["output_dir"]
    original = build_fold_sft_dataset(**args, post_fracture_upsample_factor=3)
    assert read_json(bundle / "preflight_report.json")["scope"] == "confirmed_train_with_upsampling"
    ds = bundle / original["dataset_file"]
    lin = bundle / "frame_lineage.jsonl"
    baseline = ds.read_bytes(), lin.read_bytes(), json.dumps(original)
    for case in ("record", "label", "original_label", "frame", "source", "bool_index", "missing", "skewed",
                 "wrong_target", "factor", "bool_count", "bucket", "no_summary"):
        rows = json.loads(baseline[0])
        lineage = [json.loads(s) for s in baseline[1].splitlines()]
        summary = json.loads(baseline[2])
        stats = summary["upsampling"]
        if case == "record":
            rows[2]["messages"][0]["content"] += "!"
        elif case in ("label", "original_label"):
            for i in ([0, 2, 4] if case == "original_label" else [2]):
                answer = rows[i]["messages"][1]
                answer["content"] = answer["content"].replace("已断裂", "发生断裂")
        elif case == "frame":
            lineage[2]["frames"][0]["clip_frame_index"] += 1
        elif case == "source":
            lineage[2]["source_id"] = "video_0001"
        elif case == "bool_index":
            lineage[2]["upsample_copy_index"] = True
        elif case == "missing":
            rows.pop()
            lineage.pop()
            stats["added_upsample_row_count"] -= 1
            stats["total_real_and_upsampled_rows"] -= 1
            stats["total_dataset_rows"] -= 1
            summary["synthetic_samples"]["total_dataset_rows"] -= 1
        elif case == "skewed":
            # Same total copies, assigned to the wrong candidate (indices 1,2,3 vs 1).
            lineage[-1] = {**lineage[-2], "sample_index": 5, "upsample_copy_index": 3,
                           "candidate_id": lineage[-2]["upsample_of_candidate_id"] + "__upsample_03"}
            rows[-1] = rows[-2]
        elif case == "wrong_target":
            stats["target_value"] = "发生断裂"
        elif case == "factor":
            stats["factor"] = 3.0
        elif case == "bool_count":
            stats["matched_real_source_count"] = True
        elif case == "bucket":
            stats["by_size_bucket"]["w_le_200"]["added_rows"] = 2
        else:
            del summary["upsampling"]
        ids = [row["candidate_id"] for row in lineage]
        ds.write_text(json.dumps(rows))
        lin.write_text("".join(json.dumps(row) + "\n" for row in lineage))
        summary["exported_candidate_ids"] = ids
        summary["fingerprints"].update(dataset_sha256=sha256_file(ds), frame_lineage_sha256=sha256_file(lin),
                                       candidate_ids_sha256=candidate_ids_sha256(ids))
        (bundle / "build_summary.json").write_text(json.dumps(summary))
        with pytest.raises(InputError, match="upsampl"):
            verify(args, summary)


def test_verified_launch_runtime_and_sheets(tmp_path):
    args = post_fracture_args(tmp_path)
    bundle = args["output_dir"]
    summary = build_fold_sft_dataset(**args, post_fracture_upsample_factor=2, visual_refusal_count=1, no_image_refusal_count=1)
    yaml_path = tmp_path / "train.yaml"
    adapter = tmp_path / "adapter"
    render_config_bundle(fold=0, modality="video", num_frames=16, dataset_name=summary["dataset_name"],
                         dataset_dir=str(bundle), train_output_dir=str(adapter), output_yaml=yaml_path)
    commands = Path(f"{yaml_path}.commands.json")
    rendered = commands.read_bytes()
    pinned = json.loads(rendered)
    assert pinned["dataset_bundle_verification"]["upsampling"] == summary["upsampling"]

    def train_runner(_yaml):
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text('{"r":16}')
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
        return 0

    pinned["dataset_bundle_verification"]["upsampling"]["factor"] = 1
    commands.write_text(json.dumps(pinned))
    with pytest.raises(InputError, match="upsampling"):
        run_verified_training(commands, expected_yaml_path=yaml_path, train_runner=train_runner)
    assert not adapter.exists()
    commands.write_bytes(rendered)
    prov = run_verified_training(commands, expected_yaml_path=yaml_path, train_runner=train_runner)
    assert prov["upsampling"] == summary["upsampling"]
    assert verify_serve_launch(commands, expected_fold=0, expected_adapter_dir=adapter) == prov
    prov["upsampling"]["factor"] = 1
    (adapter / ADAPTER_PROVENANCE_FILENAME).write_text(json.dumps(prov))
    with pytest.raises(InputError, match="upsampling"):
        verify_serve_launch(commands, expected_fold=0, expected_adapter_dir=adapter)

    pf = {p["candidate_id"]: p for p in read_json(bundle / "preflight_report.json")["samples"]}

    def processor(record):
        if not record["videos"]:
            return dict(actual_grid_thw=[], actual_pad_token_count=0, actual_input_ids_len=40,
                        actual_timestamps=[], l4_frames=[], collated_text_batch=dict(
                            collated_input_ids_len=64, collated_active_token_count=40, unmasked_dummy_token_count=0,
                            unignored_dummy_label_count=0, collated_supervised_token_count=12,
                            expected_supervised_token_count=12, dummy_tokens_fully_masked=True))
        paths = record["videos"][0]
        pre = pf[Path(paths[0]).parent.name]
        return dict(actual_grid_thw=[pre["grid_thw"]], actual_pad_token_count=pre["visual_pad_tokens"],
                    actual_input_ids_len=pre["estimated_total_tokens"],
                    actual_timestamps=[f"<{i + .25:.1f} seconds>" for i in range(8)],
                    l4_frames=[np.asarray(Image.open(p).convert("RGB").resize(pre["resized_size"])) for p in paths])

    runtime = tmp_path / "runtime"
    report = run_runtime_verification(yaml_path=yaml_path, output_dir=runtime, processor_runner=processor)
    assert report["passed_sample_count"] == 6
    l4 = [Path(f["path"]) for row in report["samples"] for f in row["l4_reconstructed_files"]]
    assert len(set(l4)) == len(l4) == 5 * 16
    assert set(l4) == set((runtime / "l4_reconstructed").rglob("*.png"))
    roi = tmp_path / "roi.json"
    roi.write_text('{"videos":[]}')
    opts = dict(lineage_path=bundle / "frame_lineage.jsonl", roi_manifest_path=roi, l4_dir=runtime / "l4_reconstructed",
                output_dir=tmp_path / "sheets", cell_width=80, cell_height=80,
                frame_extractor=lambda path, indices: {i: Image.new("RGB", (64, 64)) for i in indices})
    ids = summary["exported_candidate_ids"]
    assert build_contact_sheets_and_audit(**opts)["selected_candidate_ids"] == ids[:2]
    with pytest.raises(InputError, match="L0/L1/L2/L3.*original real candidate IDs"):
        build_contact_sheets_and_audit(**opts, candidate_ids=[ids[2]])


def test_real_fold0_v3_cli_dry_run(tmp_path):
    assert build_main(["--fold", "0", "--modality", "video", "--num-frames", "16", "--output-dir", str(tmp_path),
                       "--allow-missing-frames-dry-run", "--fail-on-lf-downscale", "--no-image-refusal-count", "40",
                       "--visual-refusal-count", "24", "--post-fracture-upsample-factor", "2"]) == 0
    summary = read_json(tmp_path / "build_summary.json")
    lineage = load_frame_lineage_jsonl(tmp_path / "frame_lineage.jsonl")
    assert len(read_json(tmp_path / summary["dataset_file"])) == len(lineage) == 1011
    assert Counter(row["sample_kind"] for row in lineage) == {REAL: 886, COPY: 61, VISUAL: 24, TEXT: 40}
    assert summary["upsampling"]["by_size_bucket"] == dict(
        w_le_200=bucket_counts(49, 21, 49), w_200_400=bucket_counts(8, 4, 8), w_gt_400=bucket_counts(4, 2, 4),
    )
    assert summary["isolation_checks"]["exported_candidate_count"] == 886
    assert all(n == 0 for key, n in summary["isolation_checks"].items() if key.endswith("_overlap"))
    pf = read_json(tmp_path / "preflight_report.json")
    assert pf["sample_count"] == 1011
    assert pf["lf_preprocess_resized_count"] == pf["vllm_grid_mismatch_count"] == 0
    assert not list(tmp_path.rglob("*.png"))
