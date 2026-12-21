"""Mixed-bundle contract checks using the real builder, SHA verifier, runtime and contact sheets."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import Mock
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.exclusions import candidate_ids_sha256
from script.five_label.five_label_eval.prompt_id import load_prompt
from script.five_label.five_label_eval.score import flatten
from script.five_label.five_label_sft.build_dataset import build_fold_sft_dataset
from script.five_label.five_label_sft.constants import (
    DEFAULT_PROMPT_REL, SAMPLE_KIND_REAL as REAL, SAMPLE_KIND_SYNTHETIC_NO_IMAGE_REFUSAL as TEXT,
    SAMPLE_KIND_SYNTHETIC_VISUAL_REFUSAL as VISUAL, TARGET_JSON_TOKEN_BUDGET, get_channel_preset,
)
from script.five_label.five_label_sft.contact_sheet import build_contact_sheets_and_audit
from script.five_label.five_label_sft.data_guards import load_fold_isolation_context, select_confirmed_fold_train_samples
from script.five_label.five_label_sft.refusal_samples import VISUAL_REFUSAL_ARCHETYPES, plan_refusals, visual_pngs
from script.five_label.five_label_sft.render_config import render_config_bundle, verify_dataset_bundle
from script.five_label.five_label_sft.verify_runtime_input import (
    _build_llamafactory_cpu_runner, load_frame_lineage_jsonl, run_runtime_verification, verify_sample_runtime_outputs,
)
from script.five_label.five_label_sft.tests.test_build_dataset import _create_synthetic_repo, _write_fake_frames_and_manifest


def build_args(tmp_path, modality="video", k=16):
    root = _create_synthetic_repo(tmp_path / "source")["root"]
    ctx = load_fold_isolation_context(0, repo_root=root)
    samples, _ = select_confirmed_fold_train_samples(ctx)
    frames, manifest = _write_fake_frames_and_manifest(
        tmp_path, ctx.manifest_sha256, [vars(s) for s in samples], k, verified_lineage=True,
    )
    return dict(fold=0, repo_root=root, modality=modality, num_frames=k, frames_manifest=manifest,
                frames_dir=frames, output_dir=tmp_path / "bundle"), ctx


def verify(args, summary):
    preset = get_channel_preset(args["modality"], args["num_frames"])
    return verify_dataset_bundle(dataset_dir=args["output_dir"], fold=0, modality=args["modality"],
                                 num_frames=args["num_frames"], dataset_name=summary["dataset_name"],
                                 cutoff_len=preset.cutoff_len, video_fps=preset.video_fps,
                                 image_max_pixels=preset.image_max_pixels, image_min_pixels=preset.image_min_pixels,
                                 video_max_pixels=preset.video_max_pixels, video_min_pixels=preset.video_min_pixels)


def read_json(path):
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("modality,k", [("images", 8), ("video", 16)])
@pytest.mark.parametrize("count", [6, 24])
def test_mixed_export(tmp_path, modality, k, count):
    args, ctx = build_args(tmp_path, modality, k)
    bundle = args["output_dir"]
    summary = build_fold_sft_dataset(**args, visual_refusal_count=count, no_image_refusal_count=4,
                                     fail_on_lf_downscale=True, refusal_seed=-17)
    assert verify(args, summary)["synthetic_samples"] == summary["synthetic_samples"]
    media = "images" if modality == "images" else "videos"
    ids = summary["exported_candidate_ids"]
    assert summary["fingerprints"]["candidate_ids_sha256"] == candidate_ids_sha256(ids)
    assert len(set(ids)) == len(ids) == 2 + count + 4
    assert summary["isolation_checks"]["exported_candidate_count"] == 2
    assert summary["exported_source_ids"] == ["video_0002"]
    assert set(ids[2:]).isdisjoint(ctx.manifest_by_id)
    rows = read_json(bundle / summary["dataset_file"])
    lineage = load_frame_lineage_jsonl(bundle / "frame_lineage.jsonl")
    pf = read_json(bundle / "preflight_report.json")
    assert [r["candidate_id"] for r in lineage] == [r["candidate_id"] for r in pf["samples"]] == ids
    assert [r["sample_kind"] for r in lineage] == [REAL] * 2 + [VISUAL] * count + [TEXT] * 4
    assert pf["min_total_frames"] == pf["visual_pad_tokens"]["min"] == 0
    totals = [r["estimated_total_tokens"] for r in pf["samples"]]
    assert pf["sample_count"] == len(totals) == len(rows)
    assert (pf["estimated_total_tokens"]["min"], pf["estimated_total_tokens"]["max"]) == (min(totals), max(totals))
    assert max(totals) <= pf["cutoff_len"]
    assert pf["lf_preprocess_resized_count"] == pf["vllm_grid_mismatch_count"] == 0
    visual = lineage[2:2 + count]
    assert Counter(r["archetype"] for r in visual) == dict.fromkeys(VISUAL_REFUSAL_ARCHETYPES, count // 6)
    assert Counter(r["width"] for r in visual) == dict.fromkeys([192, 288, 512], count // 3)
    if count == 24:
        assert len({(r["width"], r["archetype"]) for r in visual}) == 18

    prompt = load_prompt(args["repo_root"] / DEFAULT_PROMPT_REL)[0]
    for row, lr, pre in zip(rows[2:], lineage[2:], pf["samples"][2:], strict=True):
        target = flatten(json.loads(row["messages"][1]["content"]))
        text_only = lr["sample_kind"] == TEXT
        assert pre["sample_kind"] == lr["sample_kind"]
        assert len(target) == 11
        assert target.pop("异常情况.视频异常") == ("无法判断" if text_only else "是")
        assert set(target.values()) == {"无法判断"}
        if text_only:
            assert row["messages"][0]["content"] == prompt
            assert row[media] == lr["frames"] == []
            assert pre["estimated_total_tokens"] == pre["prompt_template_tokens"] + TARGET_JSON_TOKEN_BUDGET
            assert pre["grid_thw"] is pre["resized_size"] is None
            continue
        placeholder = "<video>" if modality == "video" else "<image>" * k
        assert row["messages"][0]["content"] == placeholder + "\n" + prompt
        assert len(lr["frames"]) == k
        with Image.open(lr["frames"][0]["emitted_path"]) as im:
            assert im.size == (lr["width"], lr["height"])
        # Independent pixel expectations discriminate each failure mode.
        pixels = [np.asarray(Image.open(f["emitted_path"]).convert("RGB")) for f in lr["frames"]]
        archetype = lr["archetype"]
        if archetype in ("pure_black", "pure_white"):
            assert all(p.max() <= 8 if archetype == "pure_black" else p.min() >= 248 for p in pixels)
        elif archetype == "solid_color":
            assert all((p == pixels[0][0, 0]).all() for p in pixels)
        elif archetype == "black_flash_flicker":
            assert pixels[0].max() == pixels[-1].max() == 0 and pixels[k // 2].min() == 255
        elif archetype == "color_bars_corrupt":
            assert len(np.unique(pixels[0][0], axis=0)) > 2
        else:
            assert len({f["png_sha256"] for f in lr["frames"]}) == k
            assert all(p.std() > 40 for p in pixels)
            assert sha256(next(visual_pngs(lr, -17))).hexdigest() == lr["frames"][0]["png_sha256"]
            assert sha256(next(visual_pngs(lr, 17))).hexdigest() != lr["frames"][0]["png_sha256"]


def test_v1_default_and_dry_run(tmp_path):
    args, ctx = build_args(tmp_path)
    bundle = args["output_dir"]
    summary = build_fold_sft_dataset(**args)
    assert summary["synthetic_samples"]["total_synthetic_count"] == 0
    assert summary["fingerprints"]["candidate_ids_sha256"] == summary["isolation_checks"]["candidate_ids_sha256"]
    ds_bytes = (bundle / summary["dataset_file"]).read_bytes()
    assert build_fold_sft_dataset(**args, overwrite=True, no_image_refusal_count=0, visual_refusal_count=0) == summary
    assert (bundle / summary["dataset_file"]).read_bytes() == ds_bytes
    # Reconstruct a legacy v1 bundle without either v2 field.
    del summary["synthetic_samples"]
    lin = bundle / "frame_lineage.jsonl"
    rows = load_frame_lineage_jsonl(lin)
    for row in rows:
        del row["sample_kind"]
    lin.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary["fingerprints"]["frame_lineage_sha256"] = sha256(lin.read_bytes()).hexdigest()
    (bundle / "build_summary.json").write_text(json.dumps(summary))
    assert verify(args, summary)["verified"]
    dry = tmp_path / "dry"
    build_fold_sft_dataset(**{**args, "output_dir": dry}, allow_missing_frames_dry_run=True,
                           frame_path_prefix="/train/frames", no_image_refusal_count=4, visual_refusal_count=6)
    assert not (dry / "synthetic_frames").exists()
    for lr in load_frame_lineage_jsonl(dry / "frame_lineage.jsonl")[2:8]:
        assert all(f["emitted_path"].startswith("/train/frames/") and f["png_sha256"] is None for f in lr["frames"])
    for ctx_field, bad_id in [("test_sources", "__syn_visual_refusal"), ("eval_dev_cids", "__syn_no_image_refusal_000")]:
        with pytest.raises(InputError, match="overlap"):
            plan_refusals(replace(ctx, **{ctx_field: frozenset([bad_id])}), 1, 1, 8)


@pytest.mark.parametrize("name", ["visual_refusal_count", "no_image_refusal_count"])
@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_count(tmp_path, name, value):
    with pytest.raises(InputError, match=name):
        build_fold_sft_dataset(fold=0, modality="video", num_frames=16, output_dir=tmp_path, **{name: value})


def test_upfront_output_guards(tmp_path):
    args, _ = build_args(tmp_path)
    root = args["output_dir"] / "synthetic_frames"
    last = root / "__syn_visual_refusal_001_pure_white" / "frame_15.png"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"keep")
    with pytest.raises(InputError, match="overwrite"):
        build_fold_sft_dataset(**args, visual_refusal_count=2)
    assert list(root.rglob("*.png")) == [last] and last.read_bytes() == b"keep"
    root.rename(tmp_path / "outside")
    root.symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(InputError, match="symlink"):
        build_fold_sft_dataset(**args, visual_refusal_count=2, overwrite=True)
    assert last.read_bytes() == b"keep"


def test_resealed_malformed_records_are_rejected(tmp_path):
    args, _ = build_args(tmp_path)
    bundle = args["output_dir"]
    summary = build_fold_sft_dataset(**args, visual_refusal_count=1, no_image_refusal_count=1)
    summary_path = bundle / "build_summary.json"
    ds = bundle / summary["dataset_file"]
    original = ds.read_bytes()
    for mode, match in [
        ("placeholder", "placeholder"),
        ("media", "empty media"),
        ("target", "target"),
        ("visual_missing_placeholder", "placeholder mismatch"),
    ]:
        rows = json.loads(original)
        if mode == "placeholder":
            rows[-1]["messages"][0]["content"] += "<video>"
        elif mode == "media":
            rows[-1]["videos"] = rows[0]["videos"]
        elif mode == "visual_missing_placeholder":
            rows[-2]["messages"][0]["content"] = rows[-2]["messages"][0]["content"].replace("<video>", "")
        else:
            rows[-1]["messages"][1]["content"] = "{}"
        ds.write_text(json.dumps(rows))
        summary["fingerprints"]["dataset_sha256"] = sha256(ds.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary))
        with pytest.raises(InputError, match=match):
            verify(args, summary)
    ds.write_bytes(original)
    summary["fingerprints"]["dataset_sha256"] = sha256(original).hexdigest()
    summary["synthetic_samples"]["total_dataset_rows"] += 1
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(InputError, match="synthetic_samples"):
        verify(args, summary)
    summary["synthetic_samples"]["total_dataset_rows"] -= 1
    summary_path.write_text(json.dumps(summary))
    png = Path(json.loads(original)[-2]["videos"][0][-1])
    png.write_bytes(png.read_bytes() + b"bad")
    with pytest.raises(InputError, match="sha256 mismatch"):
        verify(args, summary)


def test_runtime_and_contact_sheet_on_mixed_bundle(tmp_path):
    args, _ = build_args(tmp_path)
    bundle = args["output_dir"]
    summary = build_fold_sft_dataset(**args, visual_refusal_count=1, no_image_refusal_count=1)
    yaml_path = tmp_path / "train.yaml"
    render_config_bundle(fold=0, modality="video", num_frames=16, dataset_dir=str(bundle),
                         dataset_name=summary["dataset_name"], train_output_dir=str(tmp_path / "adapter"),
                         output_yaml=yaml_path)
    lineage_file = bundle / "frame_lineage.jsonl"
    rows = load_frame_lineage_jsonl(lineage_file)
    pf = {p["candidate_id"]: p for p in read_json(bundle / "preflight_report.json")["samples"]}
    good_collated = dict(
        effective_text_input_ids_len=123,
        collated_input_ids_len=192,
        dummy_or_pad_token_count=69,
        collated_active_token_count=123,
        effective_attn_all_one=True,
        unmasked_dummy_token_count=0,
        unignored_dummy_label_count=0,
        collated_supervised_token_count=30,
        expected_supervised_token_count=30,
        collated_image_grid_thw=[[1, 16, 16]],
        dummy_tokens_fully_masked=True,
    )
    text_live = dict(actual_grid_thw=[], actual_pad_token_count=0, actual_input_ids_len=123,
                     actual_timestamps=[], l4_frames=[], collated_text_batch=dict(good_collated))

    def runner(record):
        if not record["videos"]:
            return text_live
        paths = record["videos"][0]
        pre = pf[Path(paths[0]).parent.name]
        return dict(actual_grid_thw=[pre["grid_thw"]], actual_pad_token_count=pre["visual_pad_tokens"],
                    actual_input_ids_len=pre["estimated_total_tokens"],
                    actual_timestamps=[f"<{i + .25:.1f} seconds>" for i in range(8)],
                    l4_frames=[np.asarray(Image.open(p).convert("RGB").resize(pre["resized_size"])) for p in paths])

    reports = tmp_path / "runtime"
    options = dict(yaml_path=yaml_path, output_dir=reports, processor_runner=runner)
    report = run_runtime_verification(**options)
    assert report["passed_sample_count"] == 4
    assert report["samples"][-1]["l4_reconstructed_files"] == []
    roi = tmp_path / "roi.json"
    roi.write_text('{"videos":[]}')
    audit_opts = dict(lineage_path=lineage_file, l4_dir=reports / "l4_reconstructed",
                      output_dir=tmp_path / "sheets", roi_manifest_path=roi, cell_width=80, cell_height=80,
                      frame_extractor=lambda path, indices: {i: Image.new("RGB", (64, 64)) for i in indices})
    audit = build_contact_sheets_and_audit(**audit_opts)
    assert audit["l4_verified_by_runtime_report"]
    assert audit["selected_candidate_ids"] == summary["exported_candidate_ids"][:2]
    for row in rows[2:]:
        with pytest.raises(InputError, match="L0/L1/L2"):
            build_contact_sheets_and_audit(**audit_opts, candidate_ids=[row["candidate_id"]])

    text_id = rows[-1]["candidate_id"]
    for field, bad in [
        ("actual_pad_token_count", 1),
        ("actual_input_ids_len", 100_000),
        ("actual_grid_thw", [[1, 2, 2]]),
        ("actual_timestamps", ["<0.2 seconds>"]),
        ("l4_frames", [np.zeros((2, 2, 3), dtype=np.uint8)]),
        ("collated_text_batch", None),
        ("collated_text_batch", {**good_collated, "unmasked_dummy_token_count": 1, "dummy_tokens_fully_masked": False}),
        ("collated_text_batch", {**good_collated, "unignored_dummy_label_count": 1, "dummy_tokens_fully_masked": False}),
        ("collated_text_batch", {**good_collated, "collated_input_ids_len": 100_000}),
    ]:
        clean = text_live[field]
        text_live[field] = bad
        with pytest.raises(InputError, match="runtime verification FAILED"):
            run_runtime_verification(**options, candidate_ids=[text_id], overwrite=True)
        text_live[field] = clean
        assert not (reports / "l4_reconstructed" / text_id).exists()


@pytest.mark.parametrize("modality", ["video", "images"])
def test_llamafactory_text_path_encodes_actual_messages(monkeypatch, modality):
    tokenizer = Mock(eos_token_id=9, padding_side="right")
    tokenizer.convert_tokens_to_ids.return_value = 7
    tokenizer.decode.return_value = "prompt <0.2 seconds>"
    processor = SimpleNamespace(tokenizer=tokenizer, image_processor=object(), video_processor=object())
    plugin = Mock()
    template = Mock(mm_plugin=plugin, efficient_eos=True)
    template.encode_multiturn.return_value = [([1, 7], [5, 6])]

    collator_calls: list[list[dict]] = []
    leak_dummy_mask = {"enabled": False}

    class _FakeCollator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __call__(self, features):
            collator_calls.append(features)
            feat = features[0]
            n = len(feat["input_ids"])
            pad_n = 3
            dummy_attn = [1, 0, 0] if leak_dummy_mask["enabled"] else [0, 0, 0]
            return {
                "input_ids": np.array([feat["input_ids"] + [99] * pad_n], dtype=np.int64),
                "attention_mask": np.array([feat["attention_mask"] + dummy_attn], dtype=np.int64),
                "labels": np.array([feat["labels"] + [-100] * pad_n], dtype=np.int64),
                "image_grid_thw": np.array([[1, 16, 16]], dtype=np.int64),
            }

    monkeypatch.setitem(sys.modules, "llamafactory.data.collator",
                        SimpleNamespace(SFTDataCollatorWith4DAttentionMask=_FakeCollator))
    monkeypatch.setitem(sys.modules, "llamafactory.data.template",
                        SimpleNamespace(get_template_and_fix_tokenizer=lambda *args: template))
    monkeypatch.setitem(sys.modules, "llamafactory.extras.constants", SimpleNamespace(IGNORE_INDEX=-100))
    monkeypatch.setitem(sys.modules, "llamafactory.hparams", SimpleNamespace(DataArguments=dict))
    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(AutoProcessor=Mock(from_pretrained=lambda *args, **kw: processor)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cfg = dict(model_name_or_path="fixture", cutoff_len=32, video_max_pixels=1024, video_min_pixels=256,
               image_min_pixels=256, image_max_pixels=1024, video_fps=2)
    messages = [{"role": "user", "content": "prompt"}, {"role": "assistant", "content": "target"}]
    runner = _build_llamafactory_cpu_runner(cfg, modality=modality)
    result = runner({"messages": messages})
    plugin.process_messages.assert_called_once_with(messages, [], [], [], processor)
    plugin._get_mm_inputs.assert_not_called()
    template.encode_multiturn.assert_called_once_with(tokenizer, plugin.process_messages.return_value, None, None)
    assert len(collator_calls) == 1
    assert collator_calls[0][0]["labels"] == [-100, -100, 5, 6, 9]
    assert result["actual_grid_thw"] == []
    assert result["actual_input_ids_len"] == 5
    assert result["actual_pad_token_count"] == 1
    assert result["actual_timestamps"] == ["<0.2 seconds>"]
    assert result["l4_frames"] == []
    assert result["collated_text_batch"] == dict(
        effective_text_input_ids_len=5,
        collated_input_ids_len=8,
        dummy_or_pad_token_count=3,
        collated_active_token_count=5,
        effective_attn_all_one=True,
        unmasked_dummy_token_count=0,
        unignored_dummy_label_count=0,
        collated_supervised_token_count=3,
        expected_supervised_token_count=3,
        collated_image_grid_thw=[[1, 16, 16]],
        dummy_tokens_fully_masked=True,
    )

    # Regression: if dummy image token enters attention_mask, runtime verification MUST fail.
    leak_dummy_mask["enabled"] = True
    leaked = runner({"messages": messages})
    assert leaked["collated_text_batch"]["unmasked_dummy_token_count"] == 1
    assert leaked["collated_text_batch"]["dummy_tokens_fully_masked"] is False
    ver = verify_sample_runtime_outputs(
        sample_lineage={
            "candidate_id": "__syn_no_image_refusal_000",
            "source_id": "__syn_no_image_refusal",
            "sample_kind": TEXT,
            "sample_index": 0,
            "num_frames": 0,
            "frames": [],
        },
        preflight_entry={"estimated_total_tokens": 5},
        modality=modality,
        cutoff_len=32,
        actual_grid_thw=[],
        actual_input_ids_len=5,
        actual_pad_token_count=0,
        actual_timestamps=[],
        l4_frames=[],
        collated_text_batch=leaked["collated_text_batch"],
    )
    assert ver["passed"] is False
    assert any("attention_mask" in err for err in ver["errors"])


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), 1e-310])
def test_invalid_fps_preserves_verified_bundle(tmp_path, monkeypatch, fps):
    args, _ = build_args(tmp_path)
    summary = build_fold_sft_dataset(**args, visual_refusal_count=4)
    import script.five_label.five_label_sft.build_dataset as builder
    writes = Mock(wraps=builder.safe_write_bytes)
    monkeypatch.setattr(builder, "safe_write_bytes", writes)
    with pytest.raises(InputError, match="video_fps"):
        build_fold_sft_dataset(**args, overwrite=True, visual_refusal_count=4, refusal_seed=7, video_fps=fps)
    writes.assert_not_called()
    assert verify(args, summary)["verified"]
