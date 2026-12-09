"""Offline eval-only track, from actual encoded MP4s through frozen fake inference and scoring."""
import json
import shutil
import subprocess

import pytest

from script.checks.tests.test_virtual_dataset import _build_synthetic_dataset
from script.five_label_eval import backends, exclusions, frames, freeze_virtual_subset, infer, manifest_convert, paths, score
from script.five_label_sft import data_guards
from script.subvideo_generation import virtual
from script.subvideo_review.server import OPTIONS, ReviewApp, ReviewError


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def test_virtual_pipeline(tmp_path, monkeypatch):
    virtual_root = tmp_path / "data/virtual"
    payloads, rows = {}, {}
    for sid, color in (("veval_slip", "red"), ("veval_control", "blue"), ("veval_break", "yellow")):
        path = tmp_path / (sid + ".mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:size=48x32:rate=10",
                        "-t", "12", "-c:v", "libx264", str(path)], check=True)
        payloads[sid] = path.read_bytes()
        rows[sid] = {"视频帧率": "10", "视频总帧数": "120", "视频时长": "12",
                     "断裂状态": " 未断裂 " if sid == "veval_slip" else "未断裂",
                     "异常_未夹紧": " 是 " if sid == "veval_slip" else "否",
                     "断裂时间点": " 无 " if sid == "veval_slip" else "无",
                     "断裂帧_前": " 无 " if sid == "veval_slip" else "无",
                     "断裂帧_后": " 无 " if sid == "veval_slip" else "无"}
    rows["veval_break"].update(断裂状态="发生断裂", 断裂时间点="6", 断裂帧_前="59", 断裂帧_后="60")
    ds = _build_synthetic_dataset(virtual_root, dataset_id="eval-virtual-v1", video_payloads=payloads, row_overrides=rows)
    package = ds / "manifest.json"
    package_obj = json.loads(package.read_bytes())
    for item in package_obj["videos"]:
        item.update(frames=120, fps=10, duration_s=12)
    dump(package, package_obj)
    (tmp_path / "docs").mkdir()
    shutil.copy(paths.REPO_ROOT / "docs/label.md", tmp_path / "docs/label.md")
    (tmp_path / "config").mkdir()
    shutil.copy(paths.REPO_ROOT / paths.CONFIG_RELATIVE, tmp_path / paths.CONFIG_RELATIVE)
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(exclusions, "REPO_ROOT", tmp_path)
    batch = ds / "sub_video"
    encode = virtual._encode
    def interrupt_after_first_source(*args, **kwargs):
        encode(*args, **kwargs)
        raise InterruptedError("synthetic checkpoint interruption")

    with monkeypatch.context() as first_run:
        first_run.setattr(virtual, "_encode", interrupt_after_first_source)
        with pytest.raises(InterruptedError):
            virtual.run(tmp_path, ds / "videos", batch, mode="event-anchor", plan_only=True)
    assert len(json.loads((batch / "manifest.json").read_bytes())["sources"]) == 1

    # Also verify mid-source interruption (after 1st clip of veval_break is linked & checkpointed).
    real_event_clip = virtual._event_clip

    def interrupt_before_second_break_clip(path, destination, candidate, media):
        if candidate["source_video_id"] == "veval_break" and candidate["role"] == "fracture":
            raise KeyboardInterrupt("synthetic mid-source interruption")
        return real_event_clip(path, destination, candidate, media)

    with monkeypatch.context() as mid_run:
        mid_run.setattr(virtual, "_event_clip", interrupt_before_second_break_clip)
        with pytest.raises(KeyboardInterrupt):
            virtual.run(tmp_path, ds / "videos", batch, mode="event-anchor", resume=True)
    mid_manifest = json.loads((batch / "manifest.json").read_bytes())
    break_entries = [c for c in mid_manifest["candidates"] if c["source_video_id"] == "veval_break"]
    assert any(c["status"] == "cropped" for c in break_entries)
    assert any(c["status"] != "cropped" for c in break_entries)

    # Older event_policy_version checkpoints (v1/v2) must be refused on --resume so stale window bounds are never reused.
    saved_mid = (batch / "manifest.json").read_bytes()
    for stale_ver in (1, 2):
        stale_manifest = json.loads(saved_mid)
        stale_manifest["identity"]["inputs"]["event_policy_version"] = stale_ver
        dump(batch / "manifest.json", stale_manifest)
        with pytest.raises(virtual.VirtualError, match="input identity differs"):
            virtual.run(tmp_path, ds / "videos", batch, mode="event-anchor", resume=True)
    (batch / "manifest.json").write_bytes(saved_mid)

    obj = virtual.run(tmp_path, ds / "videos", batch, mode="event-anchor", resume=True)
    assert obj["complete"], obj["sources"]
    assert {c["role"] for c in obj["candidates"]} == {"pre", "fracture", "post", "no_fracture", "unclamped"}
    assert [c["role"] for c in obj["candidates"] if c["source_video_id"] == "veval_slip"] == ["unclamped"]
    with pytest.raises(ReviewError):
        ReviewApp(tmp_path, manifest=batch / "manifest.json")
    with pytest.raises(ReviewError):
        ReviewApp(tmp_path, domain="virtual", records=tmp_path / "data/subvideo-review/reviews.json")
    app = ReviewApp(tmp_path, domain="virtual")
    before = package.read_bytes()
    package.write_bytes(before + b" ")
    with pytest.raises(ReviewError):
        app.assert_manifest()
    with pytest.raises(ReviewError):
        ReviewApp(tmp_path, domain="virtual")
    package.write_bytes(before)
    assert app.source_preview_available("veval_slip")
    with app.source_media("veval_slip") as (stream, _, _):
        assert stream.read() == payloads["veval_slip"]

    for cid, c in app.candidates.items():
        clip_labels = {key: ("未断裂" if key == "断裂状态" else "无法判断") if isinstance(values, list)
                       else dict.fromkeys(values, "否") for key, values in OPTIONS.items()}
        clip_labels["异常情况"]["未夹紧"] = "是" if c["source_id"] == "veval_slip" else "否"
        if c["source_id"] == "veval_break" and c["window"]["window_role"] == "fracture":
            clip_labels["断裂状态"] = "发生断裂"
            clip_labels["断裂模式"] = "脆性断裂"
            clip_labels["断裂位置"] = "标距内"
        app.save(dict(candidate_id=cid, manifest_sha256=app.manifest_sha256, clip_sha256=c["clip_sha256"],
                      expected_review_id=None, review_status="confirmed", labels=clip_labels))
    reviews = [json.loads(line) for line in app.export().splitlines()]
    inputs = ds / "eval_inputs"
    records_path = inputs / "records.jsonl"
    forbidden = tmp_path / "data/subvideo-review/leaked"
    assert frames.main(["--profile", "virtual-eval-v1", "--output", str(records_path), "--out-dir", str(forbidden)]) == 2
    assert not forbidden.exists() and not records_path.exists()
    assert frames.main(["--profile", "virtual-eval-v1", "--output", str(records_path), "--out-dir", str(inputs)]) == 0
    assert json.loads((inputs / "lineage_summary.json").read_bytes())["frame_index_coverage"] == 1
    records = {r["candidate_id"]: r for r in frames.read_records(records_path)}
    audit = []
    for review in reviews:
        record = records[review["candidate_id"]]
        assert len(record["frames"]) == 8
        fields = {}
        for key, value in review["labels"].items():
            if isinstance(value, dict):
                fields[key] = {k: {"evidence": "sufficient", "label": v} for k, v in value.items()}
            else:
                fields[key] = {"evidence": "sufficient", "label": value}
        audit.append({**{k: record[k] for k in ("candidate_id", "clip_sha256", "manifest_sha256", "input_id")},
                      "review_status": "confirmed", "fields": fields})
    audit_path = inputs / "input_reviews.jsonl"
    write_rows(audit_path, audit)
    dump(ds / "eval_pairs.json", [
        {"pair_id": "slip", "field": "异常情况.未夹紧", "positive_source_id": "veval_slip",
         "positive_role": "unclamped", "negative_source_id": "veval_control",
         "negative_role": "no_fracture"},
        {"pair_id": "break", "field": "断裂状态", "positive_source_id": "veval_break",
         "positive_role": "fracture", "negative_source_id": "veval_control",
         "negative_role": "no_fracture"},
    ])
    args = ["--project-root", str(tmp_path)]
    assert freeze_virtual_subset.main(args) == 0
    assert freeze_virtual_subset.main(args + ["--verify"]) == 0
    selection = tmp_path / "data/eval-subsets/eval-virtual-v1.json"
    snapshot = selection.read_bytes()
    with audit_path.open("a") as out:
        out.write("\n")
    assert freeze_virtual_subset.main(args + ["--verify"]) == 2
    assert selection.read_bytes() == snapshot
    write_rows(audit_path, audit)
    manifest_path = inputs / "scoring.json"
    convert_args = ["--input", str(batch / "manifest.json"), "--output", str(manifest_path),
                    "--candidate-ids", str(selection)]
    alias = inputs / "alias"
    alias.symlink_to(tmp_path / "data", target_is_directory=True)
    for bad in (forbidden, alias / "new.json"):
        assert manifest_convert.main(["--input", str(batch / "manifest.json"), "--source-type", "virtual",
                                      "--output", str(bad)]) == 2
        assert not bad.exists()
    assert manifest_convert.main(convert_args) == 2
    assert manifest_convert.main(convert_args + ["--source-type", "virtual"]) == 0
    manifest = json.loads(manifest_path.read_bytes())
    predictions = infer.plan_predictions(list(records.values()), manifest, "fake-run", "fake-prompt")
    video_preds = infer.plan_predictions(list(records.values()), manifest, "fake-video", "fake-prompt", modality="video")
    assert score.score(manifest, reviews, video_preds)["groups"]["virtual"]["full_clip"]["clips"] == len(records)
    broken = [dict(p, input_id="video:8f:wrong-digest") for p in video_preds]
    with pytest.raises(score.InputError, match="prediction input differs"):
        score.score(manifest, reviews, broken)
    no_image = [dict(p, input_id="no_image:" + p["input_id"]) for p in predictions]
    assert score.score(manifest, reviews, no_image)["groups"]["virtual"]["counterfactual_pairs"]["actual_input"]["denominator"] == 0
    assert score.score(manifest, reviews, no_image, audit)["groups"]["virtual"]["counterfactual_pairs"]["actual_input"]["denominator"] == 0
    mixed_channel = [no_image[0], *predictions[1:]]
    with pytest.raises(score.InputError, match="mix input channels"):
        score.score(manifest, reviews, mixed_channel)
    no_image[0]["input_review_id"] = "inapplicable-audit"
    with pytest.raises(score.InputError, match="no-image control"):
        score.score(manifest, reviews, no_image)
    by_cid = {r["candidate_id"]: r for r in reviews}
    # Controlled predictions give an independent exact check on both pair denominators.
    for pred in predictions:
        pred.update(raw_output=json.dumps(by_cid[pred["candidate_id"]]["labels"], ensure_ascii=False), status="success")
    for pred in video_preds:
        pred.update(raw_output=json.dumps(by_cid[pred["candidate_id"]]["labels"], ensure_ascii=False), status="success")
    scored = score.score(manifest, reviews, predictions)
    pairs = scored["groups"]["virtual"]["counterfactual_pairs"]
    assert pairs["full_clip"]["numerator"] == 2 and pairs["full_clip"]["denominator"] == 2
    assert pairs["actual_input"]["denominator"] == 0
    assert "counterfactual_pairs" not in scored["groups"]["real"]
    bound = []
    audit_by_id = {row["candidate_id"]: row for row in audit}
    for pred in predictions:
        pred["input_review_id"] = "audit-" + pred["candidate_id"]
        bound.append({**audit_by_id[pred["candidate_id"]],
                      **{k: pred[k] for k in (*score.REQUEST_KEYS, "input_review_id")}})
    actual = score.score(manifest, reviews, predictions, bound)
    assert actual["groups"]["virtual"]["counterfactual_pairs"]["actual_input"]["numerator"] == 2
    assert actual["groups"]["virtual"]["counterfactual_pairs"]["actual_input"]["denominator"] == 2

    # Missing one side of a pair must preserve the audited denominator (1/2, never 1/1 or binding failure).
    missing_slip_preds = [p for p in predictions if not p["candidate_id"].startswith("veval_slip")]
    missing_bound = score.score(manifest, reviews, missing_slip_preds, bound)["groups"]["virtual"]["counterfactual_pairs"]
    assert (missing_bound["full_clip"]["numerator"], missing_bound["full_clip"]["denominator"]) == (1, 2)
    assert (missing_bound["actual_input"]["numerator"], missing_bound["actual_input"]["denominator"]) == (1, 2)

    # Dropping the missing side's audit row cannot shrink the denominator to 1/1.
    partial_bound = [row for row in bound if not row["candidate_id"].startswith("veval_slip")]
    with pytest.raises(score.InputError, match="complete visibility audits"):
        score.score(manifest, reviews, missing_slip_preds, partial_bound)

    # Standalone frozen eight-frame audits work directly on visual channels (images and video) when predictions omit a clip.
    plain_missing_images = [{**p, "input_review_id": None} for p in missing_slip_preds]
    missing_standalone = score.score(manifest, reviews, plain_missing_images, audit)["groups"]["virtual"]["counterfactual_pairs"]
    assert (missing_standalone["actual_input"]["numerator"], missing_standalone["actual_input"]["denominator"]) == (1, 2)
    missing_video = [p for p in video_preds if not p["candidate_id"].startswith("veval_slip")]
    missing_video_scored = score.score(manifest, reviews, missing_video, audit)["groups"]["virtual"]["counterfactual_pairs"]
    assert (missing_video_scored["actual_input"]["numerator"], missing_video_scored["actual_input"]["denominator"]) == (1, 2)

    # Request-bound audits remain forbidden on no-image controls.
    no_image_clean = [dict(p, input_id="no_image:" + p["input_id"], input_review_id=None) for p in predictions]
    with pytest.raises(score.InputError, match="no-image control"):
        score.score(manifest, reviews, no_image_clean, bound)

    # Generate real infer.run_inference sidecar .meta.json files (modality='vision_text' / 'video_text' / 'text_only')
    # and verify score.main() accepts them on both non-empty and zero-prediction runs.
    class _StubBackend:
        backend_name = "stub"

        def __init__(self, labels_by_cid):
            self._labels = labels_by_cid

        def run_identity(self):
            return {"backend": "stub"}

        def infer_one(self, req):
            return backends.InferenceResult(
                status="success",
                raw_output=json.dumps(self._labels[req.candidate_id], ensure_ascii=False),
                latency_seconds=0.01,
            )

        def close(self):
            pass

    labels_by_cid = {cid: row["labels"] for cid, row in by_cid.items()}
    reviews_path = inputs / "exported_reviews.jsonl"
    write_rows(reviews_path, reviews)
    for chan_idx, (chan_modality, chan_no_image, expected_pair_den) in enumerate((
        ("images", False, 2),
        ("video", False, 2),
        ("images", True, 0),
    )):
        pred_file = inputs / f"real_infer_{chan_idx}.jsonl"
        meta_file = inputs / f"real_infer_{chan_idx}.jsonl.meta.json"
        infer.run_inference(
            list(records.values()),
            manifest,
            backend=_StubBackend(labels_by_cid),
            run_id=f"real-run-{chan_idx}",
            prompt_id="fake-prompt",
            prompt_text="prompt",
            model_id="stub-model",
            frames_dir=None if chan_no_image else inputs,
            timeout_seconds=10.0,
            decode_config={"temperature": 0.0, "max_tokens": 128, "top_p": None, "seed": None},
            output_path=pred_file,
            meta_output_path=meta_file,
            eval_subset_id="eval-virtual-v1",
            no_image=chan_no_image,
            modality=chan_modality,
            num_frames=8,
        )
        # Non-empty predictions + auto-discovered real infer .meta.json + standalone audit
        out_nonempty = inputs / f"real_score_nonempty_{chan_idx}"
        assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                           "--predictions", str(pred_file), "--input-reviews", str(audit_path),
                           "--output", str(out_nonempty)]) == 0
        got_pairs = json.loads((out_nonempty / "results.json").read_bytes())["groups"]["virtual"]["counterfactual_pairs"]
        assert (got_pairs["actual_input"]["numerator"], got_pairs["actual_input"]["denominator"]) == (
            expected_pair_den, expected_pair_den
        )
        # Zero predictions + same real infer .meta.json + standalone audit
        zero_pred_file = inputs / f"real_infer_zero_{chan_idx}.jsonl"
        zero_pred_file.write_text("", encoding="utf-8")
        (inputs / f"real_infer_zero_{chan_idx}.jsonl.meta.json").write_bytes(meta_file.read_bytes())
        out_zero = inputs / f"real_score_zero_{chan_idx}"
        assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                           "--predictions", str(zero_pred_file), "--input-reviews", str(audit_path),
                           "--output", str(out_zero)]) == 0
        zero_pairs = json.loads((out_zero / "results.json").read_bytes())["groups"]["virtual"]["counterfactual_pairs"]
        assert (zero_pairs["actual_input"]["numerator"], zero_pairs["actual_input"]["denominator"]) == (0, expected_pair_den)

    # Zero-prediction batches must establish channel via validated run_meta (fail closed if missing or wrong subset).
    visual_meta = json.loads((inputs / "real_infer_0.jsonl.meta.json").read_bytes())
    visual_meta_for_bound = {**visual_meta, "run_id": "fake-run", "model_id": "fake", "prompt_id": "fake-prompt"}
    video_meta = json.loads((inputs / "real_infer_1.jsonl.meta.json").read_bytes())
    no_image_meta = json.loads((inputs / "real_infer_2.jsonl.meta.json").read_bytes())
    with pytest.raises(score.InputError, match="run_meta"):
        score.score_with_meta(manifest, reviews, [], audit)
    empty_images = score.score_with_meta(manifest, reviews, [], audit, run_meta=visual_meta)["groups"]["virtual"]["counterfactual_pairs"]
    assert (empty_images["full_clip"]["numerator"], empty_images["full_clip"]["denominator"]) == (0, 2)
    assert (empty_images["actual_input"]["numerator"], empty_images["actual_input"]["denominator"]) == (0, 2)
    empty_bound = score.score_with_meta(manifest, reviews, [], bound, run_meta=visual_meta_for_bound)["groups"]["virtual"]["counterfactual_pairs"]
    assert (empty_bound["actual_input"]["numerator"], empty_bound["actual_input"]["denominator"]) == (0, 2)
    empty_video = score.score_with_meta(manifest, reviews, [], audit, run_meta=video_meta)["groups"]["virtual"]["counterfactual_pairs"]
    assert (empty_video["actual_input"]["numerator"], empty_video["actual_input"]["denominator"]) == (0, 2)
    empty_no_image = score.score_with_meta(manifest, reviews, [], audit, run_meta=no_image_meta)["groups"]["virtual"]["counterfactual_pairs"]
    assert empty_no_image["actual_input"]["denominator"] == 0
    with pytest.raises(score.InputError, match="no-image control"):
        score.score_with_meta(manifest, reviews, [], bound, run_meta=no_image_meta)
    with pytest.raises(score.InputError, match="run_meta channel"):
        score.score_with_meta(manifest, reviews, predictions, audit, run_meta={**no_image_meta, "run_id": "fake-run", "model_id": "fake", "prompt_id": "fake-prompt"})

    # Reject missing or mismatched eval_subset_id on zero-prediction run_meta without writing output dir.
    no_subset_meta = {k: v for k, v in no_image_meta.items() if k != "eval_subset_id"}
    wrong_subset_meta = {**no_image_meta, "eval_subset_id": "eval-dev-v1"}
    with pytest.raises(score.InputError, match="eval_subset_id"):
        score.score_with_meta(manifest, reviews, [], audit, run_meta=no_subset_meta)
    with pytest.raises(score.InputError, match="eval_subset_id"):
        score.score_with_meta(manifest, reviews, [], audit, run_meta=wrong_subset_meta)

    empty_preds_path = inputs / "empty_preds.jsonl"
    empty_preds_path.write_text("", encoding="utf-8")
    bad_meta_path = inputs / "unrelated_no_subset.meta.json"
    dump(bad_meta_path, no_subset_meta)
    rejected_out = inputs / "rejected_empty_score_out"
    assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                       "--predictions", str(empty_preds_path), "--input-reviews", str(audit_path),
                       "--run-meta", str(bad_meta_path), "--output", str(rejected_out)]) == 2
    assert not rejected_out.exists()

    wrong_meta_path = inputs / "wrong_subset.meta.json"
    dump(wrong_meta_path, wrong_subset_meta)
    assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                       "--predictions", str(empty_preds_path), "--input-reviews", str(audit_path),
                       "--run-meta", str(wrong_meta_path), "--output", str(rejected_out)]) == 2
    assert not rejected_out.exists()

    # Explicitly passing an empty --input-reviews file must fail closed (both with predictions and with zero predictions),
    # while omitting --input-reviews (full-clip-only scoring) still succeeds cleanly.
    empty_audit_file = inputs / "empty_input_reviews.jsonl"
    empty_audit_file.write_text("   \n", encoding="utf-8")
    rejected_empty_audit = inputs / "rejected_empty_audit_out"
    assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                       "--predictions", str(inputs / "real_infer_0.jsonl"),
                       "--input-reviews", str(empty_audit_file),
                       "--output", str(rejected_empty_audit)]) == 2
    assert not rejected_empty_audit.exists()
    # Zero predictions + valid visual run_meta + explicit empty --input-reviews must specifically hit the empty-audit guard.
    with pytest.raises(score.InputError, match="empty input_reviews"):
        score.score_with_meta(manifest, reviews, [], [], run_meta=visual_meta)
    assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                       "--predictions", str(inputs / "real_infer_zero_0.jsonl"),
                       "--input-reviews", str(empty_audit_file),
                       "--output", str(rejected_empty_audit)]) == 2
    assert not rejected_empty_audit.exists()
    full_only_out = inputs / "full_only_score_out"
    assert score.main(["--manifest", str(manifest_path), "--reviews", str(reviews_path),
                       "--predictions", str(inputs / "real_infer_0.jsonl"),
                       "--output", str(full_only_out)]) == 0
    assert json.loads((full_only_out / "results.json").read_bytes())["groups"]["virtual"]["counterfactual_pairs"]["actual_input"]["denominator"] == 0

    next(p for p in predictions if p["candidate_id"].startswith("veval_slip"))["status"] = "timeout"
    timeout_pairs = score.score(manifest, reviews, predictions, bound)["groups"]["virtual"]["counterfactual_pairs"]
    assert (timeout_pairs["full_clip"]["numerator"], timeout_pairs["full_clip"]["denominator"]) == (1, 2)
    assert (timeout_pairs["actual_input"]["numerator"], timeout_pairs["actual_input"]["denominator"]) == (1, 2)
    tampered = json.loads(snapshot)
    tampered["candidate_ids"].append("video_0001")
    dump(selection, tampered)
    with pytest.raises(score.InputError):
        exclusions.load_candidate_selection(selection)


@pytest.mark.parametrize(("cid", "sid"), [("veval_camouflaged", "video_0001"), ("clip", "veval_source")])
def test_training_entry_rejects_reserved_ids_even_when_marked_real(cid, sid):
    with pytest.raises(score.InputError, match="permanently forbidden"):
        data_guards.assert_no_fold_leakage(None, [dict(candidate_id=cid, source_id=sid, source_type="real")])


def test_window_mode_resume_completes_unregistered_sources_after_mid_source_interrupt(tmp_path, monkeypatch):
    videos = tmp_path / "inputs"
    videos.mkdir()
    for name, secs, color in (("a.mp4", "25", "red"), ("b.mp4", "10", "blue")):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:size=48x32:rate=5",
                        "-t", secs, "-c:v", "libx264", str(videos / name)], check=True)
    out = tmp_path / "out"
    real_crop = virtual.base.crop_video

    def interrupt_second_window(path, destination, candidate, media):
        if candidate["source_video_id"] == "a" and candidate["sequence"] == 2:
            raise KeyboardInterrupt("mid-source interrupt in window mode")
        return real_crop(path, destination, candidate, media)

    with monkeypatch.context() as ctx:
        ctx.setattr(virtual.base, "crop_video", interrupt_second_window)
        with pytest.raises(KeyboardInterrupt):
            virtual.run(tmp_path, videos, out)
    partial = json.loads((out / "manifest.json").read_bytes())
    assert [s["video_id"] for s in partial["sources"]] == ["a"]
    assert partial["complete"] is False

    resumed = virtual.run(tmp_path, videos, out, resume=True)
    assert resumed["complete"] is True
    assert {s["video_id"] for s in resumed["sources"]} == {"a", "b"}
    assert len([c for c in resumed["candidates"] if c["source_video_id"] == "a"]) == 2
    assert len([c for c in resumed["candidates"] if c["source_video_id"] == "b"]) == 1
    assert all(c["status"] == "cropped" for c in resumed["candidates"])


def test_summary_write_failure_preserves_cropped_clip_and_resumes_without_reencode(tmp_path, monkeypatch):
    videos = tmp_path / "inputs"
    videos.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=green:size=48x32:rate=5",
                    "-t", "25", "-c:v", "libx264", str(videos / "a.mp4")], check=True)
    out = tmp_path / "out"
    real_atomic = virtual.base._atomic_json
    failed_once = False

    def fail_summary_after_first_clip(target, payload):
        nonlocal failed_once
        if (target.name == "summary.json" and not failed_once
                and payload.get("candidate_status", {}).get("cropped", 0) >= 1):
            failed_once = True
            raise OSError("simulated summary.json disk error")
        return real_atomic(target, payload)

    with monkeypatch.context() as ctx:
        ctx.setattr(virtual.base, "_atomic_json", fail_summary_after_first_clip)
        with pytest.raises(OSError, match="simulated summary.json"):
            virtual.run(tmp_path, videos, out)

    checkpoint = json.loads((out / "manifest.json").read_bytes())
    cropped = [c["candidate_id"] for c in checkpoint["candidates"] if c["status"] == "cropped"]
    assert len(cropped) == 1

    encoded_on_resume = []
    real_crop = virtual.base.crop_video

    def track_crop(path, destination, candidate, media):
        encoded_on_resume.append(candidate["candidate_id"])
        return real_crop(path, destination, candidate, media)

    with monkeypatch.context() as ctx:
        ctx.setattr(virtual.base, "crop_video", track_crop)
        resumed = virtual.run(tmp_path, videos, out, resume=True)

    assert resumed["complete"] is True
    assert cropped[0] not in encoded_on_resume
    assert len(encoded_on_resume) == 1
    assert json.loads((out / "summary.json").read_bytes())["complete"] is True


def test_actual_input_pairs_keep_sufficient_same_and_reversed_labels_in_denominator():
    def make_row(cid, sid, full_val, input_val, pred_val):
        full_labels = {"断裂状态": "未断裂", "断裂模式": "无法判断", "断裂位置": "无法判断",
                       "异常情况": {"未夹紧": full_val, "视频异常": "否", "爆炸性断裂": "否"},
                       "断裂现象": {"伸长": "否", "颈缩": "否", "开裂": "否", "界面分离": "否", "断后脱夹": "否"}}
        truth = score.human_truth(full_labels)
        input_truth = {f: dict(cell) for f, cell in truth.items()}
        input_truth["异常情况.未夹紧"] = score.truth_cell("异常情况.未夹紧", input_val)
        input_evidence = {f: "sufficient" for f in score.FIELDS}
        pred_labels = {**full_labels, "异常情况": {**full_labels["异常情况"], "未夹紧": pred_val}}
        return {
            "sample": {"candidate_id": cid, "source_id": sid, "source_type": "virtual"},
            "truth": truth,
            "input_truth": input_truth,
            "input_evidence": input_evidence,
            "extraction": score.extract(json.dumps(pred_labels, ensure_ascii=False)),
        }

    pairs = [
        {"pair_id": "same_sufficient", "field": "异常情况.未夹紧",
         "positive_candidate_id": "veval_p1", "negative_candidate_id": "veval_n1"},
        {"pair_id": "reversed_sufficient", "field": "异常情况.未夹紧",
         "positive_candidate_id": "veval_p2", "negative_candidate_id": "veval_n2"},
    ]
    rows = [
        # Pair 1: 8f independent audit says both sides are sufficient '否'; model predicts '否'/'否' -> matches 8f truth (1/1).
        make_row("veval_p1", "veval_s1", "是", "否", "否"),
        make_row("veval_n1", "veval_s2", "否", "否", "否"),
        # Pair 2: 8f independent audit reverses to '否'/'是'; model predicts '是'/'否' -> stays in denominator, wrong on 8f (0/1).
        make_row("veval_p2", "veval_s3", "是", "否", "是"),
        make_row("veval_n2", "veval_s4", "否", "是", "否"),
    ]
    res = score.counterfactual_pairs(pairs, rows)
    assert (res["full_clip"]["numerator"], res["full_clip"]["denominator"]) == (1, 2)
    assert (res["actual_input"]["numerator"], res["actual_input"]["denominator"]) == (1, 2)


def test_event_anchor_candidate_ids_never_collide_between_no_suffix_and_no_fracture(tmp_path):
    virtual_root = tmp_path / "data/virtual"
    payloads, rows = {}, {}
    for sid, color in (("veval_control", "blue"), ("veval_control_no", "yellow")):
        path = tmp_path / (sid + ".mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:size=48x32:rate=10",
                        "-t", "12", "-c:v", "libx264", str(path)], check=True)
        payloads[sid] = path.read_bytes()
    rows["veval_control"] = {"视频帧率": "10", "视频总帧数": "120", "视频时长": "12", "断裂状态": "未断裂",
                             "异常_未夹紧": "否", "断裂时间点": "无", "断裂帧_前": "无", "断裂帧_后": "无"}
    rows["veval_control_no"] = {"视频帧率": "10", "视频总帧数": "120", "视频时长": "12", "断裂状态": "发生断裂",
                                "异常_未夹紧": "否", "断裂时间点": "2.0", "断裂帧_前": "19", "断裂帧_后": "20"}
    ds = _build_synthetic_dataset(virtual_root, dataset_id="eval-virtual-v1", video_payloads=payloads, row_overrides=rows)
    package = ds / "manifest.json"
    package_obj = json.loads(package.read_bytes())
    for item in package_obj["videos"]:
        item.update(frames=120, fps=10, duration_s=12)
    dump(package, package_obj)

    obj = virtual.run(tmp_path, ds / "videos", ds / "sub_video", mode="event-anchor")
    assert obj["complete"] is True
    cids = [c["candidate_id"] for c in obj["candidates"]]
    out_paths = [c["output_path"] for c in obj["candidates"]]
    assert len(cids) == len(set(cids))
    assert len(out_paths) == len(set(out_paths))
    assert all(cid.startswith("veval_") for cid in cids)
