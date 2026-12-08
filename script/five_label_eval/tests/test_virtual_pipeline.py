"""Offline eval-only track, from actual encoded MP4s through frozen fake inference and scoring."""
import json
import shutil
import subprocess

import pytest

from script.checks.tests.test_virtual_dataset import _build_synthetic_dataset
from script.five_label_eval import exclusions, frames, freeze_virtual_subset, infer, manifest_convert, paths, score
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
        rows[sid] = {"视频帧率": "10", "视频总帧数": "120", "视频时长": "12", "断裂状态": "未断裂",
                     "异常_未夹紧": "是" if sid == "veval_slip" else "否",
                     "断裂时间点": "无", "断裂帧_前": "无", "断裂帧_后": "无"}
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
    obj = virtual.run(tmp_path, ds / "videos", batch, mode="event-anchor", resume=True)
    assert obj["complete"], obj["sources"]
    assert {c["role"] for c in obj["candidates"]} == {"pre", "fracture", "post", "no_fracture", "unclamped"}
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

    labels = {key: ("未断裂" if key == "断裂状态" else "无法判断") if isinstance(values, list)
              else dict.fromkeys(values, "否") for key, values in OPTIONS.items()}
    for cid, c in app.candidates.items():
        labels["异常情况"]["未夹紧"] = "是" if c["source_id"] == "veval_slip" else "否"
        app.save(dict(candidate_id=cid, manifest_sha256=app.manifest_sha256, clip_sha256=c["clip_sha256"],
                      expected_review_id=None, review_status="confirmed", labels=labels))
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
    dump(ds / "eval_pairs.json", [{"pair_id": "slip", "field": "异常情况.未夹紧", "positive_source_id": "veval_slip",
                                   "positive_role": "unclamped", "negative_source_id": "veval_control",
                                   "negative_role": "no_fracture"}])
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
    no_image[0]["input_review_id"] = "inapplicable-audit"
    with pytest.raises(score.InputError, match="no-image control"):
        score.score(manifest, reviews, no_image)
    by_cid = {r["candidate_id"]: r for r in reviews}
    # Controlled predictions give an independent exact check on both pair denominators.
    for pred in predictions:
        pred.update(raw_output=json.dumps(by_cid[pred["candidate_id"]]["labels"], ensure_ascii=False), status="success")
    scored = score.score(manifest, reviews, predictions)
    pairs = scored["groups"]["virtual"]["counterfactual_pairs"]
    assert pairs["full_clip"]["value"] == 1
    assert pairs["actual_input"]["denominator"] == 0
    assert "counterfactual_pairs" not in scored["groups"]["real"]
    bound = []
    audit_by_id = {row["candidate_id"]: row for row in audit}
    for pred in predictions:
        pred["input_review_id"] = "audit-" + pred["candidate_id"]
        bound.append({**audit_by_id[pred["candidate_id"]],
                      **{k: pred[k] for k in (*score.REQUEST_KEYS, "input_review_id")}})
    actual = score.score(manifest, reviews, predictions, bound)
    assert actual["groups"]["virtual"]["counterfactual_pairs"]["actual_input"]["value"] == 1

    next(p for p in predictions if p["candidate_id"].startswith("veval_slip"))["status"] = "timeout"
    assert score.score(manifest, reviews, predictions, bound)["groups"]["virtual"]["counterfactual_pairs"]["full_clip"]["value"] == 0
    tampered = json.loads(snapshot)
    tampered["candidate_ids"].append("video_0001")
    dump(selection, tampered)
    with pytest.raises(score.InputError):
        exclusions.load_candidate_selection(selection)


@pytest.mark.parametrize(("cid", "sid"), [("veval_camouflaged", "video_0001"), ("clip", "veval_source")])
def test_training_entry_rejects_reserved_ids_even_when_marked_real(cid, sid):
    with pytest.raises(score.InputError, match="permanently forbidden"):
        data_guards.assert_no_fold_leakage(None, [dict(candidate_id=cid, source_id=sid, source_type="real")])
