"""Regression cases for the real development cohort, plus synthetic visibility edges."""
import json

from fastapi.testclient import TestClient
import pytest

from script.streaming_data.anchors import event_anchors
from script.streaming_data.derive_labels import derive_streaming_target as target
from script.streaming_data.extract_prefix import _validate_training_entry, sample_causal_prefix
from script.streaming_data.generate import main, replay_rows
from script.streaming_data.timeline_annotator import create_app


@pytest.fixture(scope="module")
def dev(tmp_path_factory):
    path = tmp_path_factory.mktemp("v2") / "review.json"
    app = TestClient(create_app(path))
    entries = {s["source_id"]: s for s in app.get("/api/sources").json()["sources"]}
    return app, path, entries


def test_partial_review_and_unknown_resolution(dev):
    app, path, entries = dev
    data = {"qa_status": "reviewed", "anomaly_reviewed": True, "necking_status": "no_visible_necking"}
    assert app.put("/api/sources/video_0021", json=data).status_code == 422
    data.update(fracture_range_lower_sec=3, boundary_reviewed=True)
    r = app.put("/api/sources/video_0021", json=data)
    assert r.status_code == 200 and r.json()["fracture_range_upper_sec"] is None
    assert app.put("/api/sources/video_0021", json=data).status_code == 409
    restart = TestClient(create_app(path))
    for t, expected in [(3, "未断裂"), (3.04, "无法判断")]:
        result = restart.get(f"/api/preview_samples/video_0021?t_end={t}").json()
        assert result["derived_target"]["head_state"] == expected
    assert entries["video_0096"]["source_video_anomaly_unknown"]
    data.update(fracture_range_lower_sec=None, delamination_reviewed=True, necking_status="unjudgeable",
                has_delamination=None if entries["video_0096"]["is_composite"] else False)
    r = app.put("/api/sources/video_0096", json=data)
    assert r.status_code == 200, r.text
    assert not r.json()["source_video_anomaly_unknown"]
    assert r.json()["video_anomaly_unknown_spans"] == []
    assert "video_anomaly_unknown" not in r.json()["audit_flags"]
    assert app.get("/api/timestamps/video_0006").status_code == 403


def test_preflight_and_freeze(dev, tmp_path):
    app, path, entries = dev
    s = entries["video_0046"]
    args = ["--timeline", str(path), "--fold", "0", "--source-id", s["source_id"]]
    dest = tmp_path / "pilot"
    with pytest.raises(ValueError, match="v2"):
        main(args + ["--output-dir", str(dest)])
    assert not dest.exists()
    with pytest.raises(ValueError, match="authoritative split"):
        _validate_training_entry(dict(s, fold_assignment={"fold_0": "train"}), fold=0, split="train")
    valid = dict(qa_status="reviewed", necking_status="has_necking", necking_site="标距内",
                 anomaly_reviewed=True, t_necking_start=4.8)
    for bad in (dict(t_necking_start=s["t_frac_post"]), dict(t_necking_start=4.80001),
                dict(necking_site=None), dict(anomaly_reviewed=False), dict(necking_status="pending")):
        assert app.put("/api/sources/video_0046", json=valid | bad).status_code == 422
    assert app.put("/api/sources/video_0046", json=valid).status_code == 200
    main(args + ["--output-dir", str(dest)])
    assert json.loads((dest / "schedule.json").read_text())["pilot"]
    assert (dest / "replay.jsonl").stat().st_size
    with pytest.raises(FileExistsError):
        main(args + ["--output-dir", str(dest)])


def test_all_dev_schedules_and_preview_clocks(dev):
    app, _, entries = dev
    assert len(entries) == 87
    assert sum(e["historical_necking"] == "是" for e in entries.values()) == 35
    exact = 0
    for sid, e in entries.items():
        pts = app.get("/api/timestamps/" + sid).json()
        plan, skipped = event_anchors(e, pts)
        assert plan and all(pts[p["end_frame"]] == p["t_end"] >= 0.6 for p in plan)
        assert all(b["t_end"] - a["t_end"] >= .25 - 1e-9 for a, b in zip(plan, plan[1:]))
        if sid == "video_0012":
            assert any(row["reason"] in ("same_frame", "spacing") for row in skipped)
        if sid == "video_0069":
            assert plan[-1]["t_end"] == pts[-1]
        pre, post = e["t_frac_pre"], e["t_frac_post"]
        if pre is not None:
            exact += 1
            mid = (pre + post) / 2
            indices, times = sample_causal_prefix(pts, pre)
            assert sample_causal_prefix(pts, mid) == (indices, times)
            assert target(e, pre, times) == target(e, mid, times)
            preview = app.get(f"/api/preview_samples/{sid}?t_end={pre}").json()
            assert (preview["frame_indices"], preview["frame_timestamps"]) == (indices, times)
    assert exact == 64
    preview = app.get("/api/preview_samples/video_0099?t_end=120").json()
    assert preview["frame_indices"][-1] == 3598


def test_severe_occlusion_and_recovery():
    entry = dict(is_composite=True, t_frac_pre=9, t_frac_post=10, has_delamination=True,
                 delamination_start_sec=9, video_anomaly_spans=[[10, 12]], state_unjudgeable_spans=[[10, 12]])
    assert target(entry, 11, [8, 9, 10, 11])["head_state"] == "无法判断"
    assert target(entry, 11, [10, 11])["aux_mask"] == [1, 0, 0, 0]
    assert target(entry, 12, [9, 10, 11, 12])["head_state"] == "发生断裂"
    assert target(dict(entry, state_unjudgeable_spans=[]), 11, [10, 11])["head_state"] == "发生断裂"
    entry.update(source_state="未断裂", t_frac_pre=None, t_frac_post=None, necking_status="unjudgeable")
    assert target(entry, 11, [10, 10.1, 10.2, 11])["head_state"] == "无法判断"
    result = target(entry, 12, [10, 12])
    assert result["head_state"] == "未断裂" and result["head_mode"] == result["head_site"] == -100
    assert result["is_pre_fracture_warning"] is None


def test_budget_independent_replay_and_input_specific_anomaly(dev):
    app, _, entries = dev
    pts = app.get("/api/timestamps/video_0084").json()
    schedules = [list(replay_rows(entries["video_0084"], pts, .5, k)) for k in (0, 2, 4, 6, 8)]
    def common(rows):
        return [(r["source_id"], r["t_end"], r["reference"]) for r in rows]
    assert all(common(seq) == common(schedules[0]) for seq in schedules)
    assert all(r["frame_timestamps"][-1] <= r["t_end"] for seq in schedules for r in seq)
    assert [seq[14]["targets"]["head_aux"][0] for seq in schedules] == [1, 1, 1, 1, 0]


def test_replay_metrics_count_episodes_misses_and_latency(dev):
    from script.jev_cls.eval_metrics import replay_metrics

    app, _, entries = dev
    rows = []
    for sid in ("video_0046", "video_0065"):
        pts = app.get("/api/timestamps/" + sid).json()
        for row in replay_rows(entries[sid], pts, 0.5, 4):
            stage = "unfractured"
            if sid == "video_0046" and row["t_end"] in (0.6, 1.1, 5.6):
                stage = "fracture_event"
            rows.append(dict(row, fold=0, recent_k=4, prediction={"stage": stage}))
    frozen = [{k: v for k, v in row.items() if k != "prediction"} for row in rows]
    result = replay_metrics(reversed(rows), frozen)
    assert result["false_alarm_episodes"] == 1
    assert result["exact"]["eligible"] == 2 and result["exact"]["missed"] == 1
    assert result["exact"]["delays"] == pytest.approx([5.6 - 5.266667])
    for partial in (rows[1:], rows[:-2], rows[:1] + rows[2:],
                    [r for r in rows if r["source_id"] != "video_0046"]):
        with pytest.raises(ValueError, match="missing"):
            replay_metrics(partial, frozen)
    with pytest.raises(ValueError, match="modified"):
        replay_metrics([dict(rows[0], reference={})] + rows[1:], frozen)
    masked = [dict(r, reference=dict(r["reference"], warning=None)) for r in frozen[:2]]
    for stage, count in (("fracture_event", 1), ("pre_fracture_warning", 0)):
        result = replay_metrics([dict(r, prediction={"stage": stage}) for r in masked], masked)
        assert result["false_alarm_episodes"] == count and result["scored_pre_seconds"] == 1
        assert result["false_warning_episodes"] == result["scored_no_warning_seconds"] == 0


def test_manual_bounds_must_be_visible(dev):
    from script.streaming_data.review import check_review

    _, _, entries = dev
    for sid, boundary, t in (("video_0021", "fracture_range_lower_sec", 1.5),
                             ("video_0031", "fracture_range_upper_sec", 5.4)):
        spans = [[t - .1, t + .1]]
        entry = dict(entries[sid], qa_status="reviewed", necking_status="no_visible_necking",
                     anomaly_reviewed=True, boundary_reviewed=True, state_unjudgeable_spans=spans,
                     video_anomaly_spans=spans, **{boundary: t})
        with pytest.raises(ValueError, match="严重遮挡"):
            check_review(entry)
        spans[0][1] = t
        entry["fracture_window_unjudgeable"] = sid == "video_0031"
        check_review(entry)


def test_unclamped_explosive_review_and_anchors(dev):
    from script.streaming_data.anchors import reference_event
    from script.streaming_data.review import check_review

    app, _, entries = dev
    pts2 = app.get("/api/timestamps/video_0002").json()
    v2 = dict(entries["video_0002"], qa_status="reviewed", necking_status="no_visible_necking", anomaly_reviewed=True)
    # has_unclamped=True requires unclamped_start_sec under require_review=True.
    with pytest.raises(ValueError, match="未夹紧"):
        check_review(v2, pts=pts2, require_review=True)
    # Draft allows pending unclamped_start_sec.
    check_review(dict(v2, qa_status="pending"), pts=pts2, require_review=False)
    # Unfractured source cannot be explosive fracture.
    with pytest.raises(ValueError, match="爆炸性断裂"):
        check_review(dict(v2, unclamped_start_sec=pts2[120], has_explosive_fracture=True), pts=pts2, require_review=True)
    # Non-True has_unclamped rejects unclamped_start_sec.
    with pytest.raises(ValueError, match="未夹紧"):
        check_review(dict(v2, has_unclamped=False, unclamped_start_sec=pts2[120]), pts=pts2, require_review=False)
    # Invalid PTS or severe occlusion on unclamped_start_sec is rejected.
    with pytest.raises(ValueError, match="ROI 帧"):
        check_review(dict(v2, unclamped_start_sec=4.00001), pts=pts2, require_review=True)
    occ = [[pts2[110], pts2[130]]]
    with pytest.raises(ValueError, match="严重遮挡"):
        check_review(dict(v2, unclamped_start_sec=pts2[120], video_anomaly_spans=occ, state_unjudgeable_spans=occ),
                     pts=pts2, require_review=True)
    # Valid unclamped onset produces unclamped anchors and reference_event fields.
    valid_v2 = dict(v2, unclamped_start_sec=pts2[120])
    check_review(valid_v2, pts=pts2, require_review=True)
    plan, _ = event_anchors(valid_v2, pts2)
    stages = {p["stage"] for p in plan}
    assert {"unclamped", "unclamped_before", "unclamped_after"} <= stages
    ref_before = reference_event(valid_v2, pts2, 60)
    ref_after = reference_event(valid_v2, pts2, 120)
    assert ref_before["unclamped"] == 0 and ref_after["unclamped"] == 1
    assert ref_before["explosive_fracture"] == 0 and ref_after["explosive_fracture"] == 0

    # Explosive fracture on fractured source video_0040 flips from 0 pre-fracture to 1 post-fracture.
    pts40 = app.get("/api/timestamps/video_0040").json()
    v40 = entries["video_0040"]
    assert reference_event(v40, pts40, v40["fracture_frame_pre"])["explosive_fracture"] == 0
    assert reference_event(v40, pts40, v40["fracture_frame_post"])["explosive_fracture"] == 1


def test_stale_authoritative_mode_rejected_before_io(dev, tmp_path):
    from script.streaming_data import extract_prefix

    _, _, entries = dev
    entry = dict(entries["video_0046"], qa_status="reviewed", necking_status="no_visible_necking",
                 anomaly_reviewed=True, authoritative_mode="脆性断裂")
    path = tmp_path / "stale.json"
    path.write_text(json.dumps({"sources": [entry]}))
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="authoritative_mode"):
        main(["--timeline", str(path), "--source-id", "video_0046", "--fold", "0", "--output-dir", str(output)])
    with pytest.raises(ValueError, match="authoritative_mode"):
        extract_prefix.main(["--timeline-json", str(path), "--source-id", "video_0046",
                             "--fold", "0", "--split", "val", "--video", "unread.mp4",
                             "--frames-dir", str(output), "--t-end", "5.5", "--output-jsonl", str(output / "x")])
    assert not output.exists()


def test_legacy_v2_export_backfills_aux_and_preserves_explicit_null(dev, tmp_path):
    from script.streaming_data import extract_prefix
    from script.streaming_data.generate import _entries

    app, _, entries = dev
    # Simulate old 1c86f2f reviewed records missing the 3 newly added aux fields.
    legacy_v2 = dict(entries["video_0002"], qa_status="reviewed", necking_status="no_visible_necking",
                     anomaly_reviewed=True)
    legacy_v40 = dict(entries["video_0040"], qa_status="reviewed", necking_status="no_visible_necking",
                      anomaly_reviewed=True, delamination_reviewed=True, has_delamination=False)
    for rec in (legacy_v2, legacy_v40):
        for key in ("has_unclamped", "unclamped_start_sec", "has_explosive_fracture"):
            rec.pop(key, None)

    legacy_path = tmp_path / "legacy-v2.json"
    legacy_path.write_text(json.dumps({"version": 2, "sources": [legacy_v2, legacy_v40]}, ensure_ascii=False))

    # 1. video_0002 inherits has_unclamped=True with no onset -> blocked by both batch and single export.
    with pytest.raises(ValueError, match="未夹紧"):
        list(_entries(legacy_path, 0, ["video_0002"]))
    pts2 = app.get("/api/timestamps/video_0002").json()
    with pytest.raises(ValueError, match="未夹紧"):
        extract_prefix.build_training_row(
            legacy_v2, fold=0, split="train", t_end=pts2[193],
            frame_indices=[0, 193], frame_timestamps=[pts2[0], pts2[193]],
            frame_paths=[tmp_path / "a.png", tmp_path / "b.png"], output_jsonl=tmp_path / "out.jsonl",
        )
    with pytest.raises(ValueError, match="未夹紧"):
        extract_prefix.main([
            "--timeline-json", str(legacy_path), "--source-id", "video_0002",
            "--fold", "0", "--split", "train", "--video", "unread.mp4",
            "--frames-dir", str(tmp_path / "f2"), "--t-end", str(pts2[193]),
            "--output-jsonl", str(tmp_path / "v2.jsonl"),
        ])

    # 2. video_0040 inherits has_explosive_fracture=True -> post-fracture slot 3 is (1, 1), not (0, 1).
    migrated = list(_entries(legacy_path, 0, ["video_0040"]))
    assert len(migrated) == 1 and migrated[0][0]["has_explosive_fracture"] is True
    pts40 = app.get("/api/timestamps/video_0040").json()
    post_idx = entries["video_0040"]["fracture_frame_post"]
    row40 = extract_prefix.build_training_row(
        legacy_v40, fold=0, split="train", t_end=pts40[post_idx],
        frame_indices=[0, post_idx], frame_timestamps=[pts40[0], pts40[post_idx]],
        frame_paths=[tmp_path / "a.png", tmp_path / "b.png"], output_jsonl=tmp_path / "out.jsonl",
    )
    assert row40["targets"]["head_aux"][3] == 1 and row40["targets"]["aux_mask"][3] == 1

    # 3. Explicit null (human judged unknown) is preserved and NOT overwritten by CSV defaults.
    explicit_null_v2 = dict(legacy_v2, has_unclamped=None, unclamped_start_sec=None, has_explosive_fracture=False)
    row2_null = extract_prefix.build_training_row(
        explicit_null_v2, fold=0, split="train", t_end=pts2[193],
        frame_indices=[0, 193], frame_timestamps=[pts2[0], pts2[193]],
        frame_paths=[tmp_path / "a.png", tmp_path / "b.png"], output_jsonl=tmp_path / "out.jsonl",
    )
    assert row2_null["targets"]["head_aux"][2] == 0 and row2_null["targets"]["aux_mask"][2] == 0
    explicit_null_v40 = dict(legacy_v40, has_unclamped=False, unclamped_start_sec=None, has_explosive_fracture=None)
    row40_null = extract_prefix.build_training_row(
        explicit_null_v40, fold=0, split="train", t_end=pts40[post_idx],
        frame_indices=[0, post_idx], frame_timestamps=[pts40[0], pts40[post_idx]],
        frame_paths=[tmp_path / "a.png", tmp_path / "b.png"], output_jsonl=tmp_path / "out.jsonl",
    )
    assert row40_null["targets"]["head_aux"][3] == 0 and row40_null["targets"]["aux_mask"][3] == 0


def test_all_87_dev_sources_accept_default_web_post_and_reject_out_of_range_edits(tmp_path):
    import re
    from script.streaming_data.timeline_annotator import HTML_PATH

    app = TestClient(create_app(tmp_path / "fresh-v2.json"))
    entries = {s["source_id"]: s for s in app.get("/api/sources").json()["sources"]}
    match = re.search(r"const\s+WORKING_KEYS\s*=\s*\[(.*?)\];", HTML_PATH.read_text(encoding="utf-8"), re.S)
    assert match is not None
    working_keys = re.findall(r"['\"]([a-zA-Z0-9_]+)['\"]", match.group(1))
    assert len(entries) == 87

    for sid, entry in entries.items():
        payload = {k: entry.get(k) for k in working_keys}
        resp = app.post(f"/api/preview_samples/{sid}?t_end=1.0", json=payload)
        assert resp.status_code == 200, f"{sid} failed default POST preview: {resp.text}"

    # video_0056 and video_0064 must also accept draft PUT and still reject genuinely out-of-range user edits.
    for sid in ("video_0056", "video_0064"):
        entry = entries[sid]
        payload = {k: entry.get(k) for k in working_keys}
        assert all(b <= entry["duration_sec"] for _, b in entry["video_anomaly_spans"])
        assert app.put(f"/api/sources/{sid}", json=payload).status_code == 200
        refreshed = {s["source_id"]: s for s in app.get("/api/sources").json()["sources"]}[sid]
        bad = {**{k: refreshed.get(k) for k in working_keys}, "video_anomaly_spans": [[0.0, entry["duration_sec"] + 0.05]]}
        assert app.post(f"/api/preview_samples/{sid}?t_end=1.0", json=bad).status_code == 422
        assert app.put(f"/api/sources/{sid}", json=bad).status_code == 422


def test_extra_intact_anchors_stride_cap_and_train_only_generate(tmp_path):
    from pathlib import Path

    # 1. Parameter validation on event_anchors
    pts_long = [round(i * 0.1, 4) for i in range(1601)]  # 0..160s
    entry_long = dict(
        source_id="video_test_long", source_state="发生断裂", material_type="金属", is_composite=False,
        duration_sec=160.0, t_frac_pre=150.0, t_frac_post=150.1,
        t_necking_start=140.0, video_anomaly_spans=[[40.0, 60.0]], state_unjudgeable_spans=[],
    )
    for bad_kw in (
        dict(intact_stride_sec=8.0),
        dict(max_extra_intact=20),
        dict(intact_stride_sec=0.0, max_extra_intact=5),
        dict(intact_stride_sec=-1.0, max_extra_intact=5),
        dict(intact_stride_sec=float("nan"), max_extra_intact=5),
        dict(intact_stride_sec=8.0, max_extra_intact=True),
    ):
        with pytest.raises(ValueError):
            event_anchors(entry_long, pts_long, **bad_kw)

    # 2. Long video gets extra clean intact anchors, respects cap and avoids anomaly & necking windows
    base_plan, _ = event_anchors(entry_long, pts_long)
    ext_plan, _ = event_anchors(entry_long, pts_long, intact_stride_sec=8.0, max_extra_intact=20)
    extra = [p for p in ext_plan if p["stage"] == "intact_extra"]
    assert 0 < len(extra) <= 20
    assert all(0.6 <= p["t_end"] <= 139.5 for p in extra)
    assert all(not (40.0 <= p["t_end"] <= 60.0) for p in extra)
    assert {p["end_frame"] for p in base_plan} <= {p["end_frame"] for p in ext_plan}
    # Actual stride spacing: first extra point is at first + 8.0s = 8.6s
    assert extra[0]["t_end"] == pytest.approx(8.6)
    assert extra[1]["t_end"] == pytest.approx(16.6)

    # 2b. cap=1 and single-stride (8..16s) windows must NOT collide with midpoint and add 0
    cap1_plan, _ = event_anchors(entry_long, pts_long, intact_stride_sec=8.0, max_extra_intact=1)
    assert len([p for p in cap1_plan if p["stage"] == "intact_extra"]) == 1
    pts_mid = [round(i * 0.1, 4) for i in range(131)]  # 0..13s, intact limit=11.5s (window=10.9s, 1 stride)
    entry_mid = dict(entry_long, source_id="video_test_mid", duration_sec=13.0,
                     t_frac_pre=12.0, t_frac_post=12.1, t_necking_start=None, video_anomaly_spans=[])
    mid_plan, _ = event_anchors(entry_mid, pts_mid, intact_stride_sec=8.0, max_extra_intact=20)
    mid_extra = [p for p in mid_plan if p["stage"] == "intact_extra"]
    assert len(mid_extra) == 1 and mid_extra[0]["t_end"] == pytest.approx(8.6)

    # 3. Short video (< stride) gets 0 extra intact anchors
    pts_short = [round(i * 0.1, 4) for i in range(61)]  # 0..6s
    entry_short = dict(entry_long, source_id="video_test_short", duration_sec=6.0,
                       t_frac_pre=5.0, t_frac_post=5.1, t_necking_start=None, video_anomaly_spans=[])
    short_plan, _ = event_anchors(entry_short, pts_short, intact_stride_sec=8.0, max_extra_intact=20)
    assert [p for p in short_plan if p["stage"] == "intact_extra"] == []

    # 4. generate.main applies extra intact ONLY to train split, leaving val & replay.jsonl identical
    tl_path = Path(__file__).resolve().parents[3] / "data/streaming-timeline/dev-timeline-v2.json"
    out_base = tmp_path / "base"
    out_ext = tmp_path / "ext"
    # video_0003 is fold_0 train (long intact), video_0001 is fold_0 val (long intact)
    main(["--timeline", str(tl_path), "--fold", "0", "--source-id", "video_0003", "--source-id", "video_0001",
          "--output-dir", str(out_base)])
    main(["--timeline", str(tl_path), "--fold", "0", "--source-id", "video_0003", "--source-id", "video_0001",
          "--train-intact-stride", "8", "--train-intact-cap", "20", "--output-dir", str(out_ext)])
    assert (out_base / "replay.jsonl").read_bytes() == (out_ext / "replay.jsonl").read_bytes()
    s_base = {s["source_id"]: s for s in json.loads((out_base / "schedule.json").read_text())["sources"]}
    s_ext = json.loads((out_ext / "schedule.json").read_text())
    assert s_ext["train_intact_stride"] == 8.0 and s_ext["train_intact_cap"] == 20
    s_ext_map = {s["source_id"]: s for s in s_ext["sources"]}
    assert s_ext_map["video_0001"]["events"] == s_base["video_0001"]["events"]
    assert len(s_ext_map["video_0003"]["events"]) > len(s_base["video_0003"]["events"])

    # 5. CLI rejects mismatched stride/cap
    with pytest.raises(SystemExit) as exc:
        main(["--timeline", str(tl_path), "--fold", "0", "--source-id", "video_0003",
              "--train-intact-stride", "8", "--output-dir", str(tmp_path / "bad")])
    assert exc.value.code == 2
