"""Offline tests for the Phase 1 local source-video timeline annotator."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from script.checks.output_guard import UnsafeOutputPathError
from script.streaming_data.timeline_annotator import DATA_DIR, create_app


def _make_fake_media_root(tmp_path: Path, source_ids: list[str]) -> Path:
    root = tmp_path / "media_root"
    for sub in ("data/roi/videos", "data/videos"):
        (root / sub).mkdir(parents=True, exist_ok=True)
        for sid in source_ids:
            (root / sub / f"{sid}.mp4").write_bytes(b"ftypmp42-fake-media-" + sid.encode())
    return root


def test_lists_only_87_clean_dev_sources_and_blocks_test_and_excluded(tmp_path: Path) -> None:
    timeline_path = tmp_path / "dev-timeline-87.json"
    media_root = _make_fake_media_root(tmp_path, ["video_0001", "video_0005", "video_0006", "video_0079"])
    client = TestClient(create_app(timeline_path, media_root=media_root))

    # Home HTML renders cleanly.
    home = client.get("/")
    assert home.status_code == 200 and "原视频事件时间轴标注工具" in home.text

    res = client.get("/api/sources")
    assert res.status_code == 200
    body = res.json()
    assert body["effective_total_real_videos"] == 108
    assert body["clean_dev_count"] == 87
    ids = {s["source_id"] for s in body["sources"]}
    assert len(ids) == 87
    # Frozen test sources and DEC-007 excluded sources must never appear.
    assert "video_0005" not in ids
    assert "video_0006" not in ids
    assert "video_0079" not in ids
    # Priority ordering places the 3 unlocalized anomaly sources first, followed by unclamped_pending (video_0002).
    top3 = {s["source_id"] for s in body["sources"][:3]}
    assert top3 == {"video_0034", "video_0036", "video_0054"}
    assert body["sources"][3]["source_id"] == "video_0002"
    assert body["sources"][3]["priority_group"] == "unclamped_pending"
    by_id = {s["source_id"]: s for s in body["sources"]}
    assert by_id["video_0002"]["historical_unclamped"] == "是"
    assert by_id["video_0002"]["historical_explosive"] == "否"
    assert by_id["video_0040"]["historical_unclamped"] == "否"
    assert by_id["video_0040"]["historical_explosive"] == "是"

    # Even for a dev ID, a stale video with the right filename is rejected.
    assert client.get("/api/video/video_0001?variant=roi").status_code == 409
    assert client.get("/api/video/video_0001?variant=source").status_code == 409
    assert client.get("/api/video/video_0001?variant=invalid").status_code == 400
    for forbidden in ("video_0005", "video_0006", "video_0079", "veval_0001"):
        assert client.get(f"/api/video/{forbidden}").status_code == 403
        assert client.put(f"/api/sources/{forbidden}", json={"qa_status": "reviewed"}).status_code == 403


def test_update_validation_persistence_and_streaming_preview(tmp_path: Path) -> None:
    timeline_path = tmp_path / "dev-timeline-87.json"
    client = TestClient(create_app(timeline_path, media_root=tmp_path))

    # 1. Valid update on composite source video_0004 (fold_0 val) and unlocalized source video_0034.
    r4 = client.put(
        "/api/sources/video_0004",
        json={
            "t_necking_start": 170.5,
            "delamination_start_sec": 175.2,
            "has_delamination": True,
            "video_anomaly_spans": [[10.0, 12.0], [11.5, 14.0]],
            "necking_status": "has_necking", "necking_site": "标距内",
            "delamination_reviewed": True, "anomaly_reviewed": True,
            "qa_status": "reviewed",
            "qa_note": "先轻度颈缩再分层",
        },
    )
    assert r4.status_code == 200
    updated4 = r4.json()
    assert updated4["t_necking_start"] == 170.5
    assert updated4["delamination_start_sec"] == 175.2
    assert updated4["video_anomaly_spans"] == [[10.0, 14.0]]  # overlapping spans merged
    assert updated4["qa_status"] == "reviewed"

    r34 = client.put(
        "/api/sources/video_0034",
        json={
            "video_anomaly_spans": [[0.0, 20.0]],
            "state_unjudgeable_spans": [[0.0, 20.0]],
            "boundary_reviewed": True, "anomaly_reviewed": True,
            "fracture_range_lower_sec": None, "has_delamination": False,
            "necking_status": "unjudgeable", "delamination_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert r34.status_code == 200
    assert r34.json()["source_video_anomaly_unlocalized"] is False

    # 2. Reloading a fresh app from the same file preserves saved progress (resume support).
    reloaded = TestClient(create_app(timeline_path, media_root=tmp_path))
    listing = reloaded.get("/api/sources").json()
    assert listing["reviewed_count"] == 2
    by_id = {s["source_id"]: s for s in listing["sources"]}
    assert by_id["video_0004"]["delamination_start_sec"] == 175.2
    assert by_id["video_0034"]["source_video_anomaly_unlocalized"] is False

    # 3. Live 12+4 streaming preview reflects the saved timeline anchors.
    prev_warn = reloaded.get("/api/preview_samples/video_0004?t_end=176.0").json()
    assert len(prev_warn["frame_indices"]) == 16
    assert prev_warn["frame_timestamps"][-1] <= 176.0
    assert prev_warn["derived_target"]["head_state"] == "未断裂"
    assert prev_warn["derived_target"]["is_pre_fracture_warning"] is True
    assert prev_warn["derived_target"]["head_aux"][1] == 1  # delamination active at 176.0 >= 175.2

    # 4. Invalid updates return 422 without corrupting saved JSON.
    # Necking after fracture on video_0001 (metal, frac ~38.83s).
    assert reloaded.put("/api/sources/video_0001", json={"t_necking_start": 40.0}).status_code == 422
    # Delamination on non-composite metal source video_0001.
    assert reloaded.put("/api/sources/video_0001", json={"delamination_start_sec": 10.0}).status_code == 422
    # Invalid reversed anomaly span.
    assert reloaded.put("/api/sources/video_0001", json={"video_anomaly_spans": [[10.0, 5.0]]}).status_code == 422
    # Contradictory has_delamination=False with delamination_start_sec on composite source.
    assert reloaded.put(
        "/api/sources/video_0004",
        json={"delamination_start_sec": 10.0, "has_delamination": False, "qa_updated_at": updated4["qa_updated_at"]},
    ).status_code == 422

    # Ensure persisted file stays valid JSON and contains only allowed development records.
    saved_doc = json.loads(timeline_path.read_text(encoding="utf-8"))
    assert len(saved_doc["sources"]) == 87


def test_lossless_migration_preserves_reviewed_v2_entries_and_backfills_aux_defaults(tmp_path: Path) -> None:
    timeline_path = tmp_path / "dev-timeline-v2.json"
    client = TestClient(create_app(timeline_path, media_root=tmp_path))
    pts34 = client.get("/api/timestamps/video_0034").json()
    r34 = client.put(
        "/api/sources/video_0034",
        json={
            "fracture_range_lower_sec": pts34[1424],
            "boundary_reviewed": True,
            "necking_status": "no_visible_necking",
            "has_delamination": False,
            "delamination_reviewed": True,
            "video_anomaly_spans": [[47.6, 48.4]],
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert r34.status_code == 200

    # Simulate an existing dev-timeline-v2.json written before the 3 new aux fields existed.
    raw = json.loads(timeline_path.read_text(encoding="utf-8"))
    for src in raw["sources"]:
        for key in ("has_unclamped", "unclamped_start_sec", "has_explosive_fracture",
                    "historical_unclamped", "historical_explosive"):
            src.pop(key, None)
    timeline_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    # Reloading must preserve video_0034 qa_status="reviewed" and backfill CSV defaults cleanly.
    reloaded = TestClient(create_app(timeline_path, media_root=tmp_path))
    listing = reloaded.get("/api/sources").json()
    assert listing["reviewed_count"] == 1
    by_id = {s["source_id"]: s for s in listing["sources"]}
    assert by_id["video_0034"]["qa_status"] == "reviewed"
    assert by_id["video_0034"]["has_unclamped"] is False
    assert by_id["video_0034"]["unclamped_start_sec"] is None
    assert by_id["video_0034"]["has_explosive_fracture"] is False
    assert by_id["video_0002"]["has_unclamped"] is True
    assert by_id["video_0002"]["priority_group"] == "unclamped_pending"
    assert by_id["video_0040"]["has_explosive_fracture"] is True

    # Editing video_0002 unclamped onset succeeds; explosive=True on unfractured video_0002 returns 422.
    pts2 = reloaded.get("/api/timestamps/video_0002").json()
    assert reloaded.put(
        "/api/sources/video_0002",
        json={"has_unclamped": True, "unclamped_start_sec": pts2[174], "has_explosive_fracture": True},
    ).status_code == 422
    ok = reloaded.put(
        "/api/sources/video_0002",
        json={
            "has_unclamped": True,
            "unclamped_start_sec": pts2[174],
            "has_explosive_fracture": False,
            "necking_status": "no_visible_necking",
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["unclamped_start_sec"] == pts2[174]
    assert ok.json()["priority_group"] != "unclamped_pending"


def test_legacy_v2_reviewed_video_0002_demotes_to_pending_and_remaps_legacy_spans(tmp_path: Path) -> None:
    timeline_path = tmp_path / "dev-timeline-v2.json"
    client = TestClient(create_app(timeline_path, media_root=tmp_path))
    pts34 = client.get("/api/timestamps/video_0034").json()
    assert client.put(
        "/api/sources/video_0034",
        json={
            "fracture_range_lower_sec": pts34[1424],
            "boundary_reviewed": True,
            "necking_status": "no_visible_necking",
            "has_delamination": False,
            "delamination_reviewed": True,
            "video_anomaly_spans": [[47.6, 48.4]],
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    ).status_code == 200

    # Simulate an old 1c86f2f file where video_0002 was already reviewed without the 3 new aux fields,
    # and video_0056 / video_0064 carry pre-fix source-PTS anomaly spans slightly exceeding ROI duration.
    raw = json.loads(timeline_path.read_text(encoding="utf-8"))
    for src in raw["sources"]:
        for key in ("has_unclamped", "unclamped_start_sec", "has_explosive_fracture"):
            src.pop(key, None)
        if src["source_id"] == "video_0002":
            src.update(
                qa_status="reviewed",
                necking_status="no_visible_necking",
                anomaly_reviewed=True,
                qa_note="保留历史核对备注",
            )
        elif src["source_id"] == "video_0056":
            src["video_anomaly_spans"] = [[53.600367, 73.6017]]
        elif src["source_id"] == "video_0064":
            src["video_anomaly_spans"] = [[54.944033, 74.945266]]
    timeline_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    # App startup must succeed instead of crashing in check_review; video_0002 becomes pending while preserving notes.
    reloaded = TestClient(create_app(timeline_path, media_root=tmp_path))
    res = reloaded.get("/api/sources")
    assert res.status_code == 200
    body = res.json()
    assert body["clean_dev_count"] == 87
    by_id = {s["source_id"]: s for s in body["sources"]}
    assert by_id["video_0034"]["qa_status"] == "reviewed"
    assert by_id["video_0002"]["qa_status"] == "pending"
    assert by_id["video_0002"]["has_unclamped"] is True
    assert by_id["video_0002"]["unclamped_start_sec"] is None
    assert by_id["video_0002"]["necking_status"] == "no_visible_necking"
    assert by_id["video_0002"]["anomaly_reviewed"] is True
    assert by_id["video_0002"]["qa_note"] == "保留历史核对备注"

    # Legacy out-of-range prefilled spans on video_0056 & video_0064 are remapped onto ROI clock and pass preview/PUT.
    for sid in ("video_0056", "video_0064"):
        src = by_id[sid]
        assert all(b <= src["duration_sec"] for _, b in src["video_anomaly_spans"])
        assert reloaded.post(
            f"/api/preview_samples/{sid}?t_end=1.0",
            json={"video_anomaly_spans": src["video_anomaly_spans"]},
        ).status_code == 200
        review_payload = {
            "video_anomaly_spans": src["video_anomaly_spans"],
            "necking_status": "no_visible_necking",
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        }
        if src["is_composite"]:
            review_payload.update(delamination_reviewed=True, has_delamination=False)
        if src["t_frac_pre"] is None:
            review_payload["boundary_reviewed"] = True
        if src["source_state"] == "无法判断":
            review_payload["fracture_range_lower_sec"] = None
        put_res = reloaded.put(f"/api/sources/{sid}", json=review_payload)
        assert put_res.status_code == 200, f"{sid}: {put_res.text}"


def test_refuses_writing_timeline_inside_controlled_data_dir(tmp_path: Path) -> None:
    with pytest.raises(UnsafeOutputPathError):
        create_app(DATA_DIR / "forbidden-timeline.json", media_root=tmp_path)


def test_rejects_non_v2_timeline_file(tmp_path: Path) -> None:
    timeline_path = tmp_path / "dev-timeline-v2.json"
    create_app(timeline_path, media_root=tmp_path)
    raw = json.loads(timeline_path.read_text(encoding="utf-8"))
    raw["sources"][0]["review_version"] = 1
    timeline_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="仅支持 v2 时间轴格式"):
        create_app(timeline_path, media_root=tmp_path)


def test_html_working_keys_match_backend_update_payload() -> None:
    import re
    from script.streaming_data.timeline_annotator import HTML_PATH, TimelineUpdatePayload

    html = HTML_PATH.read_text(encoding="utf-8")
    match = re.search(r"const\s+WORKING_KEYS\s*=\s*\[(.*?)\];", html, re.S)
    assert match is not None, "WORKING_KEYS declaration not found in timeline_annotator.html"
    keys = set(re.findall(r"['\"]([a-zA-Z0-9_]+)['\"]", match.group(1)))
    assert keys, "WORKING_KEYS must not be empty"
    allowed = set(TimelineUpdatePayload.model_fields.keys())
    assert keys <= allowed, f"HTML WORKING_KEYS has fields rejected by extra='forbid': {sorted(keys - allowed)}"
    assert {"has_unclamped", "unclamped_start_sec", "has_explosive_fracture", "anomaly_records"} <= keys


def test_typed_anomaly_records_and_unlocalized_no_anomaly_override(tmp_path: Path) -> None:
    timeline_path = tmp_path / "dev-timeline-v2.json"
    client = TestClient(create_app(timeline_path, media_root=tmp_path))
    listing = client.get("/api/sources").json()
    by_id = {s["source_id"]: s for s in listing["sources"]}

    # Source note from authoritative CSV is exposed for review context.
    assert by_id["video_0036"]["source_note"] == "视频中无可见断裂"
    assert by_id["video_0054"]["source_note"] == "视频清晰度过低，导致断裂情况不清晰。"

    # Reviewer can explicitly mark video_0036 as having no visual anomaly despite legacy CSV flag.
    r36 = client.put(
        "/api/sources/video_0036",
        json={
            "fracture_range_lower_sec": None,
            "boundary_reviewed": True,
            "necking_status": "no_visible_necking",
            "has_delamination": False,
            "delamination_reviewed": True,
            "anomaly_records": [],
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert r36.status_code == 200, r36.text
    assert r36.json()["video_anomaly_spans"] == []
    assert r36.json()["state_unjudgeable_spans"] == []
    assert r36.json()["source_video_anomaly_unlocalized"] is False

    # Typed anomaly records derive ordinary and severe spans accurately and persist across reload.
    r4 = client.put(
        "/api/sources/video_0004",
        json={
            "necking_status": "no_visible_necking",
            "has_delamination": False,
            "delamination_reviewed": True,
            "anomaly_records": [
                {"start": 1.0, "end": 5.0, "type": "upper_grip_hidden", "severe": False},
                {"start": 10.0, "end": 14.0, "type": "severe_occlusion", "severe": False},
                {"start": 20.0, "end": 22.0, "type": "blur_low_res", "severe": True},
            ],
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert r4.status_code == 200, r4.text
    body4 = r4.json()
    assert body4["video_anomaly_spans"] == [[1.0, 5.0], [10.0, 14.0], [20.0, 22.0]]
    assert body4["state_unjudgeable_spans"] == [[10.0, 14.0], [20.0, 22.0]]
    assert [r["type"] for r in body4["anomaly_records"]] == [
        "upper_grip_hidden",
        "severe_occlusion",
        "blur_low_res",
    ]
    assert body4["anomaly_records"][1]["severe"] is True

    reloaded = TestClient(create_app(timeline_path, media_root=tmp_path))
    reloaded_by_id = {s["source_id"]: s for s in reloaded.get("/api/sources").json()["sources"]}
    assert reloaded_by_id["video_0036"]["qa_status"] == "reviewed"
    assert reloaded_by_id["video_0004"]["anomaly_records"] == body4["anomaly_records"]


def test_source_label_override_persists_and_passes_authority_check(tmp_path: Path) -> None:
    from script.streaming_data.init_timeline import build_timeline
    from script.streaming_data.review import check_authority

    timeline_path = tmp_path / "dev-timeline-v2.json"
    client = TestClient(create_app(timeline_path, media_root=tmp_path))
    pts56 = client.get("/api/timestamps/video_0056").json()

    # Override video_0056 from 无法判断 -> 发生断裂 with explicit exact fracture frames and mode/site.
    r56 = client.put(
        "/api/sources/video_0056",
        json={
            "source_state": "发生断裂",
            "authoritative_mode": "脆性断裂",
            "authoritative_site": "夹持根部",
            "t_frac_pre": pts56[100],
            "t_frac_post": pts56[101],
            "fracture_range_lower_sec": None,
            "fracture_range_upper_sec": None,
            "necking_status": "no_visible_necking",
            "has_delamination": False,
            "delamination_reviewed": True,
            "anomaly_records": [],
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert r56.status_code == 200, r56.text
    body56 = r56.json()
    assert body56["source_state"] == "发生断裂"
    assert body56["authoritative_mode"] == "脆性断裂"
    assert body56["authoritative_site"] == "夹持根部"
    assert body56["fracture_frame_pre"] == 100
    assert body56["fracture_frame_post"] == 101
    assert body56["source_label_override"]["original"]["source_state"] == "无法判断"

    # Reloading and downstream check_authority both accept explicit override with matching original snapshot.
    reloaded = TestClient(create_app(timeline_path, media_root=tmp_path))
    by_id = {s["source_id"]: s for s in reloaded.get("/api/sources").json()["sources"]}
    assert by_id["video_0056"]["source_state"] == "发生断裂"
    assert by_id["video_0056"]["original_source_meta"]["source_state"] == "无法判断"
    base_by_id = {s["source_id"]: s for s in build_timeline()["sources"]}
    check_authority(by_id["video_0056"], base_by_id["video_0056"])

    # Range-fracture source video_0024 exposes original range bounds so resetting a trial exact-frame edit restores them.
    v24 = by_id["video_0024"]
    orig24 = v24["original_source_meta"]
    assert orig24["fracture_range_lower_sec"] == v24["fracture_range_lower_sec"]
    assert orig24["fracture_range_upper_sec"] == v24["fracture_range_upper_sec"]
    assert orig24["fracture_range_lower_sec"] is not None and orig24["fracture_range_upper_sec"] is not None
    # Simulate restoring original range bounds after trying an exact-frame edit -> both pending and reviewed saves pass.
    r24_draft = reloaded.put(
        "/api/sources/video_0024",
        json={
            "source_state": orig24["source_state"],
            "authoritative_mode": orig24["authoritative_mode"],
            "authoritative_site": orig24["authoritative_site"],
            "t_frac_pre": None,
            "t_frac_post": None,
            "fracture_frame_pre": None,
            "fracture_frame_post": None,
            "fracture_range_lower_sec": orig24["fracture_range_lower_sec"],
            "fracture_range_upper_sec": orig24["fracture_range_upper_sec"],
            "boundary_reviewed": False,
            "qa_status": "pending",
        },
    )
    assert r24_draft.status_code == 200, r24_draft.text
    r24_rev = reloaded.put(
        "/api/sources/video_0024",
        json={
            "qa_updated_at": r24_draft.json()["qa_updated_at"],
            "source_state": orig24["source_state"],
            "authoritative_mode": orig24["authoritative_mode"],
            "authoritative_site": orig24["authoritative_site"],
            "t_frac_pre": None,
            "t_frac_post": None,
            "fracture_frame_pre": None,
            "fracture_frame_post": None,
            "fracture_range_lower_sec": orig24["fracture_range_lower_sec"],
            "fracture_range_upper_sec": orig24["fracture_range_upper_sec"],
            "boundary_reviewed": True,
            "necking_status": "no_visible_necking",
            "anomaly_records": [],
            "anomaly_reviewed": True,
            "qa_status": "reviewed",
        },
    )
    assert r24_rev.status_code == 200, r24_rev.text
    reloaded2 = TestClient(create_app(timeline_path, media_root=tmp_path))
    v24_after = {s["source_id"]: s for s in reloaded2.get("/api/sources").json()["sources"]}["video_0024"]
    assert v24_after["qa_status"] == "reviewed"
    assert v24_after["fracture_range_lower_sec"] == orig24["fracture_range_lower_sec"]
    assert v24_after["fracture_range_upper_sec"] == orig24["fracture_range_upper_sec"]


def test_html_reset_source_override_boundary_cases() -> None:
    import re
    import shutil
    import subprocess
    from script.streaming_data.timeline_annotator import HTML_PATH

    if shutil.which("node") is None:
        pytest.skip("node not available")
    html = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*)</script>", html, re.S)
    assert m is not None
    fn_m = re.search(r"(const OVERRIDABLE_KEYS = \[.*?\];).*?(function resetSourceOverride\(\) \{.*?\n\})", m.group(1), re.S)
    assert fn_m is not None
    harness = fn_m.group(1) + "\n" + fn_m.group(2) + r"""
let entry, workingState;
const currentEntry = () => entry;
const changed = () => {};

// 1. Explicit full-clip unjudgeable on 无法判断 -> try mode override -> reset preserves full-clip unjudgeable.
entry = {
  fracture_range_lower_sec: 3.333333, fracture_range_upper_sec: null, boundary_reviewed: true,
  original_source_meta: { source_state: '无法判断', authoritative_mode: null, authoritative_site: null, t_frac_pre: null, t_frac_post: null, fracture_frame_pre: null, fracture_frame_post: null, fracture_range_lower_sec: null, fracture_range_upper_sec: null }
};
workingState = { source_state: '无法判断', authoritative_mode: '脆性断裂', authoritative_site: null, t_frac_pre: null, t_frac_post: null, fracture_frame_pre: null, fracture_frame_post: null, fracture_range_lower_sec: null, fracture_range_upper_sec: null, boundary_reviewed: true };
resetSourceOverride();
if (workingState.fracture_range_lower_sec !== null || workingState.boundary_reviewed !== true) {
  throw new Error('Case 1 failed: ' + JSON.stringify(workingState));
}

// 2. Unreviewed 无法判断 -> switch to 发生断裂, mark upper only (sets boundary_reviewed=true) -> reset must NOT auto-confirm full-clip unjudgeable.
entry = {
  fracture_range_lower_sec: null, fracture_range_upper_sec: null, boundary_reviewed: false,
  original_source_meta: { source_state: '无法判断', authoritative_mode: null, authoritative_site: null, t_frac_pre: null, t_frac_post: null, fracture_frame_pre: null, fracture_frame_post: null, fracture_range_lower_sec: null, fracture_range_upper_sec: null }
};
workingState = { source_state: '发生断裂', authoritative_mode: null, authoritative_site: null, t_frac_pre: null, t_frac_post: null, fracture_frame_pre: null, fracture_frame_post: null, fracture_range_lower_sec: null, fracture_range_upper_sec: 5.0, boundary_reviewed: true };
resetSourceOverride();
if (workingState.fracture_range_lower_sec !== null || workingState.fracture_range_upper_sec !== null || workingState.boundary_reviewed !== false) {
  throw new Error('Case 2 failed: ' + JSON.stringify(workingState));
}

// 3. Range-fracture source -> try 无法判断 (single-sided lower) -> reset restores full original pair.
entry = {
  fracture_range_lower_sec: 31.3, fracture_range_upper_sec: null, boundary_reviewed: false,
  original_source_meta: { source_state: '发生断裂', authoritative_mode: '韧性断裂', authoritative_site: '标距内', t_frac_pre: null, t_frac_post: null, fracture_frame_pre: null, fracture_frame_post: null, fracture_range_lower_sec: 31.3, fracture_range_upper_sec: 31.733333 }
};
workingState = { source_state: '无法判断', authoritative_mode: '韧性断裂', authoritative_site: '标距内', t_frac_pre: null, t_frac_post: null, fracture_frame_pre: null, fracture_frame_post: null, fracture_range_lower_sec: 31.3, fracture_range_upper_sec: null, boundary_reviewed: false };
resetSourceOverride();
if (workingState.fracture_range_lower_sec !== 31.3 || workingState.fracture_range_upper_sec !== 31.733333 || workingState.boundary_reviewed !== false) {
  throw new Error('Case 3 failed: ' + JSON.stringify(workingState));
}
"""
    subprocess.run(["node", "-e", harness], check=True)
