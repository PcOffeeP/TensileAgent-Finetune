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
    # Priority ordering places the 3 unlocalized anomaly sources first.
    top3 = {s["source_id"] for s in body["sources"][:3]}
    assert top3 == {"video_0034", "video_0036", "video_0054"}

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


def test_refuses_writing_timeline_inside_controlled_data_dir(tmp_path: Path) -> None:
    with pytest.raises(UnsafeOutputPathError):
        create_app(DATA_DIR / "forbidden-timeline.json", media_root=tmp_path)
