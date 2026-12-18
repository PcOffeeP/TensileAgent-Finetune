"""End-to-end offline tests for script.streaming_data.extract_prefix."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from script.checks.output_guard import UnsafeOutputPathError
from script.jev_cls.serve_fastapi import create_app
from script.jev_cls.train import load_rows
from script.streaming_data.extract_prefix import (
    DATA_DIR,
    build_training_row,
    compute_roi_jitter_box,
    extract_frames_png,
    main,
    probe_frame_timestamps,
    sample_causal_prefix,
)


def _make_tiny_mp4(path: Path, *, width: int = 36, height: int = 48, fps: int = 10, duration: float = 2.0) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return path


def _timeline_entry(source_id: str, fold0_role: str, material: str = "金属") -> dict:
    return {
        "source_id": source_id,
        "fold_assignment": {"fold_0": fold0_role, "fold_1": "train", "fold_2": "train"},
        "material_type": material,
        "is_composite": material == "复材",
        "fps": 10.0,
        "total_frames": 20,
        "duration_sec": 2.0,
        "source_state": "发生断裂",
        "fracture_frame_pre": 14,
        "fracture_frame_post": 15,
        "t_frac_pre": 1.4,
        "t_frac_post": 1.5,
        "authoritative_mode": "韧性断裂",
        "authoritative_site": "标距内",
        "has_delamination": False,
        "t_necking_start": 1.0,
        "delamination_start_sec": None,
        "video_anomaly_spans": [],
        "video_anomaly_unknown_spans": [],
        "source_video_anomaly_unknown": False,
        "source_video_anomaly_unlocalized": False,
        "audit_flags": [],
    }


def test_probe_sample_extract_and_handoff_to_train_and_serve(tmp_path: Path) -> None:
    video = _make_tiny_mp4(tmp_path / "clip.mp4")
    timestamps = probe_frame_timestamps(video)
    assert len(timestamps) == 20
    assert timestamps[0] == pytest.approx(0.0)
    assert all(a < b for a, b in zip(timestamps, timestamps[1:]))

    # Causal cutoff strictly obeys ts <= t_end for both 12+4 and 16+0.
    idx_12_4, ts_12_4 = sample_causal_prefix(timestamps, 1.75, total_k=16, recent_k=4, recent_window_sec=0.5)
    assert len(idx_12_4) == 16 and ts_12_4[-1] <= 1.75
    idx_16_0, ts_16_0 = sample_causal_prefix(timestamps, 1.75, total_k=16, recent_k=0, recent_window_sec=0.5)
    assert len(idx_16_0) == 16 and ts_16_0[-1] <= 1.75

    # Short prefix (t_end = 0.45s -> 5 real frames) never pads or peeks ahead.
    idx_short, ts_short = sample_causal_prefix(timestamps, 0.45, total_k=16, recent_k=4)
    assert idx_short == [0, 1, 2, 3, 4] and ts_short[-1] <= 0.45

    timeline_path = tmp_path / "timeline.json"
    # video_0003 is a clean fold_0 train source.
    timeline_path.write_text(json.dumps({"sources": [_timeline_entry("video_0003", "train")]}), encoding="utf-8")

    frames_dir = tmp_path / "out/frames"
    out_jsonl = tmp_path / "out/train.jsonl"
    out_payload = tmp_path / "out/predict.json"
    rc = main([
        "--video", str(video),
        "--t-end", "1.75",
        "--frames-dir", str(frames_dir),
        "--prefix", "v3_t175",
        "--total-k", "16",
        "--recent-k", "4",
        "--timeline-json", str(timeline_path),
        "--source-id", "video_0003",
        "--fold", "0",
        "--split", "train",
        "--output-jsonl", str(out_jsonl),
        "--predict-payload-json", str(out_payload),
    ])
    assert rc == 0

    # Output JSONL loads cleanly through script.jev_cls.train.load_rows().
    loaded = load_rows(out_jsonl, fold=0, split="train")
    assert len(loaded) == 1
    assert loaded[0]["source_id"] == "video_0003"
    assert len(loaded[0]["frames"]) == 16
    assert all(p.is_file() for p in loaded[0]["frames"])
    assert loaded[0]["targets"]["state"] == 1  # 发生断裂 (t_end=1.75 >= t_frac_post=1.5)

    # Output predict payload passes POST /v1/jev/predict with stub mode enabled.
    payload = json.loads(out_payload.read_text(encoding="utf-8"))
    client = TestClient(create_app(stub_mode=True))
    resp = client.post("/v1/jev/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["stub_mode"] is True and body["model_identity"] == "stub-offline"


def test_roi_jitter_is_deterministic_3_to_4_and_shared_across_frames(tmp_path: Path) -> None:
    video = _make_tiny_mp4(tmp_path / "wide.mp4", width=64, height=48, fps=10, duration=0.5)
    box1 = compute_roi_jitter_box(64, 48, roi_jitter=0.15, seed=42)
    box2 = compute_roi_jitter_box(64, 48, roi_jitter=0.15, seed=42)
    assert box1 == box2 and box1 is not None
    x0, y0, x1, y1 = box1
    assert 0 <= x0 < x1 <= 64 and 0 <= y0 < y1 <= 48
    assert abs((x1 - x0) / (y1 - y0) - 0.75) < 0.06

    saved = extract_frames_png(video, [0, 2, 4], tmp_path / "jittered", roi_jitter=0.15, seed=42)
    sizes = set()
    for path in saved:
        with Image.open(path) as img:
            sizes.add(img.size)
    assert sizes == {(x1 - x0, y1 - y0)}


def test_guards_reject_data_dir_test_source_and_dec007_excluded(tmp_path: Path) -> None:
    video = _make_tiny_mp4(tmp_path / "g.mp4", duration=0.4)
    with pytest.raises(UnsafeOutputPathError):
        extract_frames_png(video, [0, 1], DATA_DIR / "should_not_write")

    fake_frame = tmp_path / "f0.png"
    Image.new("RGB", (4, 4)).save(fake_frame, "PNG")
    # video_0006 is excluded by DEC-007.
    with pytest.raises(ValueError, match="excluded"):
        build_training_row(
            _timeline_entry("video_0006", "train"),
            fold=0, split="train", t_end=0.3,
            frame_indices=[0, 1], frame_timestamps=[0.0, 0.1],
            frame_paths=[fake_frame, fake_frame], output_jsonl=tmp_path / "x.jsonl",
        )
    # test split must be rejected.
    with pytest.raises(ValueError, match="split"):
        build_training_row(
            _timeline_entry("video_0005", "test"),
            fold=0, split="test", t_end=0.3,
            frame_indices=[0, 1], frame_timestamps=[0.0, 0.1],
            frame_paths=[fake_frame, fake_frame], output_jsonl=tmp_path / "x.jsonl",
        )
    # Fold role mismatch must be rejected.
    with pytest.raises(ValueError, match="expected 'train'"):
        build_training_row(
            _timeline_entry("video_0001", "val"),
            fold=0, split="train", t_end=0.3,
            frame_indices=[0, 1], frame_timestamps=[0.0, 0.1],
            frame_paths=[fake_frame, fake_frame], output_jsonl=tmp_path / "x.jsonl",
        )
