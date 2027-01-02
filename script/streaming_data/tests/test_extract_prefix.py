"""End-to-end offline tests for script.streaming_data.extract_prefix."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from script.checks.output_guard import UnsafeOutputPathError
from script.jev_cls.serve_fastapi import create_app
from script.jev_cls.train import load_rows
import script.streaming_data.extract_prefix as ep
from script.streaming_data.extract_prefix import (
    DATA_DIR,
    build_training_row,
    compute_roi_jitter_box,
    extract_frames_png,
    main,
    probe_frame_timestamps,
    sample_causal_prefix,
)


def _make_tiny_mp4(
    path: Path,
    *,
    width: int = 36,
    height: int = 48,
    fps: int = 10,
    duration: float = 2.0,
    src: str = "testsrc2",
) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"{src}=size={width}x{height}:rate={fps}:duration={duration}",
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(
    path: Path,
    entries: dict[str, tuple[Path, Path]],
    candidates: list[tuple[str, str, Path]] = (),
) -> Path:
    sources = []
    for sid, (src_video, roi_video) in entries.items():
        sources.append(
            {
                "video_id": sid,
                "source_path": str(src_video),
                "source_sha256": _sha256(src_video),
                "roi_path": str(roi_video),
                "roi_sha256": _sha256(roi_video),
                "roi_media": {"timestamps": [i / 10 for i in range(20)]},
            }
        )
    cand_rows = [
        {"candidate_id": cid, "source_video_id": sid, "output": {"sha256": _sha256(clip)}}
        for cid, sid, clip in candidates
    ]
    path.write_text(json.dumps({"sources": sources, "candidates": cand_rows}), encoding="utf-8")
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
        "has_unclamped": False,
        "unclamped_start_sec": None,
        "has_explosive_fracture": False,
        "t_necking_start": 1.0,
        "review_version": 2, "qa_status": "reviewed", "anomaly_reviewed": True,
        "necking_status": "has_necking", "necking_site": "标距内",
        "delamination_start_sec": None,
        "video_anomaly_spans": [],
        "video_anomaly_unknown_spans": [],
        "source_video_anomaly_unknown": False,
        "source_video_anomaly_unlocalized": False,
        "audit_flags": [],
    }


@pytest.fixture(autouse=True)
def synthetic_authority(monkeypatch):
    # Synthetic 10 fps videos have their own source metadata. Real split checks still run.
    monkeypatch.setattr(ep, "_source_record", lambda sid: _timeline_entry(sid, "train"))


def test_probe_sample_extract_and_handoff_to_train_and_serve(tmp_path: Path) -> None:
    src_v3 = _make_tiny_mp4(tmp_path / "src_v3.mp4", src="testsrc2")
    roi_v3 = _make_tiny_mp4(tmp_path / "roi_v3.mp4", src="smptebars")
    manifest_path = _write_manifest(tmp_path / "manifest.json", {"video_0003": (src_v3, roi_v3)})

    timestamps = probe_frame_timestamps(roi_v3)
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
    timeline_path.write_text(json.dumps({"sources": [_timeline_entry("video_0003", "train")]}), encoding="utf-8")

    frames_dir = tmp_path / "out/frames"
    out_jsonl = tmp_path / "out/train.jsonl"
    out_payload = tmp_path / "out/predict.json"
    rc = main([
        "--video", str(roi_v3),
        "--manifest-json", str(manifest_path),
        "--t-end", "1.75",
        "--frames-dir", str(frames_dir),
        "--prefix", "v3_roi_t175",
        "--total-k", "16",
        "--recent-k", "4", "--label-window-sec", "2",
        "--timeline-json", str(timeline_path),
        "--source-id", "video_0003",
        "--fold", "0",
        "--split", "train",
        "--output-jsonl", str(out_jsonl),
        "--predict-payload-json", str(out_payload), "--no-material-prior",
    ])
    assert rc == 0
    assert json.loads(out_jsonl.read_text())["label_window_sec"] == 2.0

    # Formal rows require the annotated ROI clock and at least two observed frames.
    for video, cutoff, reason in [(src_v3, "1.75", "ROI"), (roi_v3, "0.05", "2–16")]:
        with pytest.raises(ValueError, match=reason):
            main(["--video", str(video), "--manifest-json", str(manifest_path),
                  "--t-end", cutoff, "--frames-dir", str(frames_dir),
                  "--timeline-json", str(timeline_path), "--source-id", "video_0003",
                  "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl), "--append"])
    loaded = load_rows(out_jsonl, fold=0, split="train")
    assert len(loaded) == 1
    assert len(loaded[0]["frames"]) == 16 and loaded[0]["targets"]["state"] == 1
    assert loaded[0]["targets"]["aux"] == [0, 0, 0, 0]
    assert loaded[0]["targets"]["aux_mask"] == [1, 1, 1, 1]
    assert loaded[0]["material_type"] == "金属"
    assert loaded[0]["t_observed"] == 1.7

    # Standalone Mode B without --source-id succeeds for a clean manifest ROI video.
    standalone_payload = tmp_path / "out/standalone_predict.json"
    assert main([
        "--video", str(roi_v3),
        "--manifest-json", str(manifest_path),
        "--t-end", "1.75",
        "--frames-dir", str(frames_dir),
        "--prefix", "v3_standalone",
        "--predict-payload-json", str(standalone_payload),
    ]) == 0
    assert standalone_payload.is_file()

    # Output predict payload passes POST /v1/jev/predict with stub mode enabled.
    payload = json.loads(out_payload.read_text(encoding="utf-8"))
    assert "material_type" not in payload
    client = TestClient(create_app(stub_mode=True))
    resp = client.post("/v1/jev/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["stub_mode"] is True and body["model_identity"] == "stub-offline"


def test_append_refuses_frame_overwrite_and_preserves_prior_rows(tmp_path: Path) -> None:
    v2 = _make_tiny_mp4(tmp_path / "v2.mp4", src="testsrc2")
    v3 = _make_tiny_mp4(tmp_path / "v3.mp4", src="smptebars")
    manifest_path = _write_manifest(tmp_path / "manifest.json", {"video_0002": (v2, v2), "video_0003": (v3, v3)})
    timeline_path = tmp_path / "timeline.json"
    timeline_path.write_text(
        json.dumps({"sources": [_timeline_entry("video_0002", "train"), _timeline_entry("video_0003", "train")]}),
        encoding="utf-8",
    )
    frames_dir = tmp_path / "frames"
    out_jsonl = tmp_path / "train.jsonl"

    assert main([
        "--video", str(v2), "--manifest-json", str(manifest_path),
        "--t-end", "1.75", "--frames-dir", str(frames_dir),
        "--timeline-json", str(timeline_path), "--source-id", "video_0002",
        "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl),
        "--roi-jitter", "0.2", "--seed", "1",
    ]) == 0
    first_rows = load_rows(out_jsonl, fold=0, split="train")
    first_hashes = [_sha256(p) for p in first_rows[0]["frames"]]

    # Reusing default prefix for a different source with --append must fail closed without altering v2 frames.
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main([
            "--video", str(v3), "--manifest-json", str(manifest_path),
            "--t-end", "1.75", "--frames-dir", str(frames_dir),
            "--timeline-json", str(timeline_path), "--source-id", "video_0003",
            "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl), "--append",
        ])
    # Same source with different jitter seed and colliding prefix must also fail closed.
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main([
            "--video", str(v2), "--manifest-json", str(manifest_path),
            "--t-end", "1.75", "--frames-dir", str(frames_dir),
            "--timeline-json", str(timeline_path), "--source-id", "video_0002",
            "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl), "--append",
            "--roi-jitter", "0.2", "--seed", "2",
        ])
    assert [_sha256(p) for p in first_rows[0]["frames"]] == first_hashes
    assert len(load_rows(out_jsonl, fold=0, split="train")) == 1

    # Unique prefix succeeds and leaves first row's frames byte-identical.
    assert main([
        "--video", str(v3), "--manifest-json", str(manifest_path),
        "--t-end", "1.75", "--frames-dir", str(frames_dir), "--prefix", "v3_second",
        "--timeline-json", str(timeline_path), "--source-id", "video_0003",
        "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl), "--append",
    ]) == 0
    both = load_rows(out_jsonl, fold=0, split="train")
    assert len(both) == 2
    assert [_sha256(p) for p in both[0]["frames"]] == first_hashes


def test_preflight_blocks_test_excluded_mismatch_and_overbudget_before_probing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v3 = _make_tiny_mp4(tmp_path / "v3.mp4", src="testsrc2")
    v5_test = _make_tiny_mp4(tmp_path / "video_0005.mp4", src="smptebars")
    v6_excl = _make_tiny_mp4(tmp_path / "video_0006.mp4", src="rgbtestsrc")
    v5_clip = _make_tiny_mp4(tmp_path / "video_0005_coverage_01.mp4", width=32, height=44, duration=0.5)
    v6_clip = _make_tiny_mp4(tmp_path / "video_0006_pre_01.mp4", width=32, height=44, duration=0.6)
    virtual_iso = _make_tiny_mp4(
        tmp_path / "polymer_yellow_film_grip_root_baseline_v2.mp4", width=32, height=44, duration=0.7
    )
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        {"video_0003": (v3, v3), "video_0005": (v5_test, v5_test), "video_0006": (v6_excl, v6_excl)},
        candidates=[
            ("video_0005_coverage_01", "video_0005", v5_clip),
            ("video_0006_pre_01", "video_0006", v6_clip),
        ],
    )
    timeline_path = tmp_path / "timeline.json"
    timeline_path.write_text(
        json.dumps(
            {
                "sources": [
                    _timeline_entry("video_0003", "train"),
                    _timeline_entry("video_0005", "test"),
                    _timeline_entry("video_0006", "excluded"),
                ]
            }
        ),
        encoding="utf-8",
    )

    probed = []
    monkeypatch.setattr(ep, "probe_frame_timestamps", lambda *a, **kw: probed.append((a, kw)) or [0.0, 0.1])

    out_dir = tmp_path / "clean_frames"
    out_jsonl = tmp_path / "clean.jsonl"
    out_payload = tmp_path / "clean_predict.json"

    # 1. Mode A with DEC-007 excluded source must fail before probing or writing PNGs.
    with pytest.raises(ValueError, match="excluded"):
        main([
            "--video", str(v6_excl), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir),
            "--timeline-json", str(timeline_path), "--source-id", "video_0006",
            "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl),
        ])

    # 2. Standalone Mode B with frozen test source (by id or disguised SHA-256) or DEC-007 excluded source must be rejected.
    disguised_test = tmp_path / "disguised.mp4"
    disguised_test.write_bytes(v5_test.read_bytes())
    with pytest.raises(ValueError, match="test"):
        main([
            "--video", str(v5_test), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir),
            "--timeline-json", str(timeline_path), "--source-id", "video_0005",
            "--predict-payload-json", str(out_payload),
        ])
    with pytest.raises(ValueError, match="test"):
        main([
            "--video", str(disguised_test), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir),
            "--predict-payload-json", str(out_payload),
        ])
    with pytest.raises(ValueError, match="excluded"):
        main([
            "--video", str(v6_excl), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir),
            "--predict-payload-json", str(out_payload),
        ])
    # 2b. Standalone Mode B without --source-id must also reject test clips, excluded clips,
    # renamed clips, isolated virtual videos, and unlisted videos before probing.
    renamed_test_clip = tmp_path / "renamed_clip_a.mp4"
    renamed_test_clip.write_bytes(v5_clip.read_bytes())
    renamed_excl_clip = tmp_path / "renamed_clip_b.mp4"
    renamed_excl_clip.write_bytes(v6_clip.read_bytes())
    renamed_virtual = tmp_path / "renamed_virtual.mp4"
    renamed_virtual.write_bytes(virtual_iso.read_bytes())
    for bad_video, pattern in (
        (v5_clip, "test"),
        (renamed_test_clip, "test"),
        (v6_clip, "excluded"),
        (renamed_excl_clip, "excluded"),
        (virtual_iso, "excluded|isolated"),
        (renamed_virtual, "does not match any allowed"),
    ):
        with pytest.raises(ValueError, match=pattern):
            main([
                "--video", str(bad_video), "--manifest-json", str(manifest_path),
                "--t-end", "1.0", "--frames-dir", str(out_dir),
                "--predict-payload-json", str(out_payload),
            ])

    # 3. Video/source mismatch (source_id=video_0003 paired with video_0005 file or an unknown video) must be rejected.
    unrelated = _make_tiny_mp4(tmp_path / "other.mp4", width=40, height=52, duration=0.4)
    with pytest.raises(ValueError, match="test"):
        main([
            "--video", str(v5_test), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir),
            "--timeline-json", str(timeline_path), "--source-id", "video_0003",
            "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl),
        ])
    with pytest.raises(ValueError, match="does not match manifest"):
        main([
            "--video", str(unrelated), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir),
            "--timeline-json", str(timeline_path), "--source-id", "video_0003",
            "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl),
        ])

    # 4. Over-budget --total-k 24 (>16 encoder cap) must be rejected before probing.
    with pytest.raises(ValueError, match="16"):
        main([
            "--video", str(v3), "--manifest-json", str(manifest_path),
            "--t-end", "1.0", "--frames-dir", str(out_dir), "--total-k", "24",
            "--timeline-json", str(timeline_path), "--source-id", "video_0003",
            "--fold", "0", "--split", "train", "--output-jsonl", str(out_jsonl),
        ])

    assert probed == []
    assert not out_dir.exists() and not out_jsonl.exists() and not out_payload.exists()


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


def test_guards_reject_data_dir_and_bad_splits(tmp_path: Path) -> None:
    video = _make_tiny_mp4(tmp_path / "g.mp4", duration=0.4)
    with pytest.raises(UnsafeOutputPathError):
        extract_frames_png(video, [0, 1], DATA_DIR / "should_not_write")

    fake_frame = tmp_path / "f0.png"
    Image.new("RGB", (4, 4)).save(fake_frame, "PNG")
    with pytest.raises(ValueError, match="excluded"):
        build_training_row(
            _timeline_entry("video_0006", "train"),
            fold=0, split="train", t_end=0.3,
            frame_indices=[0, 1], frame_timestamps=[0.0, 0.1],
            frame_paths=[fake_frame, fake_frame], output_jsonl=tmp_path / "x.jsonl",
        )
    with pytest.raises(ValueError, match="split"):
        build_training_row(
            _timeline_entry("video_0005", "test"),
            fold=0, split="test", t_end=0.3,
            frame_indices=[0, 1], frame_timestamps=[0.0, 0.1],
            frame_paths=[fake_frame, fake_frame], output_jsonl=tmp_path / "x.jsonl",
        )
    with pytest.raises(ValueError, match="expected 'train'"):
        build_training_row(
            _timeline_entry("video_0001", "val"),
            fold=0, split="train", t_end=0.3,
            frame_indices=[0, 1], frame_timestamps=[0.0, 0.1],
            frame_paths=[fake_frame, fake_frame], output_jsonl=tmp_path / "x.jsonl",
        )
