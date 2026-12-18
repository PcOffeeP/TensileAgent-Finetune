"""Extract a causal streaming prefix as lossless PNGs with true ffprobe timestamps.

Run with python -m script.streaming_data.extract_prefix.
"""
from __future__ import annotations

import argparse
import base64
import json
from math import isfinite
import os
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from script.checks.output_guard import assert_safe_output_path
from script.five_label_eval.exclusions import assert_training_ids_allowed, load_dev_exclusions

from .derive_labels import derive_streaming_target
from .sampler import StreamingFrameBuffer

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def _guard_output(path: Path) -> Path:
    return assert_safe_output_path(path, forbidden_roots=(DATA_DIR,))


def probe_frame_timestamps(video_path: Path) -> list[float]:
    """Read true monotonic per-frame presentation timestamps (seconds) via ffprobe."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time,pts_time",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout or "{}")
    frames = payload.get("frames") or []
    if not frames:
        raise ValueError(f"no video frames found by ffprobe in {video_path}")
    timestamps: list[float] = []
    for idx, frame in enumerate(frames):
        raw = frame.get("best_effort_timestamp_time")
        if raw in (None, "", "N/A"):
            raw = frame.get("pts_time")
        if raw in (None, "", "N/A"):
            raise ValueError(f"frame {idx} in {video_path} lacks a readable presentation timestamp")
        ts = float(raw)
        if ts == 0.0:
            ts = 0.0
        if not isfinite(ts) or ts < 0:
            raise ValueError(f"frame {idx} in {video_path} has invalid timestamp {ts!r}")
        if timestamps and ts <= timestamps[-1]:
            raise ValueError(
                f"non-increasing frame timestamp at frame {idx} in {video_path}: "
                f"{ts} <= {timestamps[-1]}"
            )
        timestamps.append(ts)
    return timestamps


def sample_causal_prefix(
    timestamps: list[float],
    t_end: float,
    *,
    total_k: int = 16,
    recent_k: int = 4,
    recent_window_sec: float = 2.0,
) -> tuple[list[int], list[float]]:
    """Sample causal frame indices and timestamps from frames with ts <= t_end."""
    if not isfinite(t_end) or t_end < 0:
        raise ValueError(f"t_end must be finite and nonnegative, got {t_end!r}")
    buf = StreamingFrameBuffer()
    for idx, ts in enumerate(timestamps):
        if ts > t_end:
            break
        buf.push(ts, idx)
    sampled = buf.sample(total_k=total_k, recent_k=recent_k, recent_window_sec=recent_window_sec)
    if not sampled:
        raise ValueError(f"no video frames exist at or before t_end={t_end}")
    frame_timestamps = [float(ts) for ts, _ in sampled]
    frame_indices = [int(idx) for _, idx in sampled]
    return frame_indices, frame_timestamps


def compute_roi_jitter_box(
    width: int,
    height: int,
    roi_jitter: float = 0.0,
    seed: int | None = None,
) -> tuple[int, int, int, int] | None:
    """Compute one deterministic 3:4 jittered crop box shared across all frames in a sample."""
    if not isfinite(roi_jitter) or not 0.0 <= roi_jitter <= 0.25:
        raise ValueError(f"roi_jitter must be in [0.0, 0.25], got {roi_jitter!r}")
    if width < 2 or height < 2:
        raise ValueError(f"invalid frame size {width}x{height}")
    if roi_jitter == 0.0:
        return None
    # Start from the largest centered 3:4 box inside (width, height).
    if width * 4 <= height * 3:
        base_w = width
        base_h = max(2, min(height, round(width * 4 / 3)))
    else:
        base_h = height
        base_w = max(2, min(width, round(height * 3 / 4)))
    rng = random.Random(seed)
    scale = rng.uniform(1.0 - roi_jitter, 1.0)
    crop_w = max(2, min(width, round(base_w * scale)))
    crop_h = max(2, min(height, round(crop_w * 4 / 3)))
    if crop_h > height:
        crop_h = height
        crop_w = max(2, min(width, round(crop_h * 3 / 4)))
    max_x = width - crop_w
    max_y = height - crop_h
    center_x = max_x / 2.0
    center_y = max_y / 2.0
    dx = rng.uniform(-roi_jitter, roi_jitter) * width
    dy = rng.uniform(-roi_jitter, roi_jitter) * height
    x0 = max(0, min(max_x, round(center_x + dx)))
    y0 = max(0, min(max_y, round(center_y + dy)))
    return (x0, y0, x0 + crop_w, y0 + crop_h)


def extract_frames_png(
    video_path: Path,
    frame_indices: list[int],
    output_dir: Path,
    *,
    prefix: str = "frame",
    roi_jitter: float = 0.0,
    seed: int | None = None,
) -> list[Path]:
    """Decode exact frame indices via ffmpeg to lossless rgb24 PNGs (10-bit/VFR safe)."""
    if not frame_indices or any(i < 0 for i in frame_indices) or any(
        a >= b for a, b in zip(frame_indices, frame_indices[1:])
    ):
        raise ValueError("frame_indices must be non-empty, nonnegative, and strictly increasing")
    out_dir = _guard_output(Path(output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    select_expr = "+".join(f"eq(n,{i})" for i in frame_indices)
    with TemporaryDirectory(dir=out_dir) as staging:
        pattern = str(Path(staging) / "decoded_%04d.png")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"select='{select_expr}'",
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "image2",
                pattern,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        decoded = sorted(Path(staging).glob("decoded_*.png"))
        if len(decoded) != len(frame_indices):
            raise RuntimeError(
                f"expected {len(frame_indices)} extracted frames from {video_path}, got {len(decoded)}"
            )
        sizes = set()
        for p in decoded:
            with Image.open(p) as img:
                sizes.add(img.size)
        if len(sizes) != 1:
            raise ValueError(f"extracted frames have inconsistent sizes: {sorted(sizes)}")
        width, height = next(iter(sizes))
        crop_box = compute_roi_jitter_box(width, height, roi_jitter=roi_jitter, seed=seed)
        saved: list[Path] = []
        for idx, src in zip(frame_indices, decoded):
            dest = _guard_output(out_dir / f"{prefix}_{idx:06d}.png")
            if crop_box is None:
                shutil.move(str(src), str(dest))
            else:
                with Image.open(src) as img:
                    img.convert("RGB").crop(crop_box).save(dest, format="PNG")
            saved.append(dest)
    return saved


def _find_timeline_entry(timeline_json: Path, source_id: str) -> dict:
    doc = json.loads(Path(timeline_json).read_text(encoding="utf-8"))
    sources = doc.get("sources", doc) if isinstance(doc, dict) else doc
    for entry in sources:
        if entry.get("source_id") == source_id:
            return entry
    raise KeyError(f"source_id {source_id!r} not found in {timeline_json}")


def build_training_row(
    entry: dict,
    *,
    fold: int,
    split: str,
    t_end: float,
    frame_indices: list[int],
    frame_timestamps: list[float],
    frame_paths: list[Path],
    output_jsonl: Path,
) -> dict:
    """Build one JSONL record compatible with script.jev_cls.train.load_rows()."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    source_id = entry["source_id"]
    assert_training_ids_allowed(source_id)
    exclusions = load_dev_exclusions()
    if exclusions.is_excluded(source_id=source_id):
        raise ValueError(f"source_id {source_id!r} is excluded by DEC-007")
    fold_key = f"fold_{fold}"
    expected_role = (entry.get("fold_assignment") or {}).get(fold_key)
    if expected_role != split:
        raise ValueError(
            f"source {source_id!r} has {fold_key} role {expected_role!r}, expected {split!r}"
        )
    targets = derive_streaming_target(entry, t_end, frame_timestamps)
    base_dir = Path(output_jsonl).resolve().parent
    rel_frames = [Path(os.path.relpath(p.resolve(), base_dir)).as_posix() for p in frame_paths]
    return {
        "source_id": source_id,
        "material_type": entry["material_type"],
        "is_composite": bool(entry["is_composite"]),
        "fold": fold_key,
        "split": split,
        "t_end": float(t_end),
        "frame_indices": frame_indices,
        "frame_timestamps": frame_timestamps,
        "frames": rel_frames,
        "targets": targets,
        "authoritative_mode": entry.get("authoritative_mode"),
        "t_frac_post": entry.get("t_frac_post"),
    }


def build_predict_payload(
    frame_paths: list[Path],
    frame_timestamps: list[float],
    t_end: float,
    *,
    material_type: str | None = None,
) -> dict:
    """Build a JSON body ready for POST /v1/jev/predict."""
    if not 2 <= len(frame_paths) <= 16:
        raise ValueError(f"/v1/jev/predict requires 2–16 frames, got {len(frame_paths)}")
    encoded = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in frame_paths]
    payload: dict = {
        "frames": encoded,
        "frame_timestamps": frame_timestamps,
        "t_end": float(t_end),
    }
    if material_type is not None:
        payload["material_type"] = material_type
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Path to source or ROI .mp4 video")
    parser.add_argument("--t-end", type=float, required=True, help="Causal observation cutoff time (sec)")
    parser.add_argument("--frames-dir", type=Path, required=True, help="Output directory for lossless PNGs (outside data/)")
    parser.add_argument("--prefix", default="frame", help="Filename prefix for extracted PNGs")
    parser.add_argument("--total-k", type=int, default=16)
    parser.add_argument("--recent-k", type=int, default=4)
    parser.add_argument("--recent-window-sec", type=float, default=2.0)
    parser.add_argument("--roi-jitter", type=float, default=0.0, help="Optional 3:4 training ROI jitter in [0, 0.25]")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed for ROI jitter")
    # Mode A: training/val JSONL row
    parser.add_argument("--timeline-json", type=Path, default=None)
    parser.add_argument("--source-id", type=str, default=None)
    parser.add_argument("--fold", type=int, choices=range(3), default=None)
    parser.add_argument("--split", choices=("train", "val"), default=None)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--append", action="store_true", help="Append to --output-jsonl instead of overwriting")
    # Mode B: /v1/jev/predict request payload
    parser.add_argument("--predict-payload-json", type=Path, default=None)
    parser.add_argument("--material-type", type=str, default=None)
    args = parser.parse_args(argv)

    mode_a = args.output_jsonl is not None
    mode_b = args.predict_payload_json is not None
    if not mode_a and not mode_b:
        parser.error("specify at least one of --output-jsonl (Mode A) or --predict-payload-json (Mode B)")
    if mode_a and any(v is None for v in (args.timeline_json, args.source_id, args.fold, args.split)):
        parser.error("Mode A (--output-jsonl) requires --timeline-json, --source-id, --fold, and --split")

    timestamps = probe_frame_timestamps(args.video)
    frame_indices, frame_timestamps = sample_causal_prefix(
        timestamps,
        args.t_end,
        total_k=args.total_k,
        recent_k=args.recent_k,
        recent_window_sec=args.recent_window_sec,
    )
    frame_paths = extract_frames_png(
        args.video,
        frame_indices,
        args.frames_dir,
        prefix=args.prefix,
        roi_jitter=args.roi_jitter,
        seed=args.seed,
    )

    if mode_a:
        out_jsonl = _guard_output(args.output_jsonl)
        entry = _find_timeline_entry(args.timeline_json, args.source_id)
        row = build_training_row(
            entry,
            fold=args.fold,
            split=args.split,
            t_end=args.t_end,
            frame_indices=frame_indices,
            frame_timestamps=frame_timestamps,
            frame_paths=frame_paths,
            output_jsonl=out_jsonl,
        )
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.append else "w"
        with out_jsonl.open(mode, encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    if mode_b:
        out_payload = _guard_output(args.predict_payload_json)
        material = args.material_type
        if material is None and args.timeline_json is not None and args.source_id is not None:
            material = _find_timeline_entry(args.timeline_json, args.source_id).get("material_type")
        payload = build_predict_payload(frame_paths, frame_timestamps, args.t_end, material_type=material)
        out_payload.parent.mkdir(parents=True, exist_ok=True)
        out_payload.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
