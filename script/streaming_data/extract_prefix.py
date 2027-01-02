"""Extract a causal streaming prefix as lossless PNGs with true ffprobe timestamps.

Run with python -m script.streaming_data.extract_prefix.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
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
from script.data_split.exclusions import assert_training_ids_allowed, load_dev_exclusions

from .derive_labels import derive_streaming_target
from .sampler import StreamingFrameBuffer
from .review import backfill_aux_fields, check_authority, check_review

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_SUBVIDEO_MANIFEST = DATA_DIR / "sub_video/manifest.json"
DEFAULT_TEST_SPLIT = DATA_DIR / "splits/three-fold/test.json"
MAX_ENCODER_FRAMES = 16


def _guard_output(path: Path) -> Path:
    return assert_safe_output_path(path, forbidden_roots=(DATA_DIR,))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_test_source_ids(test_split_path: Path = DEFAULT_TEST_SPLIT) -> set[str]:
    if not test_split_path.is_file():
        raise FileNotFoundError(f"test split file missing: {test_split_path}")
    return set(json.loads(test_split_path.read_text(encoding="utf-8"))["video_ids"])


def _load_manifest_index(manifest_path: Path = DEFAULT_SUBVIDEO_MANIFEST) -> tuple[dict[str, dict], dict[str, list[tuple[str, str]]]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"subvideo manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = {
        src["video_id"]: src
        for src in manifest.get("sources", ())
        if isinstance(src, dict) and "video_id" in src
    }
    candidate_sha_owners: dict[str, list[tuple[str, str]]] = {}
    for cand in manifest.get("candidates", ()):
        if not isinstance(cand, dict):
            continue
        cid = cand.get("candidate_id")
        sid = cand.get("source_video_id")
        out_sha = (cand.get("output") or {}).get("sha256") if isinstance(cand.get("output"), dict) else None
        if isinstance(cid, str) and isinstance(sid, str) and isinstance(out_sha, str) and out_sha:
            candidate_sha_owners.setdefault(out_sha, []).append((sid, cid))
    return sources, candidate_sha_owners


def _assert_source_allowed(
    source_id: str,
    *,
    test_ids: set[str],
    exclusions,
    candidate_id: str | None = None,
) -> None:
    assert_training_ids_allowed(source_id, candidate_id)
    if source_id in test_ids:
        raise ValueError(f"source_id {source_id!r} belongs to frozen test split and is forbidden")
    if exclusions.is_excluded(source_id=source_id, candidate_id=candidate_id):
        raise ValueError(f"media {candidate_id or source_id!r} is excluded by DEC-007")


def verify_video_identity(
    video_path: Path,
    *,
    source_id: str | None = None,
    manifest_path: Path = DEFAULT_SUBVIDEO_MANIFEST,
    test_split_path: Path = DEFAULT_TEST_SPLIT,
) -> str:
    """Verify video maps to an allowed manifest source/ROI and is never test, excluded, or isolated virtual."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    test_ids = _load_test_source_ids(test_split_path)
    exclusions = load_dev_exclusions()
    manifest_sources, candidate_sha_owners = _load_manifest_index(manifest_path)

    if source_id is not None:
        _assert_source_allowed(source_id, test_ids=test_ids, exclusions=exclusions)

    # Reject obvious test, excluded subvideo, or isolated virtual filenames before hashing.
    stem = video_path.stem
    assert_training_ids_allowed(stem)
    if stem in test_ids:
        raise ValueError(f"video {video_path.name!r} belongs to frozen test split and is forbidden")
    if exclusions.is_excluded(source_id=stem, candidate_id=stem):
        raise ValueError(f"video {video_path.name!r} is excluded or isolated by DEC-007")

    video_sha = _sha256_file(video_path)

    # Reject any subvideo clip (even if renamed) belonging to test or DEC-007 excluded items.
    for cand_sid, cand_id in candidate_sha_owners.get(video_sha, ()):
        _assert_source_allowed(cand_sid, candidate_id=cand_id, test_ids=test_ids, exclusions=exclusions)

    sha_owners = sorted(
        sid
        for sid, rec in manifest_sources.items()
        if video_sha in (rec.get("source_sha256"), rec.get("roi_sha256"))
    )
    for owner in sha_owners:
        _assert_source_allowed(owner, test_ids=test_ids, exclusions=exclusions)

    if source_id is not None:
        if source_id not in manifest_sources:
            raise ValueError(f"unknown source_id {source_id!r} not in {manifest_path.name}")
        rec = manifest_sources[source_id]
        expected_hashes = {h for h in (rec.get("source_sha256"), rec.get("roi_sha256")) if h}
        if not expected_hashes or video_sha not in expected_hashes:
            raise ValueError(
                f"video {video_path} (sha256={video_sha[:12]}...) does not match manifest "
                f"source or ROI video for {source_id!r}"
            )
    elif not sha_owners:
        raise ValueError(
            f"video {video_path} (sha256={video_sha[:12]}...) does not match any allowed "
            f"source or ROI video in {manifest_path.name}"
        )
    return video_sha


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
    if isinstance(total_k, bool) or not isinstance(total_k, int) or total_k > MAX_ENCODER_FRAMES:
        raise ValueError(f"total_k must be an integer <= {MAX_ENCODER_FRAMES}, got {total_k!r}")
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
    """Decode exact frame indices via ffmpeg to lossless rgb24 PNGs without overwriting existing files."""
    if not frame_indices or any(i < 0 for i in frame_indices) or any(
        a >= b for a, b in zip(frame_indices, frame_indices[1:])
    ):
        raise ValueError("frame_indices must be non-empty, nonnegative, and strictly increasing")
    if len(frame_indices) > MAX_ENCODER_FRAMES:
        raise ValueError(f"cannot extract more than {MAX_ENCODER_FRAMES} frames, got {len(frame_indices)}")
    if not isfinite(roi_jitter) or not 0.0 <= roi_jitter <= 0.25:
        raise ValueError(f"roi_jitter must be in [0.0, 0.25], got {roi_jitter!r}")
    if not prefix or "/" in prefix or "\\" in prefix or ".." in prefix:
        raise ValueError(f"prefix must be a plain filename stem, got {prefix!r}")
    out_dir = _guard_output(Path(output_dir))
    dest_paths = [_guard_output(out_dir / f"{prefix}_{idx:06d}.png") for idx in frame_indices]
    conflicts = [p for p in dest_paths if p.exists()]
    if conflicts:
        raise FileExistsError(
            f"refusing to overwrite {len(conflicts)} existing extracted frame(s) "
            f"(first: {conflicts[0]}); use a unique --prefix or --frames-dir"
        )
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
        for src, dest in zip(decoded, dest_paths):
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
    matches = [s for s in sources if s.get("source_id") == source_id]
    if len(matches) > 1:
        raise ValueError(f"duplicate timeline entry for {source_id}")
    if matches:
        return matches[0]
    raise KeyError(f"source_id {source_id!r} not found in {timeline_json}")


def _source_record(source_id):
    from .init_timeline import build_timeline

    return next(s for s in build_timeline()["sources"] if s["source_id"] == source_id)


def _validate_training_entry(
    entry: dict,
    *,
    fold: int,
    split: str,
    test_split_path: Path = DEFAULT_TEST_SPLIT,
) -> None:
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    source_id = entry["source_id"]
    _assert_source_allowed(source_id, test_ids=_load_test_source_ids(test_split_path), exclusions=load_dev_exclusions())
    fold_key = f"fold_{fold}"
    expected_role = (entry.get("fold_assignment") or {}).get(fold_key)
    if expected_role != split:
        raise ValueError(
            f"source {source_id!r} has {fold_key} role {expected_role!r}, expected {split!r}"
        )

    split_file = DATA_DIR / "splits/three-fold" / f"{fold_key}_{split}.json"
    if source_id not in json.loads(split_file.read_text(encoding="utf-8"))["video_ids"]:
        raise ValueError(f"{source_id} outside authoritative split {fold_key}/{split}")
    check_review(entry)


def check_prefix(entry, end, indices, timestamps):
    if not 0.6 <= end <= entry["duration_sec"] or not 2 <= len(indices) <= MAX_ENCODER_FRAMES:
        raise ValueError("training requires 0.60s <= t_end <= duration and 2–16 real frames")
    if len(indices) != len(timestamps) or any(
        not 0 <= i < entry["total_frames"] for i in indices
    ) or any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("invalid or misaligned frame indices")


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
    test_split_path: Path = DEFAULT_TEST_SPLIT,
    original: dict | None = None,
    label_window_sec: float | None = None,
) -> dict:
    """Build one JSONL record compatible with script.jev_cls.train.load_rows()."""
    if len(frame_paths) != len(frame_indices):
        raise ValueError("frame paths must match indices")
    orig = original if original is not None else _source_record(entry["source_id"])
    entry = backfill_aux_fields(entry, orig)
    _validate_training_entry(entry, fold=fold, split=split, test_split_path=test_split_path)
    check_authority(entry, orig)
    check_prefix(entry, t_end, frame_indices, frame_timestamps)
    targets = derive_streaming_target(entry, t_end, frame_timestamps, label_window_sec=label_window_sec)
    base_dir = Path(output_jsonl).resolve().parent
    rel_frames = [Path(os.path.relpath(p.resolve(), base_dir)).as_posix() for p in frame_paths]
    return {
        "source_id": entry["source_id"],
        "material_type": entry["material_type"],
        "is_composite": bool(entry["is_composite"]),
        "fold": f"fold_{fold}",
        "split": split,
        "t_end": float(t_end),
        "t_observed": frame_timestamps[-1],
        "frame_indices": frame_indices,
        "frame_timestamps": frame_timestamps,
        "frames": rel_frames,
        "targets": targets,
        **({"label_window_sec": float(label_window_sec)} if label_window_sec is not None else {}),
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
    if not 2 <= len(frame_paths) <= MAX_ENCODER_FRAMES:
        raise ValueError(f"/v1/jev/predict requires 2–{MAX_ENCODER_FRAMES} frames, got {len(frame_paths)}")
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
    parser.add_argument("--prefix", default="frame", help="Filename prefix for extracted PNGs (unique per sample)")
    parser.add_argument("--total-k", type=int, default=16)
    parser.add_argument("--recent-k", type=int, default=4)
    parser.add_argument("--recent-window-sec", type=float, default=2.0)
    parser.add_argument("--label-window-sec", type=float)
    parser.add_argument("--roi-jitter", type=float, default=0.0, help="Optional 3:4 training ROI jitter in [0, 0.25]")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed for ROI jitter")
    parser.add_argument("--manifest-json", type=Path, default=DEFAULT_SUBVIDEO_MANIFEST,
                        help="Manifest mapping source_id to expected source/ROI SHA-256")
    # Mode A: training/val JSONL row
    parser.add_argument("--timeline-json", type=Path, default=None)
    parser.add_argument("--source-id", type=str, default=None)
    parser.add_argument("--fold", type=int, choices=range(3), default=None)
    parser.add_argument("--split", choices=("train", "val"), default=None)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--append", action="store_true", help="Append to --output-jsonl instead of overwriting")
    # Mode B: /v1/jev/predict request payload
    parser.add_argument("--predict-payload-json", type=Path, default=None)
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument("--material-type", type=str, default=None)
    prior.add_argument("--no-material-prior", action="store_true", help="Omit material from prediction payload")
    args = parser.parse_args(argv)

    mode_a = args.output_jsonl is not None
    mode_b = args.predict_payload_json is not None
    if not mode_a and not mode_b:
        parser.error("specify at least one of --output-jsonl (Mode A) or --predict-payload-json (Mode B)")
    if mode_a and any(v is None for v in (args.timeline_json, args.source_id, args.fold, args.split)):
        parser.error("Mode A (--output-jsonl) requires --timeline-json, --source-id, --fold, and --split")

    # 1. Fail-closed validation BEFORE any probing, decoding, or writing.
    if not 2 <= args.total_k <= MAX_ENCODER_FRAMES or not 0 <= args.recent_k < args.total_k:
        raise ValueError(
            f"require 2 <= total_k <= {MAX_ENCODER_FRAMES} and 0 <= recent_k < total_k "
            f"(got total_k={args.total_k}, recent_k={args.recent_k})"
        )
    if not isfinite(args.t_end) or args.t_end < 0:
        raise ValueError(f"t_end must be finite and nonnegative, got {args.t_end!r}")
    if args.label_window_sec is not None and (not isfinite(args.label_window_sec) or args.label_window_sec < 0):
        parser.error("--label-window-sec must be finite and nonnegative")
    if not isfinite(args.roi_jitter) or not 0.0 <= args.roi_jitter <= 0.25:
        raise ValueError(f"roi_jitter must be in [0.0, 0.25], got {args.roi_jitter!r}")

    frames_dir = _guard_output(args.frames_dir)
    out_jsonl = _guard_output(args.output_jsonl) if mode_a else None
    out_payload = _guard_output(args.predict_payload_json) if mode_b else None

    entry = None
    if args.timeline_json is not None and args.source_id is not None:
        entry = _find_timeline_entry(args.timeline_json, args.source_id)
    if mode_a:
        assert entry is not None
        original = _source_record(args.source_id)
        entry = backfill_aux_fields(entry, original)
        _validate_training_entry(entry, fold=args.fold, split=args.split)
        check_authority(entry, original)

    if args.roi_jitter and (not mode_a or args.split != "train" or mode_b or args.seed is None):
        raise ValueError("ROI jitter requires training-only export with an explicit seed")
    video_sha = verify_video_identity(args.video, source_id=args.source_id, manifest_path=args.manifest_json)
    if mode_a:
        media = _load_manifest_index(args.manifest_json)[0][args.source_id]
        if media["roi_sha256"] != video_sha:
            raise ValueError("training requires the reviewed ROI video")

    # 2. Probe and sample, then verify frame-count constraints before touching disk.
    timestamps = probe_frame_timestamps(args.video)
    frame_indices, frame_timestamps = sample_causal_prefix(
        timestamps,
        args.t_end,
        total_k=args.total_k,
        recent_k=args.recent_k,
        recent_window_sec=args.recent_window_sec,
    )
    if mode_a:
        check_review(entry, pts=timestamps)
        if len(timestamps) != entry["total_frames"] or timestamps != media["roi_media"]["timestamps"]:
            raise ValueError("ROI timestamp mismatch")
        check_prefix(entry, args.t_end, frame_indices, frame_timestamps)
    if mode_b and not 2 <= len(frame_indices) <= MAX_ENCODER_FRAMES:
        raise ValueError(
            f"/v1/jev/predict requires 2–{MAX_ENCODER_FRAMES} sampled frames, got {len(frame_indices)}"
        )

    # 3. Extract PNGs (refuses to overwrite existing files before invoking ffmpeg).
    frame_paths = extract_frames_png(
        args.video,
        frame_indices,
        frames_dir,
        prefix=args.prefix,
        roi_jitter=args.roi_jitter,
        seed=args.seed,
    )

    if mode_a:
        assert out_jsonl is not None and entry is not None
        row = build_training_row(
            entry,
            fold=args.fold,
            split=args.split,
            t_end=args.t_end,
            frame_indices=frame_indices,
            frame_timestamps=frame_timestamps,
            frame_paths=frame_paths,
            output_jsonl=out_jsonl,
            original=original,
            label_window_sec=args.label_window_sec,
        )
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.append else "w"
        with out_jsonl.open(mode, encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    if mode_b:
        assert out_payload is not None
        material = args.material_type
        if not args.no_material_prior and material is None and entry is not None:
            material = entry.get("material_type")
        payload = build_predict_payload(frame_paths, frame_timestamps, args.t_end, material_type=material)
        out_payload.parent.mkdir(parents=True, exist_ok=True)
        out_payload.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
