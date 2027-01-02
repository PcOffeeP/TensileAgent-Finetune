"""Freeze development schedules and optionally materialize event PNGs and JSONL."""
import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from script.checks.output_guard import assert_safe_output_path

from .anchors import event_anchors, reference_event, replay_anchors
from .derive_labels import derive_streaming_target
from .extract_prefix import (
    DEFAULT_SUBVIDEO_MANIFEST, _validate_training_entry, build_training_row, extract_frames_png,
    probe_frame_timestamps, sample_causal_prefix, verify_video_identity,
)
from .init_timeline import build_timeline
from .qa_gate import classify_sample_bin, render_4x4_contact_sheet
from .review import backfill_aux_fields, check_authority, check_review
from .sampler import StreamingFrameBuffer


def _line(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"


def _entries(path, fold, selected):
    source_data = json.loads(path.read_text(encoding="utf-8"))["sources"]
    index = {s["source_id"]: s for s in source_data}
    if len(index) != len(source_data):
        raise ValueError("duplicate timeline source")
    key = f"fold_{fold}"
    base = {s["source_id"]: s for s in build_timeline()["sources"] if s["fold_assignment"][key] in ("train", "val")}
    ids = set(selected) if selected else set(base)
    if not ids <= base.keys() or not ids <= index.keys():
        raise ValueError("missing or forbidden development sources")
    media = {s["video_id"]: s for s in json.loads(DEFAULT_SUBVIDEO_MANIFEST.read_text())["sources"]}
    for sid in sorted(ids):
        entry = backfill_aux_fields(index[sid], base[sid])
        role = base[sid]["fold_assignment"][key]
        _validate_training_entry(entry, fold=fold, split=role)
        check_authority(entry, base[sid])
        check_review(entry, pts=media[sid]["roi_media"]["timestamps"])
        yield entry, role, media[sid], base[sid]


def replay_rows(entry, pts, step, recent_k, *, recent_window_sec=2.0, label_window_sec=None):
    buffer = StreamingFrameBuffer()
    pos = 0
    for point in replay_anchors(pts, entry["duration_sec"], step):
        end = point["end_frame"]
        while pos <= end:
            buffer.push(pts[pos], pos)
            pos += 1
        times, indices = zip(*buffer.sample(recent_k=recent_k, recent_window_sec=recent_window_sec))
        row = dict(**point, source_id=entry["source_id"], step=step, reference=reference_event(entry, pts, end),
                   frame_indices=indices, frame_timestamps=times,
                   recent_window_sec=float(recent_window_sec),
                   targets=derive_streaming_target(entry, point["t_end"], times, label_window_sec=label_window_sec))
        if label_window_sec is not None:
            row["label_window_sec"] = float(label_window_sec)
        yield row


def materialize(entry, role, media, plan, args, folder, original):
    sid = entry["source_id"]
    video = args.roi_dir / f"{sid}.mp4"
    if verify_video_identity(video, source_id=sid) != media["roi_sha256"]:
        raise ValueError(f"{sid} requires the reviewed ROI")
    pts = probe_frame_timestamps(video)
    if pts != media["roi_media"]["timestamps"]:
        raise ValueError(f"{sid} ROI timestamp mismatch")
    output = folder / f"{role}.jsonl"
    for point in plan:
        end = point["t_end"]
        indices, times = sample_causal_prefix(pts, end, recent_k=args.recent_k,
                                              recent_window_sec=args.recent_window_sec)
        stem = f"{sid}_{indices[-1]:06d}"
        paths = extract_frames_png(video, indices, folder / "frames" / stem)
        sample = build_training_row(entry, fold=args.fold, split=role, t_end=end, frame_indices=indices,
                                    frame_timestamps=times, frame_paths=paths, output_jsonl=output, original=original,
                                    label_window_sec=args.label_window_sec)
        sample.update(stage=point["stage"], reference=point["reference"], recent_k=args.recent_k,
                      recent_window_sec=args.recent_window_sec)
        sample["qa_bin"] = classify_sample_bin(sample, entry)
        if not args.no_contact_sheets:
            from PIL import Image

            sheets = folder / sample["qa_bin"]
            sheets.mkdir(exist_ok=True)
            images = []
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            render_4x4_contact_sheet(images, sheets / f"{stem}.png", f"{sid}   {end:.6f} s")
        with output.open("a", encoding="utf-8") as file:
            file.write(_line(sample))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(3))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-id", action="append", help="repeat for an explicitly partial pilot")
    parser.add_argument("--recent-k", type=int, default=4, choices=(0, 2, 4, 6, 8, 10, 12))
    parser.add_argument("--recent-window-sec", type=float, default=2.0)
    parser.add_argument("--label-window-sec", type=float)
    parser.add_argument("--no-contact-sheets", action="store_true")
    parser.add_argument("--step", type=float, default=0.5, help="validation replay cadence in seconds")
    parser.add_argument("--roi-dir", type=Path, help="also export PNGs, blind sheets and training rows")
    parser.add_argument("--train-intact-stride", type=float, default=None,
                        help="optional stride (seconds) to sample extra clean intact anchors for train split only")
    parser.add_argument("--train-intact-cap", type=int, default=0,
                        help="max extra intact anchors per train source (requires --train-intact-stride)")
    args = parser.parse_args(argv)
    windows = dict(recent_window_sec=args.recent_window_sec)
    if args.label_window_sec is not None:
        windows["label_window_sec"] = args.label_window_sec
    for key, value in windows.items():
        if not isfinite(value) or value < 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if (args.train_intact_stride is None) != (args.train_intact_cap == 0):
        parser.error("--train-intact-stride and --train-intact-cap must both be set or both omitted")
    if args.train_intact_stride is not None and (args.train_intact_stride <= 0 or args.train_intact_cap <= 0):
        parser.error("--train-intact-stride and --train-intact-cap must be positive")
    dest = assert_safe_output_path(args.output_dir)
    if dest.exists():
        raise FileExistsError(dest)
    entries = list(_entries(args.timeline, args.fold, args.source_id))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "dataset"
        folder.mkdir()
        schedule = []
        with (folder / "replay.jsonl").open("w", encoding="utf-8") as replay:
            for entry, role, media, original in entries:
                pts = media["roi_media"]["timestamps"]
                extra_kw = (dict(intact_stride_sec=args.train_intact_stride, max_extra_intact=args.train_intact_cap)
                            if role == "train" and args.train_intact_stride is not None else {})
                plan, skips = event_anchors(entry, pts, **extra_kw)
                for point in plan:
                    point["reference"] = reference_event(entry, pts, point["end_frame"])
                schedule.append(dict(source_id=entry["source_id"], split=role,
                                     timeline_sha256=hashlib.sha256(_line(entry).encode()).hexdigest(),
                                     roi_sha256=media["roi_sha256"], events=plan, skipped=skips))
                if role == "val":
                    for row in replay_rows(entry, pts, args.step, args.recent_k, **windows):
                        replay.write(_line(dict(row, fold=args.fold, recent_k=args.recent_k)))
                if args.roi_dir:
                    materialize(entry, role, media, plan, args, folder, original)
        frozen = dict(version=2, fold=args.fold, pilot=bool(args.source_id), step=args.step,
                      recent_k=args.recent_k, sources=schedule, **windows)
        if args.train_intact_stride is not None:
            frozen.update(train_intact_stride=args.train_intact_stride, train_intact_cap=args.train_intact_cap)
        (folder / "schedule.json").write_text(_line(frozen), encoding="utf-8")
        folder.rename(dest)


if __name__ == "__main__":
    main()
