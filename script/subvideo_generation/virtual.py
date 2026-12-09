#!/usr/bin/env python3
"""Generate default sliding windows or dataset-bound event-anchor evaluation clips.

Use the subvideo_generation.generate CLI with --videos-dir, --output-dir and
--mode event-anchor for the independent virtual evaluation track.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
import csv
import hashlib
import math
import os
import re
import tempfile
from pathlib import Path
import subprocess

from script.checks.virtual_dataset import (
    NON_NUMERIC,
    _parse_finite_float,
    _parse_strict_int_str,
    check_dataset,
    normalize_event_row,
)
from script.subvideo_generation.pilot import aligned, replay
from script.subvideo_generation.pilot import pilot as base

SCHEMA = "tensile-virtual-sub-video/1"
INPUT_MODE = "videos_dir"
EVENT_POLICY_VERSION = 3
ROLE = "window"
WINDOW_SECONDS = 20
STEP_SECONDS = 15

# One unreadable or unwritable source must fail that source only, never the batch.
SOURCE_ERRORS = (base.PilotError, OSError, ValueError, KeyError, TypeError)


class VirtualError(base.PilotError):
    """The videos-directory input cannot be used as requested."""


def scan_videos_dir(videos_dir) -> list[Path]:
    """Collect top-level ``*.mp4`` files in name order; ignore everything else."""
    directory = Path(videos_dir)
    if not directory.exists():
        raise VirtualError("videos dir not found: " + str(directory))
    if not directory.is_dir():
        raise VirtualError("videos dir is not a directory: " + str(directory))
    found = []
    for entry in sorted(directory.iterdir(), key=lambda item: item.name):
        if entry.suffix != ".mp4":
            # Non-video files and ordinary subdirectories are not input candidates.
            continue
        if entry.is_symlink():
            raise VirtualError("videos dir contains symlink: " + entry.name)
        if not entry.is_file():
            raise VirtualError("videos dir contains non-regular entry: " + entry.name)
        found.append(entry)
    if not found:
        raise VirtualError("videos dir contains no mp4 files: " + str(directory))
    return found


def plan_virtual_windows(media: dict) -> list[dict]:
    """Split one source video into review windows.

    暂定：20s 窗 / 15s 步长，role=window，待用户确认后可替换。

    This is the only policy point for virtual windows: ``run`` must call it and
    must not compute window boundaries itself. Only ``duration``, ``fps`` and
    ``total_frames`` are read. A clip shorter than one window still yields one
    window covering the whole clip (never zero, never padded), and any remainder
    after the last full window becomes a tail window ending exactly at the end of
    the material instead of being silently dropped.
    """
    duration = float(media["duration"])
    fps = float(media["fps"])
    total_frames = int(media["total_frames"])
    if not duration > 0 or not fps > 0 or total_frames < 1:
        raise VirtualError("unusable source duration, rate or frame count")

    def frame(seconds: float) -> int:
        return min(int(round(seconds * fps)), total_frames)

    windows: list[dict] = []
    start = 0.0
    while start + WINDOW_SECONDS <= duration + 1e-9:
        windows.append({"start_seconds": start, "end_seconds": start + WINDOW_SECONDS,
                        "start_frame": frame(start), "end_frame": frame(start + WINDOW_SECONDS)})
        start += STEP_SECONDS
    last_end = windows[-1]["end_seconds"] if windows else 0.0
    if not windows or duration - last_end > 1e-9:
        # The remaining material is kept as one tail window rather than dropped.
        tail_start = start if windows else 0.0
        windows.append({"start_seconds": tail_start, "end_seconds": duration,
                        "start_frame": frame(tail_start), "end_frame": total_frames})
    for sequence, window in enumerate(windows, 1):
        if window["end_frame"] <= window["start_frame"]:
            raise VirtualError("virtual window has no frames: " + str(sequence))
        window["sequence"] = sequence
        window["role"] = ROLE
    return windows


def plan_event_windows(media, row):
    """Use decoded PTS and zero-based, inclusive CSV anchors; ends are exclusive."""
    pts = media["timestamps"] + [media["duration"]]
    n = media["total_frames"]
    norm = normalize_event_row(row)
    if (norm["total_frames"] is None or norm["fps"] is None
            or n != norm["total_frames"] or not math.isclose(media["fps"], norm["fps"], rel_tol=.001)):
        raise VirtualError("labels.csv and decoded source disagree on frame count or fps")
    windows = []

    def window(role, first, stop, target):
        start = min(max(target, pts[first]), max(pts[first], pts[stop] - 4))
        a = bisect_left(pts, start - 1e-6, first, stop)
        b = min(stop, bisect_left(pts, pts[a] + 4 - 1e-6, a, stop))
        if b - a >= 8 and 3 - 1e-6 <= pts[b] - pts[a] <= 5 + 1e-6:
            windows.append(dict(role=role, sequence=len(windows) + 1, start_frame=a, end_frame=b,
                                start_seconds=pts[a], end_seconds=pts[b]))
            return a, b

    unclamped = norm["unclamped"]
    if norm["state"] == "未断裂":
        window("unclamped" if unclamped else "no_fracture", 0, n, pts[n] / 2 - 2)
    elif norm["state"] == "发生断裂":
        def anchor(frame_val, time_val):
            if frame_val not in NON_NUMERIC:
                parsed = _parse_strict_int_str(frame_val)
                if parsed is None:
                    raise VirtualError("fracture needs integer frame anchor")
                return parsed, "frame"
            if time_val not in NON_NUMERIC:
                parsed = _parse_finite_float(time_val)
                if parsed is None:
                    raise VirtualError("fracture needs finite time anchor")
                # docs/label.md §9: range times are source frame index divided by annotated fps.
                return int(round(parsed * norm["fps"])), "range"
            if norm["point"] not in NON_NUMERIC:
                parsed = _parse_finite_float(norm["point"])
                if parsed is None:
                    raise VirtualError("fracture needs finite time anchor")
                # docs/label.md: fracture time point is after-frame index divided by annotated fps.
                return int(round(parsed * norm["fps"])), "point"
            return None, None

        lower, lower_source = anchor(norm["before"], norm["low"])
        upper, _ = anchor(norm["after"], norm["high"])
        if lower is None or upper is None or not 0 <= lower <= upper < n:
            raise VirtualError("fracture needs bounded labels.csv event anchors")
        center = (pts[lower] + pts[upper]) / 2
        if lower_source in ("frame", "range"):
            window("pre", 0, lower + 1, pts[lower] - 4)
        fraction = .35 + .30 * int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) / 0xffffffff
        bounds = window("fracture", 0, n, center - 4 * fraction)
        if not bounds or not bounds[0] < lower <= upper < bounds[1] - 1:
            raise VirtualError("fracture window cannot capture both sides of the event")
        event_fraction = (center - pts[bounds[0]]) / (pts[bounds[1]] - pts[bounds[0]])
        tolerance = 1 / media["fps"] / 3
        if not .35 - tolerance <= event_fraction <= .65 + tolerance:
            raise VirtualError("event too near the edge for a tight fracture window")
        window("post", upper, n, pts[upper])
        if unclamped:
            window("unclamped", 0, n, center - 2)
    if not windows:
        raise VirtualError("no usable 3–5 second event window")
    return windows


def _event_clip(path, destination, candidate, media):
    """Compare independent trim and absolute-frame select encodes before publication."""
    start, end = candidate["start_frame"], candidate["end_frame"]
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        clip, reference = Path(tmp) / "trim.mp4", Path(tmp) / "select.mp4"
        base._checked(aligned.build_crop_command(path, clip, candidate))
        base._checked(replay.clip_reference_command(path, reference, start, end))
        sha = base.sha256_file(clip)
        decoded = aligned.probe_video(clip)
        if (sha != base.sha256_file(reference) or decoded["total_frames"] != end - start
                or base.sha256_file(path) != candidate["source_sha256"]
                or (decoded["width"], decoded["height"]) != (media["width"], media["height"])):
            raise VirtualError("event clip differs from absolute-frame replay")
        pts = media["timestamps"][start:end]
        if any(abs(actual - (expected - pts[0])) > 2e-6 for actual, expected in zip(decoded["timestamps"], pts)):
            raise VirtualError("event clip frame timestamps differ from source")
        os.link(clip, destination)
        return {"sha256": sha, "media": {k: decoded[k] for k in aligned.MEDIA_FIELDS},
                "frame_mapping": {"source_start_frame": start, "output_start_frame": 0, "anchors": []},
                "frame_preserving_replay": {"status": replay.VERIFIED, "source_sha256": candidate["source_sha256"],
                                            "roi_sha256": candidate["roi_sha256"], "output_sha256": sha,
                                            "proof_type": "independent_absolute_select_replay_of_trim_output"}}


def _is_allowed_virtual_output(output: Path, project_data: Path) -> bool:
    """Allow outputs under ``data/virtual/<dataset>/<stage>`` while protecting version inputs."""
    virtual_root = (project_data / "virtual").resolve()
    try:
        rel = output.relative_to(virtual_root)
    except ValueError:
        return False
    # Require at least <dataset>/<stage> so neither data/virtual nor data/virtual/<dataset>
    # (which holds labels.csv, manifest.json, videos/) can be overwritten.
    if len(rel.parts) < 2:
        return False
    if rel.parts[1] in ("videos", "labels.csv", "manifest.json"):
        return False
    return True


def _safe_output(root: Path, requested) -> Path:
    """Reject outputs that would overwrite inputs, source code, or the official batch."""
    candidate = Path(requested)
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.is_symlink():
        raise VirtualError("output directory must not be a symlink")
    output = candidate.resolve()
    official = (root / "data/sub_video").resolve()
    if output == official or official in output.parents:
        raise VirtualError("output must not be the official batch directory: " + str(official))
    project_data = (root / "data").resolve()
    if (output == project_data or project_data in output.parents) and not _is_allowed_virtual_output(output, project_data):
        raise VirtualError("virtual output must not be written under the project data directory")
    protected = [root / name for name in ("data/videos", "data/roi", "data/splits", "data/source",
        "data/annotation", "data/annotation-table-full.csv", "script", "docs", ".git")]
    protected += [p.resolve() for p in protected]
    if output == root or any(output == p or p in output.parents or output in p.parents for p in protected):
        raise VirtualError("virtual output overlaps protected inputs or source code")
    return output


def _reject_inside_videos_dir(output: Path, videos_dir: Path) -> None:
    """The scanned input directory must stay read-only, including its subtree."""
    if output == videos_dir or videos_dir in output.parents:
        raise VirtualError("output must not be inside the videos dir: " + str(videos_dir))


def summarize(manifest: dict) -> dict:
    candidates, sources = manifest["candidates"], manifest["sources"]
    return {"schema": SCHEMA, "input_mode": INPUT_MODE,
            "source_count": len(sources),
            "source_status": dict(Counter(s["status"] for s in sources)),
            "candidate_count": len(candidates),
            "candidate_status": dict(Counter(c["status"] for c in candidates)),
            "roles": dict(Counter(c["role"] for c in candidates)),
            "complete": manifest["complete"], "for_training": False, "published": False,
            "toolchain": _recorded_toolchain(manifest),
            "manual_review": "required_for_every_publishable_clip"}


def _identity(hashes: dict) -> dict:
    """The virtual batch identity: readable inputs plus the shared rule fingerprint.

    Same shape as the official batch identity, so one judge covers both:
    ``schema`` / ``input_mode`` / ``inputs`` / ``rules.digest`` decide equality and
    ``info`` is informative only. No source file is hashed here.
    """
    from script.subvideo_generation import rules

    return {"schema": SCHEMA, "input_mode": INPUT_MODE, "inputs": dict(hashes),
            "rules": rules.stored_rules(), "info": _info()}


def _info() -> dict:
    """Informative only: which checkout and toolchain produced the batch."""
    return {"code_version": _code_version(), "toolchain": _toolchain_info()}


def _code_version():
    """Short commit of this checkout, when git is reachable; ``None`` otherwise."""
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                cwd=str(Path(__file__).resolve().parents[2]),
                                capture_output=True, text=True, check=False)
    except (OSError, ValueError):
        return None
    revision = result.stdout.strip()
    return revision or None if result.returncode == 0 else None


def _degraded_toolchain() -> dict:
    return {"degraded": True, "equivalent_to_verified_toolchain": False,
            "ffmpeg": {}, "ffprobe": {}}


def _toolchain_status() -> dict:
    """Reuse the official reporter; never raise, never decide a batch identity."""
    from script.subvideo_generation._legacy.core import verification

    try:
        status = verification._toolchain()
    except (verification.ReplayUncertain, OSError):
        return _degraded_toolchain()
    if not isinstance(status, dict):
        return _degraded_toolchain()
    normalized = dict(status)
    normalized.setdefault("degraded", not bool(normalized.get("equivalent_to_verified_toolchain")))
    normalized.setdefault("equivalent_to_verified_toolchain", not bool(normalized["degraded"]))
    normalized.setdefault("ffmpeg", {})
    normalized.setdefault("ffprobe", {})
    return normalized


def _toolchain_info() -> dict:
    """Recorded in the identity's info block: context only, never a criterion."""
    return _toolchain_status()


def _recorded_toolchain(manifest: dict) -> dict:
    """The toolchain block as written into this batch, not as the host runs now."""
    identity = manifest.get("identity") or {}
    info = identity.get("info") or {}
    recorded = info.get("toolchain")
    return recorded if isinstance(recorded, dict) and recorded else _degraded_toolchain()


def _judge(identity: dict) -> dict:
    """The only fields that decide whether two virtual batches are the same batch."""
    rules = identity.get("rules") or {}
    return {"schema": identity.get("schema"), "input_mode": identity.get("input_mode"),
            "inputs": identity.get("inputs"), "rules_digest": rules.get("digest")}


def _has_rules(manifest: dict) -> bool:
    identity = manifest.get("identity") or {}
    return isinstance(identity.get("rules"), dict) and bool(identity["rules"].get("digest"))


def _check_identity(recorded: dict, expected: dict) -> None:
    have, want = _judge(recorded), _judge(expected)
    if have["rules_digest"] != want["rules_digest"]:
        raise VirtualError("rules digest differs: the window rules changed since this batch was written")
    if (have["schema"], have["input_mode"], have["inputs"]) != (want["schema"], want["input_mode"], want["inputs"]):
        raise VirtualError("input identity differs: the inputs, batch schema or input mode changed")


def _candidate_records(path: Path, source_sha256: str, windows: list[dict]) -> list[dict]:
    entries = []
    for window in windows:
        # Encode role without underscores so (source_id, role, sequence) maps injectively to candidate_id/filename.
        role_slug = window["role"].replace("_", "-")
        name = f"{path.stem}_{role_slug}_{window['sequence']:02d}.mp4"
        entries.append({"candidate_id": f"{path.stem}_{role_slug}_{window['sequence']:02d}",
                        "filename": name, "output_path": "videos/" + name,
                        "source_video_id": path.stem, "role": window["role"],
                        "sequence": window["sequence"],
                        "start_frame": window["start_frame"], "end_frame": window["end_frame"],
                        "start_seconds": window["start_seconds"], "end_seconds": window["end_seconds"],
                        "source_sha256": source_sha256, "status": "planned"})
    return entries


def _plan_source(path: Path, source_sha256: str, row=None) -> tuple[dict, list[dict]]:
    """Probe one source and let the single policy point plan its windows."""
    media = aligned.probe_video(path)
    if row is not None:
        entries = _candidate_records(path, source_sha256, plan_event_windows(media, row))
        for candidate in entries:
            candidate.update(source_type="virtual", window_role=candidate["role"], roi_sha256=source_sha256)
        return media, entries
    windows = plan_virtual_windows(media)
    return media, _candidate_records(path, source_sha256, windows)


def _encode(output: Path, source: dict, entries: list[dict], media: dict, path: Path, save, *,
            plan_only: bool) -> None:
    """Encode this source's unfinished windows, then publish its real status."""
    for candidate in entries:
        if plan_only or candidate["status"] == "cropped":
            continue
        destination = output / candidate["output_path"]
        try:
            if candidate.get("source_type") == "virtual":
                result = _event_clip(path, destination, candidate, media)
                candidate["output"] = result
            else:
                result = base.crop_video(path, destination,
                                         dict(candidate, roi_sha256=candidate["source_sha256"]), media)
            if not destination.is_file() or destination.is_symlink():
                # Defence in depth: never record "cropped" for a clip that is not on disk.
                raise VirtualError("encoded clip is missing or unsafe: " + candidate["candidate_id"])
            candidate.update(status="cropped", output_sha256=result["sha256"],
                             output_frames=result["media"]["total_frames"])
            candidate.pop("reason", None)
        except SOURCE_ERRORS as exc:
            candidate.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        else:
            save()
    failures = [candidate for candidate in entries if candidate["status"] == "failed"]
    if failures:
        source.update(status="failed",
                      reason="; ".join(f"{c['candidate_id']}: {c.get('reason', c['status'])}"
                                       for c in failures))
    elif entries and all(candidate["status"] == "cropped" for candidate in entries):
        source["status"] = "cropped"
        source.pop("reason", None)
    else:
        # Only plan_only may leave a window unencoded. Reaching here without any
        # window at all is a bug: a source must never be published as "planned"
        # with a made-up reason.
        if not entries:
            raise VirtualError("source planned no windows: " + source["video_id"])
        if not plan_only:
            raise VirtualError("windows left unencoded outside plan_only: " + source["video_id"])
        source.update(status="planned", reason="plan_only: windows planned, no clip encoded")
    save()


def _validate_existing(output: Path, manifest: dict) -> None:
    """Reject a batch whose finished clips are not the recorded ones.

    Unfinished candidates are allowed: ``--resume`` exists to complete them.
    """
    if manifest.get("schema") != SCHEMA or manifest.get("input_mode") != INPUT_MODE:
        raise VirtualError("virtual resume batch schema or input mode differs")
    videos_dir = output / "videos"
    if videos_dir.is_symlink() or not videos_dir.is_dir():
        raise VirtualError("virtual output videos directory is missing or unsafe")
    recorded = set()
    for candidate in manifest["candidates"]:
        if candidate.get("status") != "cropped":
            continue
        path = output / candidate["output_path"]
        if path.is_symlink() or not path.is_file():
            raise VirtualError("virtual resume clip missing: " + candidate["candidate_id"])
        if base.sha256_file(path) != candidate.get("output_sha256"):
            raise VirtualError("virtual resume clip bytes changed: " + candidate["candidate_id"])
        recorded.add(candidate["output_path"])
    on_disk = {str(path.relative_to(output)) for path in videos_dir.iterdir()}
    if on_disk != recorded:
        raise VirtualError("virtual resume output holds missing or unrecorded files")


def _complete(manifest: dict, expected_source_ids: set[str] | None = None) -> bool:
    source_ids = {source["video_id"] for source in manifest["sources"]}
    if expected_source_ids is not None and source_ids != set(expected_source_ids):
        return False
    return (bool(manifest["sources"])
            and all(source["status"] == "cropped" for source in manifest["sources"])
            and all(candidate["status"] == "cropped" for candidate in manifest["candidates"]))


def run(project_root, videos_dir, output_dir, *, plan_only: bool = False, resume: bool = False, mode="window") -> dict:
    """Build (or resume) one unpublished videos-directory batch.

    The batch identity is the readable input bytes plus the shared rule fingerprint:
    a changed window policy or changed input bytes makes it differ, while a moved
    module or a different checkout does not. A source that becomes readable (or
    whose bytes change) therefore means "rebuild in a new output directory".
    """
    root = Path(project_root).resolve()
    output = _safe_output(root, output_dir)
    inputs = Path(videos_dir).resolve()
    videos = scan_videos_dir(inputs)
    _reject_inside_videos_dir(output, inputs)
    if mode not in ("window", "event-anchor"):
        raise VirtualError("unknown virtual generation mode")
    rows = {}
    dataset = inputs.parent
    if mode == "event-anchor":
        if (Path(videos_dir).absolute() != inputs or (root / output_dir).absolute() != output
                or inputs != root / "data/virtual" / dataset.name / "videos" or output != dataset / "sub_video"
                or not all(re.fullmatch(r"veval_[A-Za-z0-9_-]+", path.stem) for path in videos)):
            raise VirtualError("event-anchor requires data/virtual/<version>/videos/veval_*.mp4 and sibling sub_video")
        checked = check_dataset(dataset)
        if not checked["ok"] or checked["dataset_id"] != dataset.name:
            raise VirtualError(f"virtual dataset identity or contract mismatch: {checked['errors']}")
        dataset_sha = base.sha256_file(dataset / "manifest.json")
        package = base._load(dataset / "manifest.json")
        with (dataset / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["id"]: row for row in csv.DictReader(stream)}
    with base._run_lock(output):
        nonempty = output.exists() and any(output.iterdir())
        manifest_path = output / "manifest.json"
        existing = base._load(manifest_path) if nonempty and manifest_path.is_file() else None
        # A virtual batch written before the rule registry cannot prove its rules.
        # Decide that before hashing or probing anything, so an old batch never
        # fails for a reason that belongs to the rebuild it needs anyway.
        if resume and existing is not None and not _has_rules(existing):
            raise VirtualError("legacy batch has no rules digest: rebuild it into a new output directory")
        hashes, hash_errors = {}, {}
        for path in videos:
            # One unreadable file must not take the batch down with it.
            try:
                hashes[path.name] = base.sha256_file(path)
            except SOURCE_ERRORS as exc:
                hash_errors[path.name] = f"{type(exc).__name__}: {exc}"
        if rows:
            expected = {Path(v["video_path"]).name: v["sha256"].lower() for v in package["videos"]}
            if (hashes != expected or base.sha256_file(dataset / "labels.csv") != package["labels"]["sha256"].lower()
                    or base.sha256_file(dataset / "manifest.json") != dataset_sha):
                raise VirtualError("event-anchor package bytes changed")
        identity = _identity(hashes)
        if rows:
            identity["inputs"].update(mode="event-anchor", event_policy_version=EVENT_POLICY_VERSION, dataset_manifest_sha256=dataset_sha)
        if nonempty:
            if not resume:
                raise VirtualError("nonempty output exists; choose an empty directory or explicit --resume")
            if existing is None:
                raise VirtualError("virtual resume requires an existing manifest.json")
            _check_identity(existing.get("identity") or {}, identity)
            _validate_existing(output, existing)
            manifest = existing
            resuming = True
        else:
            if resume:
                raise VirtualError("cannot resume a missing or empty virtual output")
            output.mkdir(parents=True, exist_ok=True)
            (output / "videos").mkdir(exist_ok=True)
            manifest = {"schema": SCHEMA, "input_mode": INPUT_MODE, "for_training": False,
                        "published": False, "identity": identity, "sources": [],
                        "candidates": [], "complete": False, "plan_only": bool(plan_only)}
            if rows:
                manifest.update(source_type="virtual", dataset_manifest_sha256=dataset_sha, mode=mode)
            resuming = False

        def save():
            base._atomic_json(output / "manifest.json", manifest)
            base._atomic_json(output / "summary.json", summarize(manifest))

        expected_source_ids = {path.stem for path in videos}
        resumed_ids = {source["video_id"] for source in manifest["sources"]}
        if not resumed_ids.issubset(expected_source_ids) or len(resumed_ids) != len(manifest["sources"]):
            raise VirtualError("unexpected source in virtual resume checkpoint")
        save()
        if resuming:
            for source in manifest["sources"]:
                entries = [c for c in manifest["candidates"]
                           if c["source_video_id"] == source["video_id"]]
                path = inputs / (source["video_id"] + ".mp4") if rows else Path(source["source_path"])
                try:
                    if not entries:
                        source_sha256 = hashes.get(path.name)
                        if source_sha256 is None:
                            raise VirtualError("source is still unreadable: " + path.name)
                        source["source_sha256"] = source_sha256
                        media, entries = _plan_source(path, source_sha256, rows.get(path.stem))
                        manifest["candidates"].extend(entries)
                    elif all(c["status"] == "cropped" for c in entries):
                        source["status"] = "cropped"
                        source.pop("reason", None)
                        continue
                    else:
                        media = aligned.probe_video(path)
                except SOURCE_ERRORS as exc:
                    source.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                    save()
                    continue
                source.update(total_frames=media["total_frames"], fps=media["fps"],
                              duration=media["duration"])
                _encode(output, source, entries, media, path, save, plan_only=plan_only)
        # An interrupted batch (in either window or event-anchor mode) may have checkpointed only a prefix of sources.
        for path in videos:
            if path.stem in resumed_ids:
                continue
            source = {"video_id": path.stem, "source_path": str(path), "status": "planned"}
            if rows:
                relative = path.relative_to(root).as_posix()
                source.update(source_type="virtual", source_path=relative, roi_path=relative,
                              roi_sha256=hashes[path.name], frame_preserving_replay={
                                  "status": replay.VERIFIED, "proof_type": "identical_source_file",
                                  "mapping": "source_frame_i_to_ROI_frame_i_by_verified_frame_preserving_pipeline"})
            manifest["sources"].append(source)
            if path.name in hash_errors:
                source.update(status="failed", reason=hash_errors[path.name])
                save()
                continue
            source["source_sha256"] = hashes[path.name]
            try:
                media, entries = _plan_source(path, hashes[path.name], rows.get(path.stem))
            except SOURCE_ERRORS as exc:
                source.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                save()
                continue
            source.update(total_frames=media["total_frames"], fps=media["fps"],
                          duration=media["duration"])
            manifest["candidates"].extend(entries)
            _encode(output, source, entries, media, path, save, plan_only=plan_only)
        manifest["complete"] = _complete(manifest, expected_source_ids)
        # Report what this run asked for: only --plan-only makes a batch plan-only.
        manifest["plan_only"] = bool(plan_only)
        save()
        return manifest


if __name__ == "__main__":
    from script.subvideo_generation.generate import main
    raise SystemExit(main(require_videos_dir=True))
