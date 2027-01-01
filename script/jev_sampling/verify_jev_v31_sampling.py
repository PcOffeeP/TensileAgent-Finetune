"""Verify the nine causal schedules against the approved input preflight.

Read only. Run with Python 3.11+ and ffprobe. No torch, model or GPU is used.
The reference ceases to apply when the timeline, development split, ROI PTS,
sampling policy, or the 0.5-second observation clock changes.
"""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

DEFAULT = Path(__file__).with_name("TA-V31-9_M0-M8_实验配置与预检_20270101.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.repo.resolve(strict=True)
    sys.path.insert(0, str(root))
    from script.data_split.exclusions import assert_training_ids_allowed, load_dev_exclusions
    from script.streaming_data.anchors import reference_event, replay_anchors
    from script.streaming_data.sampler import StreamingFrameBuffer

    conf = json.loads(args.manifest.read_bytes())
    require(conf["protocol"] == "TA-V31-9-M0-M8-20270101", "wrong protocol")
    tl = (root / "data/streaming-timeline/dev-timeline-v2.json").read_bytes()
    require(sha256(tl).hexdigest() == conf["timeline_sha256"], "timeline mismatch")
    entries = json.loads(tl)["sources"]
    sources = {e["source_id"]: e for e in entries}
    require(len(sources) == len(entries) == conf["dev_source_count"] == 87, "unexpected source set")
    exclusions = load_dev_exclusions()
    val = {}
    for fold in range(3):
        split = root / f"data/splits/three-fold/fold_{fold}_val.json"
        ids = set(json.loads(split.read_bytes())["video_ids"]) & sources.keys()
        require(len(ids) == 29 and not (ids & val.keys()), f"bad fold {fold}")
        val.update(dict.fromkeys(ids, fold))
    require(val.keys() == sources.keys(), "incomplete validation split")
    configs = conf["configs"]
    require([c["id"] for c in configs] == [f"M{j}" for j in range(9)], "unexpected matrix")
    step = conf["constraints"]["step_s"]
    require(step == 0.5 and conf["constraints"]["frame_budget"] == 16, "unexpected clock or budget")
    digests = [sha256() for _ in configs]
    fold_ticks, phase, coverage = Counter(), Counter(), Counter()
    distinct = 0
    for sid, entry in sorted(sources.items()):
        require(re.fullmatch("video_[0-9]+", sid), "invalid source ID")
        assert_training_ids_allowed(sid)
        require(not exclusions.is_excluded(source_id=sid, candidate_id=None), "excluded source")
        f = val[sid]
        require(entry["fold_assignment"][f"fold_{f}"] == "val", "source fold mismatch")
        file = root / "data/roi/videos" / (sid + ".mp4")
        require(file.is_file() and not file.is_symlink(), f"bad ROI {sid}")
        raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "json", str(file)])
        pts = sorted(float(x["pts_time"]) for x in json.loads(raw)["packets"])
        require(len(set(pts)) == len(pts) == entry["total_frames"], f"bad PTS {sid}")
        buf, next_index, seen = StreamingFrameBuffer(), 0, False
        for anchor in replay_anchors(pts, entry["duration_sec"], step):
            t, end = anchor["t_end"], anchor["end_frame"]
            require(end == bisect_right(pts, t) - 1 and pts[end] <= t, "noncausal cutoff")
            while next_index <= end:
                buf.push(pts[next_index], next_index)
                next_index += 1
            ref = reference_event(entry, pts, end)
            first = ref["exact"] and not seen and ref["state"] == "发生断裂"
            inputs = set()
            for j, c in enumerate(configs):
                k, window = c["recent_k"], c["recent_window_sec"]
                require(c["history_k"] + k == 16 and k % 2 == 0, "bad frame budget")
                frames = buf.sample(recent_k=k, recent_window_sec=window)
                idx = tuple(i for _, i in frames)
                us = tuple(round(u * 1e6) for u, _ in frames)
                require(len(idx) == 16 and tuple(sorted(set(idx))) == idx and idx[-1] == end,
                        f"bad sample: {sid} / {t} / M{j}")
                inputs.add((idx, us))
                line = json.dumps([f, sid, t, idx, us], separators=(",", ":")) + "\n"
                digests[j].update(line.encode())
                if first:
                    n = sum(u >= ref["first_separated"] for u, _ in frames)
                    for minimum in (2, 3):
                        coverage[j, minimum] += int(n >= minimum)
            distinct += len(inputs)
            fold_ticks[f] += 1
            seen |= first

        if entry["t_frac_post"] is None:
            continue
        tf = entry["t_frac_post"]
        observations, transitions = [], []
        for offset in (0.0, 0.25):
            start = max(0.6, pts[1]) + offset
            ok = pair = False
            for tick in range(1 + int(entry["duration_sec"] / step)):
                t = round(start + step * tick, 9)
                if not tf - 1.0 <= t <= min(entry["duration_sec"], tf + 1.5):
                    continue
                phase["local", offset] += 1
                if ok or t < tf or t - tf > 0.5 + 1e-9:
                    continue
                now = reference_event(entry, pts, bisect_right(pts, t) - 1)
                if now["state"] == "发生断裂":
                    ok = True
                    if tick:
                        i = bisect_right(pts, round(t - step, 9)) - 1
                        pair = reference_event(entry, pts, i)["state"] == "未断裂"
            observations.append(ok)
            transitions.append(pair)
        phase["common_detection"] += int(all(observations))
        phase["common_transition"] += int(all(transitions))

    for f in range(3):
        require(fold_ticks[f] == conf["checks_by_fold"][str(f)]["ticks"], f"fold {f} tick count")
    for j, c in enumerate(configs):
        require(digests[j].hexdigest() == c["sampling_plan_sha256"], f"M{j} checksum mismatch")
        for minimum in (2, 3):
            require(coverage[j, minimum] == c[f"first_ge{minimum}"], f"M{j} coverage mismatch")
    require(distinct == conf["sampling_only_unique_at_fixed_source_tick"], "input count mismatch")
    require([phase["local", 0.0], phase["local", 0.25], phase["common_detection"],
             phase["common_transition"]] == [306, 301, 61, 60], "P2 mismatch")
    print(json.dumps(dict(status="sampling_preflight_OK", sources=len(sources),
        ticks_by_fold=dict(fold_ticks), matched_schedules=len(configs), distinct_inputs=distinct,
        phase_local_ticks=[phase["local", k] for k in (0.0, 0.25)],
        phase_common_detection=phase["common_detection"],
        phase_common_transition=phase["common_transition"]), indent=2))


if __name__ == "__main__":
    main()
