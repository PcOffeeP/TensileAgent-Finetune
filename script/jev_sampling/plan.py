"""Generate closed, ordered source plans independently of model predictions."""
from bisect import bisect_right
from hashlib import sha256
import hashlib
import json
from pathlib import Path
import subprocess

from script.data_split.exclusions import load_dev_exclusions
from script.streaming_data.anchors import reference_event, replay_anchors
from script.streaming_data.derive_labels import derive_streaming_target
from script.streaming_data.sampler import StreamingFrameBuffer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "TA-V31-9_M0-M8_实验配置与预检_20270101.json"
GPFS = Path("/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace")
OUTPUTS = GPFS / "outputs"
ROI = GPFS / "data/roi/videos"
IN, BR, UN = "未断裂", "发生断裂", "无法判断"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    check(path.is_file() and not path.is_symlink(), f"missing or symlink {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def compact(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(data):
    return sha256(compact(data).encode()).hexdigest()


check(digest(MANIFEST) == "132ac2bee79022e84a583b63cc7cc8c11927dcc6f08fb6cd7c04a2997911c68c", "protocol")
CONF = load(MANIFEST)
CONFIGS = {c["id"]: c for c in CONF["configs"]}
P2 = CONF["diagnostics"]["P2"]["settings"]
CLOCKS = CONF["diagnostics"]["P1"]["encoded_times"]
OUT = OUTPUTS / CONF["protocol"]


def sources():
    path = ROOT / "data/streaming-timeline/dev-timeline-v2.json"
    check(digest(path) == CONF["timeline_sha256"], "timeline")
    entries = {e["source_id"]: e for e in load(path)["sources"]}
    check(digest(HERE / "roi.json") == "8a5a0e9e9d1dbe5ba47723830017db4e1294c13e6e1a0c4956f6d229856e05d3", "ROI lock")
    check(len(entries) == 87 and entries.keys() == load(HERE / "roi.json").keys(), "whitelist")
    exclusions = load_dev_exclusions()
    exclusions.assert_no_excluded(entries, context="TA-V31")
    val = {}
    for f in range(3):
        for role, size in (("val", 29), ("train", 58)):
            path = ROOT / f"data/splits/three-fold/fold_{f}_{role}.json"
            ids = set(load(path)["video_ids"]) - exclusions.excluded_source_ids
            assigned = {s for s, e in entries.items() if e["fold_assignment"][f"fold_{f}"] == role}
            check(ids == assigned and len(ids) == size, f"split {f} {role}")
            if role == "val":
                check(not val.keys() & ids, "duplicate source")
                val.update(dict.fromkeys(ids, f))
    check(val.keys() == entries.keys(), "OOF")
    return {s: (val[s], entries[s]) for s in sorted(val)}


def probe(s, entry):
    file = ROI / f"{s}.mp4"
    check(digest(file) == load(HERE / "roi.json")[s], f"ROI SHA {s}")
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "3", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time:stream=width,height", "-of", "json", str(file)]))
    pts = [float(frame["best_effort_timestamp_time"]) for frame in meta["frames"]]
    check(len(pts) == entry["total_frames"] and pts == sorted(set(pts)), f"PTS {s}")
    return dict(pts=pts, **meta["streams"][0])


def encoded(ts, clock):
    if clock == "real":
        return ts
    if clock == "shift_plus_60s":
        return [v + 60 for v in ts]
    if clock == "equally_spaced_keep_endpoints":
        return [ts[0]] + [ts[0] + i * (ts[-1] - ts[0]) / 15 for i in range(1, 15)] + [ts[-1]]
    check(clock == "synthetic_24fps", "unregistered clock")
    return [i / 24 for i in range(16)]


def p1_ticks(anchors):
    intact = [t for t, _, r in anchors if r["state"] == IN]
    post = [t for t, _, r in anchors if r["state"] == BR]
    return set(post[:1] + ([intact[0], intact[len(intact)//2], intact[-1]] if intact else []))


def anchors(entry, pts, phase):
    tf = entry["t_frac_post"]
    for a in replay_anchors(pts, entry["duration_sec"], 0.5):
        t = round(a["t_end"] + phase, 9)
        if phase and (tf is None or t > entry["duration_sec"] or not tf - 1 <= t <= tf + 1.5):
            continue
        end = bisect_right(pts, t) - 1
        yield t, end, reference_event(entry, pts, end)


def plan(fold, entry, pts):
    for phase in (0.0, 0.25):
        ticks = list(anchors(entry, pts, phase))
        diag = p1_ticks(ticks) if not phase else set()
        buf, i = StreamingFrameBuffer(), 0
        for t, end, ref in ticks:
            while i <= end:
                buf.push(pts[i], i)
                i += 1
            uniform = buf.sample(recent_k=0)
            for name in (P2 if phase else CONFIGS):
                c = CONFIGS[name]
                k, window = c["recent_k"], c["recent_window_sec"]
                frames = buf.sample(recent_k=k, recent_window_sec=window)
                idx = [j for _, j in frames]
                ts = [u for u, _ in frames]
                check(len(idx) == 16 and sorted(set(idx)) == idx and idx[-1] == end
                      and ts[-1] <= t and ts == [pts[j] for j in idx], "noncausal or wrong budget")
                target = derive_streaming_target(entry, t, ts)
                is_diag = name == "M0" and t in diag
                history_n = sum(u < ts[-1]-window-1e-9 for u in ts) if k else len(ts)
                for clock in (CLOCKS if is_diag else ["real"]):
                    yield dict(fold=fold, source_id=entry["source_id"], config=name, phase=phase,
                               step=0.5, recent_k=k, history_k=16-k, recent_window_sec=window,
                               history_n=history_n, global_equivalent=frames == uniform,
                               t_end=t, end_frame=end, frame_indices=idx, frame_timestamps=ts,
                               clock=clock, encoded=encoded(ts, clock), p1=is_diag,
                               reference=ref, targets=target)


def signature(row):
    # Scope is a single in-memory model, processor and source. Never shared across runs.
    return (row["fold"], row["source_id"], row["phase"], row["t_end"], row["clock"],
            tuple(row["frame_indices"]), tuple(row["frame_timestamps"]), tuple(row["encoded"]))


def main_tick(r):
    return r["clock"] == "real" and r["phase"] == 0


def local_tick(r, tf):
    return tf is not None and r["config"] in P2 and r["clock"] == "real" and tf-1 <= r["t_end"] <= tf+1.5


def opportunity(seq, tf):
    for i, r in enumerate(seq):
        if 0 <= r["t_end"]-tf <= 0.5+1e-9 and r["reference"]["state"] == BR:
            return i, bool(i and seq[i-1]["reference"]["state"] == IN)
    return None, False
