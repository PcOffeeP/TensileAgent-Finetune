"""Lock provenance, recompute the sampling digests and check against archived rows."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import subprocess
import sys

from .plan import (BR, CONFIGS, CONF, GPFS, HERE, MANIFEST, OUTPUTS, ROOT, check, compact, digest,
                   identity, load, local_tick, main_tick, opportunity, plan, probe, signature, sources)

BASE = GPFS / "models/Qwen3-VL-8B-Instruct"


def artifact(f):
    return OUTPUTS / f"jev-fold{f}-r4-real-v3.1-va-pos2.0"


def archived(f):
    path = OUTPUTS / (artifact(f).name + "-replay/scored.jsonl")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    by_key = {(r["source_id"], r["t_end"]): r for r in rows}
    check(len(by_key) == len(rows) == CONF["checks_by_fold"][str(f)]["ticks"], "archive count")
    return by_key


def assets(entries):
    check(digest(HERE / "model.sha256") == "b445aa277d46b4ccd40ed6d04269e9d8cf18fc6563393f167556d1b9397a584c",
          "base lock")
    pinned = {name: h for h, name in (line.split() for line in (HERE / "model.sha256").read_text().splitlines())}
    check({str(p.relative_to(GPFS)) for p in BASE.iterdir() if not p.name.startswith(".")} ==
          {p for p in pinned if p.startswith("models/")}, "base files")
    for cp in CONF["checkpoints"]:
        f = cp["fold"]
        pinned.update({"outputs/"+k: v for k, v in cp["paths_sha256"].items()})
        file = artifact(f) / "train_meta.json"
        check(digest(file) == pinned[str(file.relative_to(GPFS))], "train meta")
        meta = load(file)
        check(meta["fold"] == f and meta["best_epoch"] == cp["epoch"]
              and meta["git_commit"] == cp["training_commit"] and meta["model_path"] == str(BASE)
              and meta["hyperparams"]["video_anomaly_pos_weight"] == 2.0, "checkpoint")
        for role in ("train", "val"):
            info = meta[role+"_jsonl"]
            path = OUTPUTS / f"phase2-dataset-fold{f}-r4-intact-s8c20-reviewed-delam-neg/{role}_reviewed.jsonl"
            check(str(path) == info["path"] and digest(path) == info["sha256"], f"{f} {role}")
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            ids = {s for s, (fold, _) in entries.items() if (fold == f) == (role == "val")}
            check(len(rows) == info["n"] and {r["source_id"] for r in rows} == ids
                  and all(r["fold"] == f"fold_{f}" for r in rows), "training membership")
            pinned[str(path.relative_to(GPFS))] = info["sha256"]
    for file, h in pinned.items():
        check(digest(GPFS / file) == h, "asset drift "+file)
    return pinned


def audit_plans(entries, videos):
    hashes = {name: sha256() for name in CONFIGS}
    counts, coverage, changed = Counter(), Counter(), Counter()
    phases, eligible, paired = Counter(), defaultdict(set), defaultdict(set)
    archive = [archived(f) for f in range(3)]
    distinct, selected, expected, total = 0, [], {}, 0
    for s, (f, e) in entries.items():
        rows = list(plan(f, e, videos[s]["pts"]))
        expected[s] = identity(rows)
        main = [r for r in rows if main_tick(r)]
        total += len(rows)
        distinct += len({signature(r) for r in main})
        tf = e["t_frac_post"]
        seen = set()
        for r in main:
            name, t = r["config"], r["t_end"]
            line = [f, s, t, r["frame_indices"], [round(v*1e6) for v in r["frame_timestamps"]]]
            hashes[name].update((compact(line)+"\n").encode())
            counts[f, name] += 1
            if tf is not None and name not in seen and r["reference"]["state"] == BR:
                seen.add(name)
                n = sum(v >= tf for v in r["frame_timestamps"])
                for m in (2, 3):
                    coverage[name, m] += int(n >= m)
            if name != "M0":
                continue
            old = archive[f].pop((s, t))
            check(all(r[k] == old[k] for k in ("fold", "step", "end_frame", "frame_indices",
                                                 "frame_timestamps", "recent_k")), f"old input {s} {t}")
            if r["reference"] != old["reference"]:
                check(dict(old["reference"], delamination=0) == r["reference"]
                      and old["reference"]["delamination"] is None and f == 0, "reference drift")
                changed[f] += 1
            if r["p1"]:
                selected.append([f, s, t, r["reference"]["state"]])
        for p in (0.0, 0.25):
            seq = [r for r in rows if r["config"] == "M0" and r["phase"] == p and local_tick(r, tf)]
            phases[p] += len(seq)
            i, pair = opportunity(seq, tf)
            if i is not None:
                eligible[p].add(s)
            if pair:
                paired[p].add(s)
    for f in range(3):
        key = CONF["checks_by_fold"][str(f)]
        check(not archive[f] and changed[f] == key["reference_updated"], f"archive {f}")
        check(all(counts[f, name] == key["ticks"] for name in CONFIGS), "fold size")
    for name, c in CONFIGS.items():
        check(hashes[name].hexdigest() == c["sampling_plan_sha256"], f"sampling {name}")
        check(all(coverage[name, m] == c[f"first_ge{m}"] for m in (2, 3)), "coverage")
    check(distinct == CONF["sampling_only_unique_at_fixed_source_tick"], "distinct")
    phase = [phases[0], phases[0.25], len(eligible[0] & eligible[0.25]), len(paired[0] & paired[0.25])]
    check(phase == [306, 301, 61, 60], "phase denominators")
    check(sum(counts.values()) == CONF["nominal_inputs"] and total == 130905+301*4+len(selected)*3, "rows")
    return dict(plan_sha256=expected, p1=selected, phase=phase, distinct=distinct, total=total,
                references_updated=[changed[f] for f in range(3)])


EXPERIMENT_FILES = {f"script/jev_sampling/{name}" for name in (
    "audit.py", "metrics.py", "plan.py", "replay.py", "score.py", "verify_jev_v31_sampling.py",
    "protocol.md", "model.sha256", "roi.json", "runtime.json", MANIFEST.name)}


RUNTIME_LOCK_SHA256 = "df2a2a639a9e066f08834f9b9183621fb7dfbf72aaf31637151098192d2ff6d6"


def deployment(root, runtime, *, expected_lock_sha256: str = RUNTIME_LOCK_SHA256):
    # Metadata enumeration only. Never hash unlisted media, even when accidentally deployed.
    path = root/"script/jev_sampling/runtime.json"
    for p in root.rglob("*"):
        check(not p.is_symlink(), f"unexpected symlink {p}")
    check(digest(path) == expected_lock_sha256, "runtime lock")
    lock = load(path)
    expected = EXPERIMENT_FILES | lock["dependencies"].keys()
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if not p.is_dir()}
    check(actual == expected, f"deployment file set {actual ^ expected}")
    check(runtime == lock["runtime"], "runtime drift")
    hashes = {k: digest(root/k) for k in sorted(expected)}
    for name, h in lock["dependencies"].items():
        check(hashes[name] == h, f"dependency drift {name}")
    return hashes


def audit():
    runtime = dict(python=sys.version, packages={k: version(k) for k in
                   ("numpy", "torch", "transformers", "peft", "safetensors", "Pillow", "torchvision", "tokenizers")},
                   ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                   ffprobe=subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[0],
                   gpu=subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid,name,driver_version",
                                                "--format=csv,noheader"], text=True).strip())
    hashes = deployment(ROOT, runtime)
    import torch
    import numpy as np
    from script.jev_cls.schema import HEAD_SPECS
    entries = sources()
    print("Checking assets", flush=True)
    pinned = assets(entries)
    calibration = []
    for f in range(3):
        ckpt = torch.load(artifact(f)/"jev_heads.pt", map_location="cpu", weights_only=True)
        temps = ckpt["temperatures"]
        check(ckpt["aux_thresholds"] == dict.fromkeys(HEAD_SPECS["aux"]["labels"], 0.5)
              and temps.keys() == HEAD_SPECS.keys() and all(np.all(np.isfinite(t)) and np.all(np.asarray(t) > 0)
              for t in temps.values()), "calibration")
        check(ckpt["adapter_sha256"] == pinned[str((artifact(f)/"adapter/adapter_model.safetensors").relative_to(GPFS))],
              "adapter pair")
        calibration.append(dict(temps=temps, thresholds=ckpt["aux_thresholds"]))
    print("Checking ROI and decoded timestamps", flush=True)
    videos = {s: probe(s, e) for s, (_, e) in entries.items()}
    print("Checking plans", flush=True)
    preflight = audit_plans(entries, videos)
    run = dict(protocol=CONF["protocol"], base_commit="4abcabf330eb42e81131e40d9ac52ea6ed3c69db",
               code_and_data=hashes,
               assets=pinned, calibration=calibration, video_meta_sha256=identity(videos), runtime=runtime, **preflight)
    print("Audited", identity(run), "P1", len(run["p1"]), "rows", run["total"], flush=True)
    return run, videos
