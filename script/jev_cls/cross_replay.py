"""TA-36 out-of-fold replay. Share one output directory across folds of each train ID."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from script.checks.output_guard import assert_safe_output_path
from script.data_split.exclusions import assert_training_ids_allowed, load_dev_exclusions
from script.jev_sampling.metrics import aggregate, endpoint, holm, mcnemar, paired, phase_tables, source_metrics
from script.jev_sampling.plan import CONFIGS, ROOT, check, digest, identity, load
from script.jev_sampling.replay import decode_rgb, predict, publish, read_source, seal
from script.jev_sampling.score import csv_file, group_results
from script.streaming_data.anchors import reference_event, replay_anchors
from script.streaming_data.derive_labels import derive_streaming_target
from script.streaming_data.generate import _entries
from script.streaming_data.sampler import StreamingFrameBuffer


def parse_configs(text):
    configs = {}
    for item in text.split(","):
        name, k, window = item.strip().split(":")
        k, window = int(k), float(window)
        check(name and name not in configs and 0 <= k < 16 and isfinite(window) and window >= 0, "bad config")
        configs[name] = dict(recent_k=k, recent_window_sec=window)
    return dict(sorted(configs.items()))


def dev_sources(timeline, fold=None, selected=None):
    exclusions = load_dev_exclusions()
    splits = ROOT / "data/splits/three-fold"
    test = set(load(splits / "test.json")["video_ids"])
    ids = [e["source_id"] for e in load(timeline)["sources"]] + list(selected or [])
    assert_training_ids_allowed(*ids)
    exclusions.assert_no_excluded(({"source_id": sid} for sid in ids), context="cross replay")
    check(test.isdisjoint(ids), "frozen test source")
    sources = {}
    for f in range(3) if fold is None else [fold]:
        allowed = set(load(splits / f"fold_{f}_val.json")["video_ids"]) - exclusions.excluded_source_ids
        wanted = set(selected) if selected else allowed
        check(wanted <= allowed and sources.keys().isdisjoint(wanted), "not a held-out development source")
        for entry, role, media, _ in _entries(timeline, f, wanted):
            check(role == "val", "training source")
            sources[entry["source_id"]] = (f, entry, media)
    return sources


def p2_window(tf, duration, step):
    return tf - max(1., step) - 1e-9, min(duration, tf + 1.5 + 1e-9)


def plan(fold, entry, pts, configs, *, step=.5, phase_offset=.25, label_window_sec=None):
    tf, duration = entry["t_frac_post"], entry["duration_sec"]
    check(isfinite(phase_offset) and 0 < phase_offset < step, "require 0 < phase offset < step")
    for phase in (0., phase_offset):
        if phase and tf is None:
            continue
        lo, hi = p2_window(tf, duration, step) if phase else (None, None)
        buf, pos = StreamingFrameBuffer(), 0
        for point in replay_anchors(pts, duration, step):
            t = round(point["t_end"] + phase, 9)
            if phase and not lo <= t <= hi:
                continue
            end = bisect_right(pts, t) - 1
            while pos <= end:
                buf.push(pts[pos], pos)
                pos += 1
            ref = reference_event(entry, pts, end)
            uniform = buf.sample(recent_k=0)
            for name, cfg in configs.items():
                frames = buf.sample(**cfg)
                times = [u for u, _ in frames]
                cutoff = times[-1] - cfg["recent_window_sec"] - 1e-9
                history = sum(u < cutoff for u in times) if cfg["recent_k"] else len(times)
                row = dict(fold=fold, source_id=entry["source_id"], config=name, **cfg, step=step,
                           phase=phase, t_end=t, end_frame=end, reference=ref, history_n=history,
                           global_equivalent=frames == uniform, frame_indices=[i for _, i in frames],
                           frame_timestamps=times, encoded=times, clock="real", p1=False)
                if label_window_sec is not None:
                    row.update(label_window_sec=label_window_sec, targets=derive_streaming_target(
                        entry, t, times, label_window_sec=label_window_sec))
                yield row


def load_checkpoint(root):
    import torch
    from transformers import AutoProcessor
    from .model import Qwen3VLMultiHeadJev

    cfg = torch.load(root / "jev_heads.pt", map_location="cpu", weights_only=True)["config"]["pretrained"]
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(**cfg)
    model.load_jev_heads(root)
    processor = AutoProcessor.from_pretrained(cfg["model_path"], local_files_only=True)
    return model.eval().requires_grad_(False), processor


def infer(args):
    check(args.train_id and args.train_id != "M0_manual" and "=" not in args.train_id, "invalid train ID")
    check(isfinite(args.step) and args.step >= .001 and 0 < args.phase_offset < args.step, "invalid cadence or phase")
    window = args.label_window_sec
    check(window is None or (isfinite(window) and window >= 0), "invalid label window")
    sources = dev_sources(args.timeline, args.fold, args.source_id)
    root = args.checkpoint_dir
    meta = root / "train_meta.json"
    check(meta.is_file(), "missing train_meta.json")
    check(load(meta)["fold"] == args.fold, "checkpoint fold mismatch")
    settings = dict(step=args.step, phase_offset=args.phase_offset, label_window_sec=args.label_window_sec)
    run = dict(train_id=args.train_id, fold=args.fold, configs=args.configs, settings=settings,
               timeline=digest(args.timeline), heads=digest(root / "jev_heads.pt"),
               adapter=digest(root / "adapter/adapter_model.safetensors"))
    pred = assert_safe_output_path(args.output_dir / "predictions")
    pred.mkdir(parents=True, exist_ok=True)
    check(not any(pred.glob(".partial-*")), "partial prediction shard")
    seal(pred / f"fold_{args.fold}.json", run, True)
    model = None
    for sid, (fold, entry, media) in sources.items():
        video = args.roi_dir / f"{sid}.mp4"
        check(digest(video) == media["roi_sha256"], f"ROI drift {sid}")
        roi = media["roi_media"]
        rows = list(plan(fold, entry, roi["timestamps"], args.configs, **settings))
        folder, rid = pred / sid, identity([run, media["roi_sha256"]])
        if folder.exists():
            read_source(folder, rows, rid)
            continue
        if model is None:
            model, processor = load_checkpoint(root)
            model = model.to("cuda")
        frames = decode_rgb(video, roi["width"], roi["height"], len(roi["timestamps"]), rows)
        publish(folder, predict(model, processor, rows, frames, rid), rows, rid)
        del frames
        print("completed", args.train_id, fold, sid, len(rows), flush=True)


def contrasts(cells):
    pairs = [("diagonal", f"{a}_auto@{a}", f"{b}_auto@{b}")
             for a, b in (("M5", "M0"), ("M7", "M0"), ("M7", "M5"))]
    for m in ("M5", "M7"):
        pairs.extend([("retrain", f"{m}_auto@{m}", f"M0_auto@{m}"),
                      ("match", f"{m}_auto@{m}", f"{m}_auto@M0")])
    rows = []
    for effect, a, b in pairs:
        if a not in cells or b not in cells:
            continue
        for metric in ("transitions", "det_05", "det_05_no_prior_tick_fp", "det_1", "exact_detected", "fp_min"):
            groups = [{s: r for s, r in cells[key].items()
                       if (r["fp_min"] is not None if metric == "fp_min" else r["exact"])} for key in (a, b)]
            if not any(groups):
                continue
            row = dict(effect=effect, a=a, b=b, **paired(*groups, metric))
            if metric != "fp_min":
                row["p"] = mcnemar(row["gain"], row["loss"])
            rows.append(row)
    primary = [r for r in rows if r["metric"] == "transitions"]
    for row, p in zip(primary, holm([r["p"] for r in primary])):
        row["holm"] = p
    return rows


def references(path, configs, sources):
    def value(v):
        if not v:
            return None
        try:
            return int(v) if v.isdecimal() else float(v)
        except ValueError:
            return v

    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if "train_id" not in fields:
            receipt = load(ROOT / "docs/sft/runs/20270101-jev-v31-sampling/results/receipt.json")
            check(digest(path) == receipt["table_sha256"]["sources.csv"], "unverified manual reference csv")
        for row in reader:
            if "train_id" in fields:
                check(row.get("train_id") == "M0_manual", "conflicting reference train_id")
            name, sid = row["config"], row["source_id"]
            if name not in configs:
                continue
            check(sid in sources and sid not in groups[name] and int(row["fold"]) == sources[sid][0],
                  "reference source mismatch")
            groups[name][sid] = {k: value(v) for k, v in row.items()}
    for name, cfg in configs.items():
        check(groups[name].keys() == sources.keys() and name in CONFIGS and
              all(CONFIGS[name][k] == v for k, v in cfg.items()), "reference coverage or config mismatch")
        yield dict(train_id="M0_manual", infer_config=name, **aggregate(list(groups[name].values())))


def report(summary, comparisons):
    lines = ["# 交叉回放", "", "| 训练 | 采样 | 源数 | 相邻转变 | 0.5 s 检出 | 误报段/分钟 |",
             "|---|---|---:|---:|---:|---:|"]
    for r in summary:
        fp = r["fp_min_micro"]
        lines.append(f'| {r["train_id"]} | {r["infer_config"]} | {r["sources"]} | {r["transitions"]} | '
                     f'{r["det_05"]} | {round(fp, 3) if fp is not None else "—"} |')
    lines += ["", "## 相邻转变率配对比较", "", "按折分层重采样。Holm 校正覆盖表内比较。", "",
              "| 对比 | n | 差值 | 95% CI | McNemar p | Holm p |", "|---|---:|---:|---|---:|---:|"]
    for r in comparisons:
        if r["metric"] == "transitions":
            lines.append(f'| {r["a"]} − {r["b"]} | {r["n"]} | {r["delta"]:.3f} | '
                         f'[{r["lo"]:.3f}, {r["hi"]:.3f}] | {r["p"]:.4g} | {r["holm"]:.4g} |')
    return "\n".join(lines) + "\n"


def score(args):
    dst = assert_safe_output_path(args.output_dir)
    check(not dst.exists(), "results already exist")
    sources = dev_sources(args.timeline)
    timeline = digest(args.timeline)
    cells, summary, strata, per_source, p2 = {}, [], [], [], []
    settings = None
    for spec in args.run:
        train, folder = spec.split("=", 1)
        check(train and folder and train != "M0_manual", "invalid run")
        pred = Path(folder)
        if (pred / "predictions").is_dir():
            pred /= "predictions"
        folds = {f for f, _, _ in sources.values()}
        check({p.name for p in pred.iterdir()} == sources.keys() | {f"fold_{f}.json" for f in folds},
              "incomplete or unexpected shard set")
        runs = {f: load(pred / f"fold_{f}.json") for f in folds}
        check(len({(r["heads"], r["adapter"]) for r in runs.values()}) == len(runs),
              "duplicate fold checkpoint weights")
        for fold, run in runs.items():
            settings = settings or run["settings"]
            check(run["fold"] == fold and run["train_id"] == train and run["timeline"] == timeline
                  and run["configs"] == args.configs and run["settings"] == settings, "run mismatch")
        step, offset = settings["step"], settings["phase_offset"]
        phases, groups = defaultdict(dict), defaultdict(dict)
        for sid, (fold, entry, media) in sources.items():
            expected = list(plan(fold, entry, media["roi_media"]["timestamps"], args.configs, **settings))
            rows = read_source(pred / sid, expected, identity([runs[fold], media["roi_sha256"]]))
            tf = entry["t_frac_post"]
            for name in args.configs:
                seq = [r for r in rows if r["config"] == name and not r["phase"]]
                data, _ = source_metrics(seq, entry, configs=args.configs, step=step)
                data["duration_class"] = ">=180s" if entry["duration_sec"] >= 180 else "<180s"
                groups[name][sid] = data
                if tf is not None:
                    lo, hi = p2_window(tf, entry["duration_sec"], step)
                    for phase in (0., offset):
                        clip = [r for r in rows if r["config"] == name and r["phase"] == phase
                                and lo <= r["t_end"] <= hi]
                        phases[name, phase][sid] = dict(fold=fold, **endpoint(clip, tf))
        for name, group in groups.items():
            key = f"{train}@{name}"
            check(key not in cells, "duplicate run")
            cells[key] = group
            values = list(group.values())
            cell = dict(train_id=train, infer_config=name)
            summary.append(dict(cell, **aggregate(values, step=step)))
            strata.extend(dict(cell, **r) for r in group_results(values, step=step))
            per_source.extend(dict(cell, **r) for r in values)
        for row in phase_tables(phases, configs=args.configs, phase_offset=offset):
            p2.append(dict(train_id=train, infer_config=row["config"], phase_offset=offset, **row))
    if args.reference_sources_csv:
        check(settings["step"] == .5, "reference requires 0.5 s cadence")
        summary.extend(references(args.reference_sources_csv, args.configs, sources))
    comparisons = contrasts(cells)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for name, rows in (("summary", summary), ("strata", strata), ("sources", per_source),
                           ("contrasts", comparisons), ("P2", p2)):
            csv_file(stage, name, rows)
        (stage / "report.md").write_text(report(summary, comparisons), encoding="utf-8")
        stage.rename(dst)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    for action in (infer, score):
        p = subs.add_parser(action.__name__)
        p.set_defaults(action=action)
        p.add_argument("--configs", type=parse_configs, required=True, help="e.g. M0:4:2.0,M5:4:1.0,M7:8:1.0")
        p.add_argument("--timeline", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        if action is infer:
            p.add_argument("--train-id", required=True)
            p.add_argument("--fold", type=int, choices=range(3), required=True)
            p.add_argument("--checkpoint-dir", type=Path, required=True)
            p.add_argument("--roi-dir", type=Path, required=True)
            p.add_argument("--step", type=float, default=.5)
            p.add_argument("--phase-offset", type=float, default=.25)
            p.add_argument("--source-id", action="append")
            p.add_argument("--label-window-sec", type=float)
        else:
            p.add_argument("--run", action="append", required=True, metavar="TRAIN_ID=PREDICTIONS_DIR")
            p.add_argument("--reference-sources-csv", type=Path)
    args = parser.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
