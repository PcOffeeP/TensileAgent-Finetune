"""Train on one sampled prefix per JSONL row, then calibrate on the selected fold.

Rows carry source_id, material_type, frames (image paths relative to JSONL),
required t_end and frame_timestamps in seconds, and targets from derive_streaming_target.
Integer state/mode/site/aux targets are also accepted. Include authoritative_mode
and t_frac_post for validation warning metrics. Run with python -m script.jev_cls.train.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
from PIL import Image

from script.checks.output_guard import assert_safe_output_path
from script.data_split.exclusions import assert_training_ids_allowed, load_dev_exclusions
from .eval_metrics import (aggregate_metrics, binary_auroc, fit_temperature, probabilities,
                           site_collapse_diagnostics, state_metrics)
from .runtime import encode_video
from .schema import HEAD_SPECS, MATERIALS, decode_and_gate_predictions

SPLITS = Path(__file__).resolve().parents[2] / "data/splits/three-fold"
SUBVIDEO_MANIFEST = Path(__file__).resolve().parents[2] / "data/sub_video/manifest.json"


def _candidate_source_map():
    if not SUBVIDEO_MANIFEST.is_file():
        raise FileNotFoundError(f"subvideo manifest missing: {SUBVIDEO_MANIFEST}")
    manifest = json.loads(SUBVIDEO_MANIFEST.read_text(encoding="utf-8"))
    return {
        c["candidate_id"]: c["source_video_id"]
        for c in manifest.get("candidates", ())
        if isinstance(c, dict) and "candidate_id" in c and "source_video_id" in c
    }


def load_rows(path, fold, split):
    def ids(name):
        return set(json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))["video_ids"])

    allowed = ids(f"fold_{fold}_{split}") - ids("test")
    if split == "train":
        allowed -= ids(f"fold_{fold}_val")
    exclusions, rows = load_dev_exclusions(), []
    cand_to_source = None
    with Path(path).open(encoding="utf-8-sig") as file:
        for i, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row["source_id"]
            cid = row.get("candidate_id")
            if cid is not None:
                if not isinstance(cid, str):
                    raise ValueError(f"{path}:{i}: candidate_id must be a string, got {cid!r}")
                if cand_to_source is None:
                    cand_to_source = _candidate_source_map()
                if cid not in cand_to_source:
                    raise ValueError(f"{path}:{i}: unknown candidate_id {cid!r} not in {SUBVIDEO_MANIFEST.name}")
                if cand_to_source[cid] != sid:
                    raise ValueError(
                        f"{path}:{i}: candidate_id {cid!r} belongs to {cand_to_source[cid]!r}, not {sid!r}"
                    )
            assert_training_ids_allowed(sid, cid)
            if (sid not in allowed or row.get("source_video_id", sid) != sid
                    or exclusions.is_excluded(source_id=sid, candidate_id=cid)):
                raise ValueError(f"{path}:{i}: forbidden {split} source {sid}")
            t = row.get("targets", row)
            targets = {}
            for h, spec in HEAD_SPECS.items():
                val = t[h] if h in t else t[f"head_{h}"]
                if h != "aux":
                    val = spec["labels"].index(val) if isinstance(val, str) else val
                    if type(val) is not int or (val != -100 and val not in range(len(spec["labels"]))):
                        raise ValueError(f"{path}:{i}: invalid {h} class")
                targets[h] = val
            mat = row["material_type"]
            composite = mat == "复材"
            mask = t["aux_mask"]
            n_aux = len(HEAD_SPECS["aux"]["labels"])
            if (mat not in MATERIALS or row.get("is_composite", composite) is not composite
                    or len(mask) != n_aux or len(targets["aux"]) != n_aux
                    or not all(v in (0, 1) for v in [*mask, *targets["aux"]])
                    or (not composite and targets["aux"][1] == 1)):
                raise ValueError(f"{path}:{i}: invalid material or auxiliary supervision")
            if not row.get("frames"):
                raise ValueError(f"{path}:{i}: frames must be a non-empty list")
            timestamps = row.get("frame_timestamps")
            t_end = row.get("t_end")
            if timestamps is None:
                raise ValueError(f"{path}:{i}: missing required frame_timestamps")
            if t_end is None or isinstance(t_end, bool):
                raise ValueError(f"{path}:{i}: missing required t_end")
            ts_arr = np.asarray(timestamps, dtype=float)
            if (ts_arr.shape != (len(row["frames"]),) or not np.isfinite(ts_arr).all()
                    or ts_arr[0] < 0 or np.any(np.diff(ts_arr) <= 0)):
                raise ValueError(f"{path}:{i}: invalid frame_timestamps")
            if not math.isfinite(t_end) or t_end < 0 or float(ts_arr[-1]) > float(t_end):
                raise ValueError(f"{path}:{i}: frame timestamp {float(ts_arr[-1])} exceeds t_end {t_end}")
            out_row = dict(row, targets=dict(targets, aux_mask=mask), is_composite=composite,
                           frames=[Path(path).parent / f for f in row["frames"]])
            if "is_pre_fracture_warning" not in out_row and "is_pre_fracture_warning" in t:
                out_row["is_pre_fracture_warning"] = t["is_pre_fracture_warning"]
            rows.append(out_row)
    if not rows:
        raise ValueError(f"{path}: empty {split} set")
    return rows


def optimizer_for(model, lora_lr, head_lr, weight_decay=0.01):
    import torch

    body, heads = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.dtype == torch.float16:
                raise ValueError(f"trainable parameter {name!r} uses raw float16; use bfloat16 or float32")
            (body if name.startswith("backbone.") else heads).append(p)
    return torch.optim.AdamW([dict(params=body, lr=lora_lr), dict(params=heads, lr=head_lr)],
                             weight_decay=weight_decay)


def forward_row(model, processor, row, device):
    frames = []
    for path in row["frames"]:
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))
    return model(**encode_video(processor, frames, device, row["frame_timestamps"], t_end=row["t_end"]))


def validate(model, processor, rows, device):
    import torch

    model.eval()
    with torch.inference_mode():
        logits = [{h: v[0].float().cpu().numpy() for h, v in forward_row(model, processor, r, device).items()}
                  for r in rows]
    raw_f1 = state_metrics((r["targets"]["state"], v["state"].argmax())
                           for r, v in zip(rows, logits))["macro_f1"]
    calibration = {}
    for h, spec in HEAD_SPECS.items():
        mask = [r["targets"]["aux_mask"] for r in rows] if h == "aux" else None
        values = [v[h] for v in logits] if logits else np.empty((0, len(spec["labels"])))
        targets = [r["targets"][h] for r in rows]
        if h == "aux" and not logits:
            targets, mask = np.empty_like(values, dtype=int), None
        stats = fit_temperature(h, values, targets, mask, per_label=h == "aux")
        model.temperatures[h] = stats["temperature"]
        calibration[h] = stats
    fields = ("source_id", "fold", "recent_k", "stage", "t_end", "frame_timestamps", "material_type",
              "is_composite", "targets", "is_pre_fracture_warning", "authoritative_mode", "t_frac_post")
    predictions = []
    for r, v in zip(rows, logits):
        probs = {h: probabilities(h, v[h], model.temperatures[h]).tolist() for h in HEAD_SPECS}
        predictions.append(dict({k: r.get(k) for k in fields}, review_override=r.get("review_override", False),
                                logits={h: a.tolist() for h, a in v.items()}, probs=probs,
                                prediction=decode_and_gate_predictions(probs, None,
                                                                       thresholds=model.aux_thresholds)))
    site_diag = site_collapse_diagnostics(predictions)
    site_diag["logit_std"] = np.std([v["site"] for v in logits], axis=0).tolist() if logits else []
    aux_auroc = {}
    for i, label, comp_only in ((0, "视频异常", False), (1, "界面分离", True), (1, "界面分离_all", False)):
        valid = [r for r in predictions if r["targets"]["aux_mask"][i] and (not comp_only or r["is_composite"])]
        aux_auroc[label] = binary_auroc([r["targets"]["aux"][i] for r in valid],
                                        [r["logits"]["aux"][i] for r in valid])
    report = dict(calibration=calibration, in_sample_calibration=True, metrics=aggregate_metrics(predictions),
                  site_diagnostics=site_diag, site_gate_passed=site_diag["passed"], aux_auroc=aux_auroc,
                  uncalibrated_state_macro_f1=raw_f1, selection_score=raw_f1 if raw_f1 is not None else -1.0)
    return report, predictions


def _scheduled_lr(base_lr, step, start_step, total_steps, schedule, min_ratio=0.1):
    if schedule == "constant" or total_steps <= start_step + 1 or step <= start_step:
        return float(base_lr)
    progress = min(max((step - start_step) / (total_steps - start_step - 1), 0.0), 1.0)
    return float(base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))))


def _delam_scale(train, args):
    if not args.delam_scale_to_baseline:
        return 1.0
    valid = [r for r in train if r["targets"]["aux_mask"][1]]
    n_comp = sum(r["is_composite"] for r in valid)
    n_pos = sum(r["targets"]["aux"][1] for r in valid)
    weighted = (n_comp - n_pos + (len(valid) - n_comp) * args.non_composite_delam_weight
                + n_pos * args.delam_pos_weight)
    return n_comp / weighted if valid else 1.0


def train_epoch(model, processor, train, device, opt, args, epoch, start, log):
    import torch

    model.train()
    scale = _delam_scale(train, args)
    pos_weight = torch.tensor([getattr(args, "video_anomaly_pos_weight", 1.0), args.delam_pos_weight, 1, 1],
                              device=device)
    sample_weights = {comp: torch.tensor([1, scale * weight, 1, 1], device=device)
                      for comp, weight in ((True, 1.0), (False, args.non_composite_delam_weight))}
    updates_per_epoch = math.ceil(len(train) / args.grad_accum_steps)
    total_updates = args.epochs * updates_per_epoch
    warmup_updates = math.floor(args.head_warmup_ratio * total_updates)
    params = [p for group in opt.param_groups for p in group["params"]]
    update_step = (epoch - 1) * updates_per_epoch
    for i in range(0, len(train), args.grad_accum_steps):
        active = update_step >= warmup_updates
        if i == 0 or update_step == warmup_updates:
            for p in opt.param_groups[0]["params"]:
                p.requires_grad_(active)
        group = train[i:i + args.grad_accum_steps]
        group_loss = 0.0
        for row in group:
            logits = forward_row(model, processor, row, device)
            targets = {h: torch.tensor([v], device=device) for h, v in row["targets"].items()}
            loss = model.compute_loss(logits, targets, aux_pos_weight=pos_weight,
                                      aux_sample_weight=sample_weights[row["is_composite"]]) / len(group)
            loss.backward()
            group_loss += loss.detach()
        norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
        if not math.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm {norm} before update {update_step + 1}")
        lora_lr_now = (_scheduled_lr(args.lora_lr, update_step, warmup_updates, total_updates, args.lr_schedule)
                       if active else 0.0)
        head_lr_now = _scheduled_lr(args.head_lr, update_step, 0, total_updates, args.lr_schedule)
        opt.param_groups[0]["lr"] = lora_lr_now
        opt.param_groups[1]["lr"] = head_lr_now
        opt.step()
        opt.zero_grad(set_to_none=True)
        update_step += 1
        if update_step % args.log_every == 0 or update_step % updates_per_epoch == 0:
            elapsed = time.monotonic() - start
            entry = dict(epoch=epoch, sample_step=(epoch - 1) * len(train) + i + len(group),
                         update_step=update_step, loss=float(group_loss), grad_norm=norm, lora_active=active,
                         lora_lr=lora_lr_now, head_lr=head_lr_now,
                         elapsed_s=elapsed, eta_s=elapsed * (total_updates - update_step) / update_step)
            line = json.dumps(entry, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
    # save_jev_artifact includes unfrozen visual merger parameters by requires_grad.
    for p in opt.param_groups[0]["params"]:
        p.requires_grad_(True)


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _input_meta(path, rows):
    return dict(path=str(path.resolve()), n=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "train-jsonl", "val-jsonl", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--head-warmup-ratio", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16")
    parser.add_argument("--unfreeze-merger", action="store_true")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--video-anomaly-pos-weight", type=float, default=1.0)
    parser.add_argument("--non-composite-delam-weight", type=float, default=1.0)
    parser.add_argument("--delam-pos-weight", type=float, default=1.0)
    parser.add_argument("--delam-scale-to-baseline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    if not 0 < args.video_anomaly_pos_weight < math.inf:
        parser.error("--video-anomaly-pos-weight must be positive and finite")
    if not 0 < args.non_composite_delam_weight <= 1:
        parser.error("--non-composite-delam-weight must be in (0, 1]")
    if not 0 < args.delam_pos_weight < math.inf:
        parser.error("--delam-pos-weight must be positive and finite")
    if args.grad_accum_steps < 1 or args.log_every < 1:
        parser.error("--grad-accum-steps and --log-every must be >= 1")
    if not 0 < args.max_grad_norm < math.inf or not 0 <= args.weight_decay < math.inf:
        parser.error("--max-grad-norm must be positive and --weight-decay nonnegative, both finite")
    if args.epochs < 1 or not 0 <= args.head_warmup_ratio <= 1 or min(args.head_lr, args.lora_lr) <= 0:
        parser.error("invalid epochs, warmup ratio or learning rate")
    if args.dtype == "float16" and args.unfreeze_merger:
        parser.error("--dtype float16 with --unfreeze-merger is unsupported without GradScaler; use bfloat16 or float32")
    out = assert_safe_output_path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"non-empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    train, val = [load_rows(path, args.fold, split) for path, split in
                  ((args.train_jsonl, "train"), (args.val_jsonl, "val"))]
    import torch
    from transformers import AutoProcessor
    from .model import Qwen3VLMultiHeadJev

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    meta = dict(git_commit=commit,
                model_path=str(args.model_path.resolve()), dtype=args.dtype, fold=args.fold,
                hyperparams={k: v for k, v in vars(args).items()
                             if not isinstance(v, Path) and k not in ("fold", "dtype")},
                train_jsonl=_input_meta(args.train_jsonl, train), val_jsonl=_input_meta(args.val_jsonl, val))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(
        args.model_path.resolve(), dtype=args.dtype, freeze_merger=not args.unfreeze_merger).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = AutoProcessor.from_pretrained(args.model_path)
    opt = optimizer_for(model, args.lora_lr, args.head_lr, args.weight_decay)
    best_key = (False, -math.inf)
    qualified_best_epoch = None
    epoch_metrics = []
    with (out / "trainer_log.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            train_epoch(model, processor, train, device, opt, args, epoch, start, log)
            report, predictions = validate(model, processor, val, device)
            epoch_metrics.append(dict(epoch=epoch, **{k: report[k] for k in (
                "selection_score", "site_gate_passed", "site_diagnostics", "aux_auroc", "metrics")}))
            cand_key = (bool(report["site_gate_passed"]), float(report["selection_score"]))
            if cand_key > best_key:
                best_key, best_epoch, best_report = cand_key, epoch, report
                if report["site_gate_passed"]:
                    qualified_best_epoch = epoch
                model.save_jev_artifact(out)
                with (out / "val_predictions.jsonl").open("w", encoding="utf-8") as file:
                    for prediction in predictions:
                        print(json.dumps(prediction, ensure_ascii=False, allow_nan=False), file=file)
            _write_json(out / "validation.json", dict(
                best_report, best_epoch=best_epoch, qualified_best_epoch=qualified_best_epoch,
                epoch_metrics=epoch_metrics))
    meta.update(best_epoch=best_epoch, qualified_best_epoch=qualified_best_epoch,
                best_selection_score=best_key[1], elapsed_s=time.monotonic() - start,
                peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    _write_json(out / "train_meta.json", meta)


if __name__ == "__main__":
    main()
