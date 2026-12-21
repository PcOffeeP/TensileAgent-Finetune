"""Train on one sampled prefix per JSONL row, then calibrate on the selected fold.

Rows carry source_id, material_type, frames (image paths relative to JSONL),
required t_end and frame_timestamps in seconds, and targets from derive_streaming_target.
Integer state/mode/site/aux targets are also accepted. Include authoritative_mode
and t_frac_post for validation warning metrics. Run with python -m script.jev_cls.train.
"""
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image

from script.five_label_eval.exclusions import assert_training_ids_allowed, load_dev_exclusions
from .eval_metrics import aggregate_metrics, fit_temperature, probabilities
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
                    or not all(v in (0, 1) for v in [*mask, *targets["aux"]]) or (not composite and mask[1])):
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


def optimizer_for(model, lora_lr, head_lr):
    import torch

    body, heads = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.dtype == torch.float16:
                raise ValueError(f"trainable parameter {name!r} uses raw float16; use bfloat16 or float32")
            (body if name.startswith("backbone.") else heads).append(p)
    return torch.optim.AdamW([dict(params=body, lr=lora_lr), dict(params=heads, lr=head_lr)])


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
    calibration = {}
    for h in HEAD_SPECS:
        mask = [r["targets"]["aux_mask"] for r in rows] if h == "aux" else None
        stats = fit_temperature(h, [v[h] for v in logits], [r["targets"][h] for r in rows], mask)
        model.temperatures[h] = stats["temperature"]
        calibration[h] = stats
    scored = []
    for r, v in zip(rows, logits):
        probs = {h: probabilities(h, v[h], model.temperatures[h]) for h in HEAD_SPECS}
        scored.append(dict(r, prediction=decode_and_gate_predictions(probs, r["is_composite"])))
    return {"calibration": calibration, "metrics": aggregate_metrics(scored)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "train-jsonl", "val-jsonl", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(3), required=True)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--head-warmup-ratio", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16")
    parser.add_argument("--unfreeze-merger", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.head_warmup_ratio <= 1 or min(args.head_lr, args.lora_lr) <= 0:
        parser.error("invalid epochs, warmup ratio or learning rate")
    if args.dtype == "float16" and args.unfreeze_merger:
        parser.error("--dtype float16 with --unfreeze-merger is unsupported without GradScaler; use bfloat16 or float32")
    train, val = [load_rows(path, args.fold, split) for path, split in
                  ((args.train_jsonl, "train"), (args.val_jsonl, "val"))]
    import torch
    from transformers import AutoProcessor
    from .model import Qwen3VLMultiHeadJev

    device = torch.device("cuda")
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(
        args.model_path.resolve(), dtype=args.dtype, freeze_merger=not args.unfreeze_merger).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = AutoProcessor.from_pretrained(args.model_path)
    opt = optimizer_for(model, args.lora_lr, args.head_lr)
    warmup = math.floor(args.head_warmup_ratio * args.epochs * len(train))
    rng = random.Random(42)
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(train)
        for i, row in enumerate(train):
            step = epoch * len(train) + i
            if step == 0 or step == warmup:
                for p in opt.param_groups[0]["params"]:
                    p.requires_grad_(step >= warmup)
            opt.zero_grad(set_to_none=True)
            logits = forward_row(model, processor, row, device)
            targets = {h: torch.tensor([v], device=device) for h, v in row["targets"].items()}
            model.compute_loss(logits, targets).backward()
            opt.step()
    for p in opt.param_groups[0]["params"]:
        p.requires_grad_(True)
    report = validate(model, processor, val, device)
    model.save_jev_artifact(args.output_dir)
    (args.output_dir / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
