"""Single-card, single-example replay with independently verifiable source checkpoints."""
import argparse
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from script.checks.output_guard import assert_safe_output_path
from script.jev_cls.schema import HEAD_SPECS
from .audit import archived, artifact, audit
from .plan import (HERE, OUT, ROI, ROOT, check, compact, digest, identity, load, main_tick,
                   plan, signature, sources)

PILOT = [
    ("video_0001", [0.6, 19.6, 38.6, 39.1]),
    ("video_0003", [0.6, 13.6, 26.1, 26.6]),
    ("video_0040", [0.6, 13.1, 25.1, 25.6]),
]


def gpu_free():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "GPU 0 only")
    stats = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True)
    used, util = map(int, stats.strip().split(","))
    jobs = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    check(not (set(jobs)-{str(os.getpid())}) and used < 1500 and util == 0, f"GPU busy {stats} {jobs}")


def frozen(f):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor
    from script.jev_cls.model import Qwen3VLMultiHeadJev

    gpu_free()
    check(torch.cuda.device_count() == 1, "device isolation")
    torch.manual_seed(20270101)
    root = artifact(f)
    saved = torch.load(root/"jev_heads.pt", map_location="cpu", weights_only=True)
    cfg = saved["config"]["pretrained"]
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(**cfg)
    model.load_jev_heads(root)
    adapter = model.backbone.language_model
    expected = load_file(root/"adapter/adapter_model.safetensors")
    actual = get_peft_model_state_dict(adapter, save_embedding_layers=False)
    check(expected.keys() == actual.keys() and expected and all(torch.equal(v, actual[k])
          for k, v in expected.items()), "adapter tensors")
    named = dict(model.named_parameters())
    check("task_queries" in saved["parameters"] and all(torch.equal(v, named[k])
          for k, v in saved["parameters"].items()), "task tensors")
    processor = AutoProcessor.from_pretrained(cfg["model_path"], local_files_only=True)
    model.eval().requires_grad_(False)
    gpu_free()
    return model.to("cuda"), processor


def decode(s, video, rows):
    file = ROI / f"{s}.mp4"
    check(digest(file) == load(HERE/"roi.json")[s], f"ROI drift {s}")
    return decode_rgb(file, video["width"], video["height"], len(video["pts"]), rows)


def decode_rgb(file, w, h, count, rows):
    from PIL import Image

    needed = {i for r in rows for i in r["frame_indices"]}
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4", "-i", str(file),
           "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frames = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        for i in range(count):
            raw = p.stdout.read(w*h*3)
            check(len(raw) == w*h*3, f"short decode {file}")
            if i in needed:
                frames[i] = Image.frombytes("RGB", (w, h), raw)
        check(not p.stdout.read(1) and p.wait() == 0 and frames.keys() == needed, "decode mismatch")
    return frames


def predict(model, processor, rows, frames, run_id):
    from hashlib import sha256
    import torch
    from script.jev_cls.runtime import encode_video

    prev, cache, pixel_hash = None, {}, None
    for r in rows:
        key = signature(r)
        if prev != key[:4]:
            prev, cache, pixel_hash = key[:4], {}, None
        if key not in cache:
            images = [frames[i] for i in r["frame_indices"]]
            ts = None if r["clock"] == "synthetic_24fps" else r["encoded"]
            limit = r["t_end"] + (60 if r["clock"] == "shift_plus_60s" else 0)
            with torch.inference_mode():
                batch = encode_video(processor, images, "cpu", ts, t_end=limit)
                result = {"token_sha256": identity(batch["input_ids"].tolist()), "origin": r["config"]}
                if r["p1"]:
                    pixels = sha256(batch["pixel_values_videos"].contiguous().numpy().tobytes()).hexdigest()
                    if r["clock"] == "real":
                        pixel_hash = pixels
                    check(pixels == pixel_hash, "P1 pixels")
                    result["pixels"] = pixels
                raw = model(**batch.to("cuda"))
                check(raw.keys() == HEAD_SPECS.keys() and all(
                    v.shape == (1, len(HEAD_SPECS[k]["labels"])) for k, v in raw.items()), "logit shape")
                result["logits"] = {k: v[0].float().cpu().tolist() for k, v in raw.items()}
                validate_logits(result["logits"])
                cache[key] = result
        yield dict(r, run_id=run_id, **cache[key])


def validate_logits(logits):
    check(logits.keys() == HEAD_SPECS.keys(), "head keys")
    for k, spec in HEAD_SPECS.items():
        check(len(logits[k]) == len(spec["labels"]) and all(type(v) is float and math.isfinite(v)
              for v in logits[k]), f"bad {k}")


def validate_rows(rows, expected, rid):
    check(len(rows) == len(expected) > 0, "row count")
    cache, p1 = {}, {}
    for row, spec in zip(rows, expected, strict=True):
        check(row["run_id"] == rid and all(row[k] == v for k, v in spec.items()), "foreign row or plan drift")
        validate_logits(row["logits"])
        result = (row["origin"], row["logits"], row["token_sha256"])
        key = signature(row)
        if key not in cache:
            check(row["origin"] == row["config"], "foreign origin")
            cache[key] = result
        check(result == cache[key], "aliased inputs")
        if row["p1"]:
            check(row["pixels"] == p1.setdefault(row["t_end"], row["pixels"]), "P1 pixel mismatch")


def read_source(folder, expected, rid):
    check(not folder.is_symlink(), "symlink checkpoint")
    path = folder/"predictions.jsonl"
    check(digest(path) == (folder/"sha256").read_text().strip(), "shard checksum")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    validate_rows(rows, expected, rid)
    return rows


def publish(folder, predicted, expected, rid):
    assert_safe_output_path(folder)
    check(not folder.exists(), "refuse overwrite")
    stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=folder.parent))
    path = stage/"predictions.jsonl"
    with path.open("x") as fh:
        for i, row in enumerate(predicted, 1):
            fh.write(compact(row)+"\n")
            if i % 500 == 0:
                print(folder.name, i, "/", len(expected), time.strftime("%FT%T"), flush=True)
    (stage/"sha256").write_text(digest(path)+"\n")
    read_source(stage, expected, rid)
    stage.rename(folder)


def pilot_check(rows, archive, f):
    errors = dict.fromkeys(HEAD_SPECS, 0.)
    source, ticks = PILOT[f]
    seen = []
    for r in rows:
        if main_tick(r) and r["config"] == "M0":
            check(r["fold"] == f and r["source_id"] == source, "pilot source")
            old = archive[source, r["t_end"]]
            check(all(r[k] == old[k] for k in ("fold", "source_id", "t_end", "end_frame", "step",
                                                "recent_k", "frame_indices", "frame_timestamps")), "pilot input")
            seen.append(r["t_end"])
            for a in (r, old):
                validate_logits(a["logits"])
            for h, spec in HEAD_SPECS.items():
                actual = r["logits"][h]
                delta = max(abs(x-y) for x,y in zip(actual, old["logits"][h], strict=True))
                errors[h] = max(errors[h], delta)
                guess = old["prediction"][h]
                labels = spec["labels"]
                if h == "aux":
                    check(all(guess[k]["value"] == ("是" if v >= 0 else "否")
                              for k,v in zip(labels, actual, strict=True)), "pilot aux")
                else:
                    check(guess["value"] == labels[actual.index(max(actual))], f"pilot {h}")
    check(seen == ticks and max(errors.values()) <= 1e-5, f"pilot mismatch {seen} {errors}")
    return dict(n=len(seen), max_abs=errors)


def expected_rows(s, entries, videos, run):
    f, entry = entries[s]
    rows = list(plan(f, entry, videos[s]["pts"]))
    check(identity(rows) == run["plan_sha256"][s], "plan mismatch")
    return rows


def pilot_samples(rows):
    chosen = [r["t_end"] for r in rows if r["p1"] and main_tick(r)]
    return [r for r in rows if (main_tick(r) and r["t_end"] in chosen)
            or r["p1"] or (r["phase"] and r["config"] == "M0")]


def replay(run, videos, pilot):
    import torch
    entries, rid = sources(), identity(run)
    folder = OUT/("pilot" if pilot else "predictions")
    assert_safe_output_path(folder).mkdir(exist_ok=True)
    audit_log = []
    for f in range(3):
        ids = [s for s, (i, e) in entries.items() if i == f]
        if pilot:
            check(PILOT[f][0] in ids, "wrong pilot fold")
            ids = [PILOT[f][0]]
        model = processor = None
        for s in ids:
            rows = expected_rows(s, entries, videos, run)
            if pilot:
                rows = pilot_samples(rows)
            dst = folder/s
            if not dst.exists():
                if model is None:
                    model, processor = frozen(f)
                t0 = time.monotonic()
                frames = decode(s, videos[s], rows)
                publish(dst, predict(model, processor, rows, frames, rid), rows, rid)
                del frames
                print("completed", f, s, len(rows), round(time.monotonic()-t0, 2), time.strftime("%FT%T"), flush=True)
            saved = read_source(dst, rows, rid)
            if pilot:
                audit_log.append(dict(fold=f, source=s, sha=digest(dst/"predictions.jsonl"),
                                      **pilot_check(saved, archived(f), f)))
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(3)
    return audit_log


def seal(path, data, create):
    assert_safe_output_path(path)
    if create and not path.exists():
        with path.open("x") as stream:
            stream.write(compact(data)+"\n")
    check(load(path) == data, f"identity mismatch {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("pilot", "run", "score"))
    action = ap.parse_args().action
    check(ROOT == OUT/"code" and os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
          and os.environ.get("HF_HUB_OFFLINE") == "1", "wrong deployment")
    with assert_safe_output_path(OUT/"job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run, videos = audit()
        seal(OUT/"manifest.json", run, action == "pilot")
        if action != "pilot":
            check((OUT/"pilot.json").is_file(), "no pilot receipt")
        pilots = replay(run, videos, True) if action == "pilot" else verify_pilot(run, videos)
        seal(OUT/"pilot.json", dict(run_id=identity(run), checks=pilots), action == "pilot")
        if action == "pilot":
            print("PILOT_OK", pilots)
            return
        if action == "run":
            replay(run, videos, False)
        from .score import score
        score(run, videos)


def verify_pilot(run, videos):
    entries, records = sources(), []
    for f, item in enumerate(load(OUT/"pilot.json")["checks"]):
        s = item["source"]
        check(entries[s][0] == f, "pilot fold")
        folder = OUT/"pilot"/s
        rows = read_source(folder, pilot_samples(expected_rows(s, entries, videos, run)), identity(run))
        records.append(dict(fold=f, source=s, sha=digest(folder/"predictions.jsonl"),
                            **pilot_check(rows, archived(f), f)))
    check(len(records) == 3, "missing pilot")
    return records


if __name__ == "__main__":
    main()
