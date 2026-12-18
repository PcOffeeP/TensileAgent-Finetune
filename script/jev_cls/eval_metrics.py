"""NumPy calibration and source-aware evaluation. CLI consumes scored JSONL rows.

Each row contains source_id, material_type, is_composite, integer targets
(state/mode/site/aux/aux_mask) and a decoded prediction. For pre-fracture
statistics include authoritative_mode, t_end and t_frac_post in seconds.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .schema import HEAD_SPECS, MATERIALS


def probabilities(head, logits, temperature=1.0):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"{head}: temperature must be positive and finite")
    z = np.asarray(logits, dtype=float) / temperature
    if not np.isfinite(z).all() or z.shape[-1] != len(HEAD_SPECS[head]["labels"]):
        raise ValueError(f"{head}: invalid logits")
    if head == "aux":
        return np.exp(-np.logaddexp(0, -z))
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def fit_temperature(head, logits, targets, mask=None):
    """Fit one scalar per head on valid validation decisions; ECE uses 10 bins."""
    z, y = np.asarray(logits, dtype=float), np.asarray(targets)
    binary = head == "aux"
    if z.ndim != 2 or z.shape[1] != len(HEAD_SPECS[head]["labels"]):
        raise ValueError(f"{head}: expected [samples, classes] logits")
    if y.shape != (z.shape if binary else z.shape[:1]):
        raise ValueError(f"{head}: target shape mismatch")
    valid = y != -100
    if mask is not None:
        if np.shape(mask) != y.shape:
            raise ValueError(f"{head}: mask shape mismatch")
        valid &= np.asarray(mask, dtype=bool)
    z, y = z[valid], y[valid]
    if not len(y):
        return dict(temperature=1.0, n=0, before=None, after=None)
    if not np.isfinite(z).all() or not np.isin(y, range(2 if binary else z.shape[1])).all():
        raise ValueError(f"{head}: invalid calibration data")
    y = y.astype(int)

    def scores(t):
        scaled = z / t
        if binary:
            nll = np.logaddexp(0, np.where(y, -scaled, scaled))
            conf = np.exp(-np.logaddexp(0, -abs(scaled)))
            correct = (scaled >= 0) == y
        else:
            scaled -= scaled.max(axis=1, keepdims=True)
            log_sum = np.log(np.exp(scaled).sum(axis=1))
            nll = log_sum - scaled[np.arange(len(y)), y]
            conf, correct = np.exp(-log_sum), scaled.argmax(axis=1) == y
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = abs(np.bincount(bins, weights=correct - conf)).sum() / len(y)
        return {"nll": float(nll.mean()), "ece": float(ece)}

    grid = [1.0, *np.geomspace(0.05, 20, 121)]
    t = float(min(grid, key=lambda x: scores(x)["nll"]))
    return dict(temperature=t, n=len(y), before=scores(1), after=scores(t))


def _rate(correct, total):
    return {"correct": int(correct), "n": int(total), "rate": correct / total if total else None}


def _post(rows, gated):
    # For end-to-end evaluation count both missed events and false triggers.
    groups = defaultdict(list)
    for r in rows:
        t, p = r["targets"], r["prediction"]
        if t["state"] == -100:
            continue
        true_event, trigger = t["state"] == 1, p["stage"] == "fracture_event"
        if not (true_event or (gated and trigger)):
            continue
        for h in ("mode", "site", "joint"):
            heads = ("mode", "site") if h == "joint" else (h,)
            if true_event and any(t[key] == -100 for key in heads):
                continue
            correct = true_event and (trigger or not gated) and all(
                p[key]["value"] == HEAD_SPECS[key]["labels"][t[key]] for key in heads)
            groups[h].append((r["source_id"], r["material_type"], correct))

    result = {}
    for h in ("mode", "site", "joint"):
        source, material = defaultdict(list), defaultdict(list)
        for sid, mat, correct in groups[h]:
            source[sid].append(correct)
            material[mat].append(correct)
        result[h] = {"micro": _rate(sum(sum(a) for a in source.values()), len(groups[h])),
                     "source_macro": {"n": len(source), "rate": float(np.mean(
                         [np.mean(a) for a in source.values()])) if source else None},
                     "by_material": {m: _rate(sum(material[m]), len(material[m])) for m in MATERIALS}}
    return result


def aggregate_metrics(rows):
    rows = list(rows)
    pre, brittle, ductile, first_lead = [], [], set(), {}
    tp = fp = fn = n = 0
    positives = set()
    for r in rows:
        t, p, sid = r["targets"], r["prediction"], r["source_id"]
        if r["is_composite"] is True and t["aux_mask"][1]:
            actual, positive = t["aux"][1] == 1, p["aux"]["界面分离"]["value"] == "是"
            n += 1
            tp += actual and positive
            fp += not actual and positive
            fn += actual and not positive
            if actual:
                positives.add(sid)
        if t["state"] != 0:
            continue
        warned = p["stage"] == "pre_fracture_warning"
        visible = r.get("is_pre_fracture_warning")
        if visible is None:
            visible = t.get("is_pre_fracture_warning")
        if visible is None and -100 not in (t["mode"], t["site"]):
            visible = t["mode"] != 3 or t["site"] != 3
        if visible is not None:
            pre.append(warned == visible)
        if r.get("authoritative_mode") == "脆性断裂":
            brittle.append(warned)
        if r.get("authoritative_mode") == "韧性断裂" and r.get("t_frac_post") is not None:
            ductile.add(sid)
            if warned and visible and p["mode"]["value"] == "韧性断裂":
                lead = r["t_frac_post"] - r["t_end"]
                if lead < 0:
                    raise ValueError(f"{sid}: pre-fracture sample after fracture")
                first_lead[sid] = max(lead, first_lead.get(sid, 0))
    return {"post_fracture": {"human_conditioned": _post(rows, False), "end_to_end": _post(rows, True)},
            "pre_fracture": {"warning_accuracy": _rate(sum(pre), len(pre)),
                             "brittle_false_warning_rate": _rate(sum(brittle), len(brittle)),
                             "mean_lead_seconds": float(np.mean(list(first_lead.values()))) if first_lead else None,
                             "warned_ductile_sources": len(first_lead), "eligible_ductile_sources": len(ductile)},
            "delamination": {"n": n, "positive_sources": len(positives), "tp": tp, "fp": fp, "fn": fn,
                             "precision": _rate(tp, tp + fp)["rate"], "recall": _rate(tp, tp + fn)["rate"],
                             "f1": _rate(2 * tp, 2 * tp + fp + fn)["rate"]}}


def verified_replay(scored, frozen):
    """Join by source and cutoff, accepting only complete, unmodified plan rows."""
    key = lambda row: (row["source_id"], row["t_end"])
    expected = {}
    for planned in frozen:
        if key(planned) in expected:
            raise ValueError("duplicate frozen replay tick")
        expected[key(planned)] = planned
    joined = []
    for row in scored:
        planned = expected.pop(key(row), None)
        if planned is None or any(row.get(k) != v for k, v in planned.items()):
            raise ValueError("duplicate, unexpected or modified replay tick")
        if row["prediction"]["stage"] not in ("unfractured", "pre_fracture_warning", "fracture_event", "uncertain"):
            raise ValueError("invalid replay prediction")
        joined.append(row)
    if expected:
        raise ValueError("missing replay source or tick")
    return joined


def replay_metrics(rows, frozen):
    """Fixed-cadence decisions, grouped by source. Never score input-specific quality as an event."""
    sources = defaultdict(list)
    runs = set()
    for row in verified_replay(rows, frozen):
        if row.get("stage") != "replay":
            raise ValueError("expected replay rows with a decoded prediction")
        runs.add((row["fold"], row["recent_k"], row["step"]))
        sources[row["source_id"]].append(row)
    if len(runs) != 1:
        raise ValueError("score one nonempty fold, cadence and sampling budget at a time")
    seconds = warning_seconds = 0.0
    alarms = warning_alarms = reversals = 0
    groups = {name: dict(eligible=0, missed=0, no_observation=0, delays=[], leads=[])
              for name in ("exact", "range")}
    for seq in sources.values():
        seq.sort(key=lambda r: r["t_end"])
        ref = seq[0]["reference"]
        high = ref["first_separated"]
        delay = lead = None
        previously_false = warning_false = detected = opportunity = False
        for i, row in enumerate(seq):
            ref = row["reference"]
            end, step = row["t_end"], row["step"]
            if not np.isfinite(step) or step <= 0 or not np.isfinite(end) or (
                    i and abs(end - seq[i - 1]["t_end"] - step) > 1e-8):
                raise ValueError("duplicate or missing replay tick")
            stage = row["prediction"]["stage"]
            if not ref["evaluable"]:
                previously_false = warning_false = False
                continue
            if ref["state"] == "未断裂":
                seconds += step
                false = stage == "fracture_event"
                alarms += int(false and not previously_false)
                previously_false = false
                if ref["warning"] is False:
                    warning_seconds += step
                    false_warning = stage == "pre_fracture_warning"
                    warning_alarms += int(false_warning and not warning_false)
                    warning_false = false_warning
                else:
                    warning_false = False
                if high is not None and lead is None and ref["warning"] and stage == "pre_fracture_warning":
                    lead = high - end
                continue
            opportunity = True
            if stage == "fracture_event" and delay is None:
                delay = end - high
            if detected and stage != "fracture_event":
                reversals += 1
            detected = stage == "fracture_event"
        if high is not None:
            stats = groups["exact" if ref["exact"] else "range"]
            if not opportunity:
                stats["no_observation"] += 1
            else:
                stats["eligible"] += 1
                if delay is None:
                    stats["missed"] += 1
                else:
                    stats["delays"].append(delay)
            if lead is not None:
                stats["leads"].append(lead)
    return dict(sources=len(sources), false_alarm_episodes=alarms, scored_pre_seconds=seconds,
                false_alarms_per_minute=60 * alarms / seconds if seconds else None,
                false_warning_episodes=warning_alarms, scored_no_warning_seconds=warning_seconds,
                false_warnings_per_minute=60 * warning_alarms / warning_seconds if warning_seconds else None,
                post_detection_reversals=reversals, **groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored_jsonl", type=Path)
    parser.add_argument("--replay", type=Path, help="frozen replay.jsonl to check against scored rows")
    args = parser.parse_args()
    with args.scored_jsonl.open(encoding="utf-8-sig") as file:
        rows = (json.loads(s) for s in file if s.strip())
        if args.replay:
            with args.replay.open(encoding="utf-8-sig") as frozen:
                result = replay_metrics(rows, (json.loads(s) for s in frozen if s.strip()))
        else:
            result = aggregate_metrics(rows)
        print(json.dumps(result, ensure_ascii=False))
