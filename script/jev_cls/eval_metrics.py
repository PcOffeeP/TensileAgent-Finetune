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
    n_classes = len(HEAD_SPECS[head]["labels"])
    t = np.asarray(temperature, dtype=float)
    valid_shape = t.ndim == 0 or (head == "aux" and t.ndim == 1 and t.shape == (n_classes,))
    if not valid_shape or not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError(f"{head}: temperature must be positive and finite")
    z = np.asarray(logits, dtype=float)
    if not np.isfinite(z).all() or z.shape[-1] != n_classes:
        raise ValueError(f"{head}: invalid logits")
    z = z / t
    if head == "aux":
        return np.exp(-np.logaddexp(0, -z))
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def binary_auroc(y_true, scores):
    """Fraction of positive-negative pairs ranked correctly, with half credit for ties."""
    y, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != scores.shape:
        raise ValueError("expected matching 1-D targets and scores")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("expected binary targets and finite scores")
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return None
    wins = sum((p > neg).sum() + 0.5 * (p == neg).sum() for p in pos)
    return float(wins / (len(pos) * len(neg)))


def site_collapse_diagnostics(rows):
    """Evaluate site diversity on true fracture events regardless of predicted state."""
    labels = HEAD_SPECS["site"]["labels"]
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for row in rows:
        t = row["targets"]
        if t["state"] == 1 and t["site"] != -100:
            pred = labels.index(row["prediction"]["site"]["value"])
            matrix[t["site"], pred] += 1
    true_counts = matrix.sum(axis=1).tolist()
    histogram = matrix.sum(axis=0).tolist()
    n, correct = sum(true_counts), int(matrix.trace())
    unique = sum(count > 0 for count in histogram)
    recall = {label: int(matrix[i, i]) / true_counts[i] if true_counts[i] else None
              for i, label in enumerate(labels)}
    return dict(n=n, pred_histogram=histogram, unique_pred_classes=unique, correct=correct,
                majority_baseline=max(true_counts) / n if n else None, per_class_recall=recall,
                passed=n > 0 and unique >= 2 and correct > 0)


def _binary_scores(scaled, y):
    nll = np.logaddexp(0, np.where(y, -scaled, scaled))
    conf = np.exp(-np.logaddexp(0, -abs(scaled)))
    correct = (scaled >= 0) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = abs(np.bincount(bins, weights=correct - conf)).sum() / len(y)
    return {"nll": float(nll.mean()), "ece": float(ece)}


def fit_temperature(head, logits, targets, mask=None, *, per_label=False):
    """Fit one scalar per head (or per-label vector for aux when per_label=True); ECE uses 10 bins."""
    z, y = np.asarray(logits, dtype=float), np.asarray(targets)
    binary = head == "aux"
    n_classes = len(HEAD_SPECS[head]["labels"])
    if per_label and not binary:
        raise ValueError(f"{head}: per_label temperature is only supported for aux")
    if z.ndim != 2 or z.shape[1] != n_classes:
        raise ValueError(f"{head}: expected [samples, classes] logits")
    if y.shape != (z.shape if binary else z.shape[:1]):
        raise ValueError(f"{head}: target shape mismatch")
    valid = y != -100
    if mask is not None:
        if np.shape(mask) != y.shape:
            raise ValueError(f"{head}: mask shape mismatch")
        valid &= np.asarray(mask, dtype=bool)
    grid = [1.0, *np.geomspace(0.05, 20, 121)]
    if per_label:
        if not np.isfinite(z[valid]).all() or not np.isin(y[valid], range(2)).all():
            raise ValueError(f"{head}: invalid calibration data")
        y_int = y.astype(int)
        temps, per_label_stats = [], {}
        for idx, label in enumerate(HEAD_SPECS[head]["labels"]):
            col_valid = valid[:, idx]
            if not col_valid.any():
                temps.append(1.0)
                per_label_stats[label] = dict(temperature=1.0, n=0, before=None, after=None,
                                              skipped_reason="no_valid_samples")
                continue
            col_z, col_y = z[col_valid, idx], y_int[col_valid, idx]
            if np.unique(col_y).size < 2:
                scores = _binary_scores(col_z, col_y)
                temps.append(1.0)
                per_label_stats[label] = dict(temperature=1.0, n=len(col_y), before=scores, after=scores,
                                              skipped_reason="single_class")
                continue
            t_col = float(min(grid, key=lambda x: _binary_scores(col_z / x, col_y)["nll"]))
            temps.append(t_col)
            per_label_stats[label] = dict(temperature=t_col, n=int(len(col_y)),
                                          before=_binary_scores(col_z, col_y),
                                          after=_binary_scores(col_z / t_col, col_y))
        if not valid.any():
            return dict(temperature=temps, n=0, before=None, after=None, per_label=per_label_stats)
        scaled_after = z / np.asarray(temps, dtype=float)
        return dict(temperature=temps, n=int(valid.sum()),
                    before=_binary_scores(z[valid], y_int[valid]),
                    after=_binary_scores(scaled_after[valid], y_int[valid]),
                    per_label=per_label_stats)
    z, y = z[valid], y[valid]
    if not len(y):
        return dict(temperature=1.0, n=0, before=None, after=None)
    if not np.isfinite(z).all() or not np.isin(y, range(2 if binary else z.shape[1])).all():
        raise ValueError(f"{head}: invalid calibration data")
    y = y.astype(int)

    def scores(t):
        scaled = z / t
        if binary:
            return _binary_scores(scaled, y)
        scaled -= scaled.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(scaled).sum(axis=1))
        nll = log_sum - scaled[np.arange(len(y)), y]
        conf, correct = np.exp(-log_sum), scaled.argmax(axis=1) == y
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = abs(np.bincount(bins, weights=correct - conf)).sum() / len(y)
        return {"nll": float(nll.mean()), "ece": float(ece)}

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


def _aux_binary_metrics(rows, index, label, *, composite_only=False):
    tp = fp = fn = n = 0
    positives = set()
    for r in rows:
        if composite_only and r["is_composite"] is not True:
            continue
        t, p, sid = r["targets"], r["prediction"], r["source_id"]
        if t["aux_mask"][index]:
            actual, positive = t["aux"][index] == 1, p["aux"][label]["value"] == "是"
            n += 1
            tp += int(actual and positive)
            fp += int(not actual and positive)
            fn += int(actual and not positive)
            if actual:
                positives.add(sid)
    return {
        "n": n,
        "positive_sources": len(positives),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _rate(tp, tp + fp)["rate"],
        "recall": _rate(tp, tp + fn)["rate"],
        "f1": _rate(2 * tp, 2 * tp + fp + fn)["rate"] if tp + fn else None,
    }


def _non_composite_delamination(rows):
    valid = [r for r in rows if r["is_composite"] is False and r["targets"]["aux_mask"][1]]
    for r in valid:
        if r["targets"]["aux"][1] != 0 or r["prediction"]["aux"]["界面分离"]["value"] not in ("是", "否"):
            raise ValueError(f'{r["source_id"]}: expected non-composite negative and ungated delamination prediction')
    errors = [r for r in valid if r["prediction"]["aux"]["界面分离"]["value"] == "是"]
    total_sources = len({r["source_id"] for r in valid})
    fp_sources = len({r["source_id"] for r in errors})
    return dict(n=len(valid), fp=len(errors), fpr=_rate(len(errors), len(valid))["rate"],
                fp_sources=fp_sources, total_sources=total_sources,
                source_fpr=_rate(fp_sources, total_sources)["rate"])


def state_metrics(pairs):
    """Rows are true classes, columns are predictions, both in schema order."""
    labels = HEAD_SPECS["state"]["labels"]
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for actual, predicted in pairs:
        if actual != -100:
            matrix[actual, predicted] += 1
    f1 = {label: _rate(2 * int(matrix[i, i]), int(matrix[i].sum() + matrix[:, i].sum()))["rate"]
          for i, label in enumerate(labels)}
    valid = [v for v in f1.values() if v is not None]
    return dict(confusion_matrix=matrix.tolist(), accuracy=_rate(int(matrix.trace()), int(matrix.sum())),
                per_class_f1=f1, macro_f1=sum(valid) / len(valid) if valid else None)


def aggregate_metrics(rows):
    rows = list(rows)
    pre, brittle, ductile, first_lead = [], [], set(), {}
    for r in rows:
        t, p, sid = r["targets"], r["prediction"], r["source_id"]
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
        if r.get("authoritative_mode") == "脆性断裂" and visible is False:
            brittle.append(warned)
        if r.get("authoritative_mode") == "韧性断裂" and r.get("t_frac_post") is not None:
            ductile.add(sid)
            if warned and visible and p["mode"]["value"] == "韧性断裂":
                lead = r["t_frac_post"] - r["t_end"]
                if lead < 0:
                    raise ValueError(f"{sid}: pre-fracture sample after fracture")
                first_lead[sid] = max(lead, first_lead.get(sid, 0))
    labels = HEAD_SPECS["state"]["labels"]
    return {"state": state_metrics((r["targets"]["state"], labels.index(r["prediction"]["state"]["value"]))
                                   for r in rows if r["targets"]["state"] != -100),
            "video_anomaly": _aux_binary_metrics(rows, 0, "视频异常"),
            "post_fracture": {"human_conditioned": _post(rows, False), "end_to_end": _post(rows, True)},
            "pre_fracture": {"warning_accuracy": _rate(sum(pre), len(pre)),
                             "brittle_false_warning_rate": _rate(sum(brittle), len(brittle)),
                             "mean_lead_seconds": float(np.mean(list(first_lead.values()))) if first_lead else None,
                             "warned_ductile_sources": len(first_lead), "eligible_ductile_sources": len(ductile)},
            "delamination": _aux_binary_metrics(rows, 1, "界面分离", composite_only=True),
            "delamination_all": _aux_binary_metrics(rows, 1, "界面分离", composite_only=False),
            "delamination_non_composite": _non_composite_delamination(rows),
            "unclamped": _aux_binary_metrics(rows, 2, "未夹紧"),
            "explosive_fracture": _aux_binary_metrics(rows, 3, "爆炸性断裂")}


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


def _index_timeline(timeline):
    if timeline is None:
        return None
    if isinstance(timeline, dict):
        sources = timeline["sources"] if "sources" in timeline else list(timeline.values())
    else:
        sources = timeline
    return {entry["source_id"]: entry for entry in sources}


def _resolve_is_composite(sid, entry, row):
    if entry is not None:
        if isinstance(entry.get("is_composite"), bool):
            return entry["is_composite"]
        mat = entry.get("material_type")
        if mat in MATERIALS:
            return mat == "复材"
        raise ValueError(f"{sid}: timeline entry missing valid material_type/is_composite")
    val = row.get("is_composite")
    if isinstance(val, bool):
        return val
    mat = row.get("material_type")
    if mat in MATERIALS:
        return mat == "复材"
    return None


def _is_time_visible(observed, spans):
    return not any(a <= observed < b for a, b in spans)


def replay_metrics(rows, frozen, *, timeline=None):
    """Fixed-cadence decisions, grouped by source. Never score input-specific quality as an event."""
    tl = _index_timeline(timeline)
    sources = defaultdict(list)
    runs = set()
    for row in verified_replay(rows, frozen):
        if row.get("stage") != "replay":
            raise ValueError("expected replay rows with a decoded prediction")
        runs.add((row["fold"], row["recent_k"], row.get("recent_window_sec", 2.0), row["step"]))
        sources[row["source_id"]].append(row)
    if len(runs) != 1:
        raise ValueError("score one nonempty fold, cadence and sampling budget at a time")
    seconds = warning_seconds = 0.0
    alarms = warning_alarms = reversals = 0
    groups = {name: dict(eligible=0, missed=0, no_observation=0, delays=[], leads=[])
              for name in ("exact", "range")}
    anom_n = anom_tp = anom_fp = anom_fn = anom_fp_ep = 0
    nc_ticks = nc_fp_ticks = nc_fp_ep = nc_gated = 0
    nc_seconds = 0.0
    nc_total_srcs, nc_fp_srcs = set(), set()
    c_eligible = c_detected = c_missed = c_neg_ticks = c_fp_ticks = c_fp_ep = c_gated = 0
    c_neg_seconds = 0.0
    c_delays = []
    delam_missing_material = False
    for sid, seq in sources.items():
        seq.sort(key=lambda r: r["t_end"])
        ref = seq[0]["reference"]
        high = ref["first_separated"]
        delay = lead = None
        previously_false = warning_false = detected = opportunity = False
        prev_anom_fp = prev_nc_fp = prev_c_fp = False
        entry = None
        if tl is not None:
            if sid not in tl:
                raise ValueError(f"{sid}: missing source in timeline")
            entry = tl[sid]
        is_comp = _resolve_is_composite(sid, entry, seq[0])
        if is_comp is None:
            delam_missing_material = True
        hidden_spans = entry.get("state_unjudgeable_spans", ()) if entry is not None else ()
        delam_onset = entry.get("delamination_start_sec") if entry is not None else None
        c_pos_opp = False
        c_first_pos_t = c_first_det_t = None
        for i, row in enumerate(seq):
            ref = row["reference"]
            end, step = row["t_end"], row["step"]
            if not np.isfinite(step) or step <= 0 or not np.isfinite(end) or (
                    i and abs(end - seq[i - 1]["t_end"] - step) > 1e-8):
                raise ValueError("duplicate or missing replay tick")
            stage = row["prediction"]["stage"]
            aux_pred = row["prediction"].get("aux", {})
            # Video anomaly continuous replay stats using shared reference (cadence/recent_k invariant)
            ref_anom = ref.get("anomaly_now")
            a_val = aux_pred.get("视频异常", {}).get("value")
            if ref_anom in (0, 1) and a_val in ("是", "否"):
                a_actual = ref_anom == 1
                a_pos = a_val == "是"
                anom_n += 1
                anom_tp += int(a_actual and a_pos)
                anom_fp += int(not a_actual and a_pos)
                anom_fn += int(a_actual and not a_pos)
                is_a_fp = (not a_actual) and a_pos
                anom_fp_ep += int(is_a_fp and not prev_anom_fp)
                prev_anom_fp = is_a_fp
            else:
                prev_anom_fp = False
            # Delamination continuous replay stats using shared reference (cadence/recent_k invariant)
            d_val = aux_pred.get("界面分离", {}).get("value")
            ref_delam = ref.get("delamination")
            if is_comp is False:
                if ref_delam in (0, 1):
                    d_valid = True
                elif entry is not None:
                    obs = ref.get("observed", end)
                    d_valid = _is_time_visible(obs, hidden_spans)
                else:
                    d_valid = False
                if d_valid:
                    if d_val not in ("是", "否"):
                        nc_gated += 1
                        prev_nc_fp = False
                    else:
                        nc_ticks += 1
                        nc_seconds += step
                        nc_total_srcs.add(sid)
                        d_pos = d_val == "是"
                        if d_pos:
                            nc_fp_ticks += 1
                            nc_fp_srcs.add(sid)
                            nc_fp_ep += int(not prev_nc_fp)
                        prev_nc_fp = d_pos
                else:
                    prev_nc_fp = False
            elif is_comp is True:
                if ref_delam in (0, 1):
                    if d_val not in ("是", "否"):
                        c_gated += 1
                        prev_c_fp = False
                    else:
                        d_actual = ref_delam == 1
                        d_pos = d_val == "是"
                        if not d_actual:
                            c_neg_ticks += 1
                            c_neg_seconds += step
                            if d_pos:
                                c_fp_ticks += 1
                                c_fp_ep += int(not prev_c_fp)
                            prev_c_fp = d_pos
                        else:
                            prev_c_fp = False
                            c_pos_opp = True
                            if c_first_pos_t is None:
                                c_first_pos_t = end
                            if d_pos and c_first_det_t is None:
                                c_first_det_t = end
                else:
                    prev_c_fp = False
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
        if is_comp is True and c_pos_opp:
            c_eligible += 1
            if c_first_det_t is not None:
                c_detected += 1
                base_t = delam_onset if delam_onset is not None else c_first_pos_t
                c_delays.append(c_first_det_t - base_t)
            else:
                c_missed += 1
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
    if delam_missing_material:
        delam_report = dict(available=False, reason="missing_material_metadata",
                            non_composite=None, composite=None)
    else:
        delam_report = dict(
            available=True,
            non_composite=dict(
                ticks=nc_ticks, seconds=nc_seconds, fp_ticks=nc_fp_ticks, fp_episodes=nc_fp_ep,
                false_alarms_per_minute=60 * nc_fp_ep / nc_seconds if nc_seconds else None,
                fp_sources=len(nc_fp_srcs), total_sources=len(nc_total_srcs),
                source_fpr=_rate(len(nc_fp_srcs), len(nc_total_srcs))["rate"],
                gated_ticks=nc_gated,
            ),
            composite=dict(
                eligible_sources=c_eligible, detected_sources=c_detected, missed_sources=c_missed,
                delays=c_delays, neg_ticks=c_neg_ticks, neg_seconds=c_neg_seconds,
                fp_ticks=c_fp_ticks, fp_episodes=c_fp_ep,
                false_alarms_per_minute=60 * c_fp_ep / c_neg_seconds if c_neg_seconds else None,
                gated_ticks=c_gated,
            ),
        )
    return dict(
        sources=len(sources), false_alarm_episodes=alarms, scored_pre_seconds=seconds,
        false_alarms_per_minute=60 * alarms / seconds if seconds else None,
        false_warning_episodes=warning_alarms, scored_no_warning_seconds=warning_seconds,
        false_warnings_per_minute=60 * warning_alarms / warning_seconds if warning_seconds else None,
        post_detection_reversals=reversals,
        video_anomaly=dict(
            n=anom_n, tp=anom_tp, fp=anom_fp, fn=anom_fn,
            precision=_rate(anom_tp, anom_tp + anom_fp)["rate"],
            recall=_rate(anom_tp, anom_tp + anom_fn)["rate"],
            f1=_rate(2 * anom_tp, 2 * anom_tp + anom_fp + anom_fn)["rate"] if anom_tp + anom_fn else None,
            fp_episodes=anom_fp_ep,
        ),
        delamination=delam_report,
        **groups,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored_jsonl", type=Path)
    parser.add_argument("--replay", type=Path, help="frozen replay.jsonl to check against scored rows")
    parser.add_argument("--timeline", type=Path, help="optional source timeline JSON for replay material grouping")
    args = parser.parse_args()
    tl = json.loads(args.timeline.read_text(encoding="utf-8-sig")) if args.timeline else None
    with args.scored_jsonl.open(encoding="utf-8-sig") as file:
        rows = (json.loads(s) for s in file if s.strip())
        if args.replay:
            with args.replay.open(encoding="utf-8-sig") as frozen:
                result = replay_metrics(rows, (json.loads(s) for s in frozen if s.strip()), timeline=tl)
        else:
            result = aggregate_metrics(rows)
        print(json.dumps(result, ensure_ascii=False))
