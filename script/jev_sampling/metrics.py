"""Source-level endpoints, paired inference and phase diagnostics."""
from collections import Counter, defaultdict
from math import comb
import statistics
import numpy as np

from script.jev_cls.schema import HEAD_SPECS
from script.streaming_data.derive_labels import derive_streaming_target
from .plan import BR, IN, UN, CONF, CONFIGS, P2, check, opportunity


def label(r, h="state"):
    return HEAD_SPECS[h]["labels"][int(np.argmax(r["logits"][h]))]


def rate(n, d):
    return n/d if d else None


def episodes(flags):
    return sum(x and (i == 0 or not flags[i-1]) for i, x in enumerate(flags))


def endpoint(seq, tf):
    i, pair = opportunity(seq, tf)
    has = i is not None
    det = has and any(r["reference"]["state"] == BR and label(r) == BR and 0 <= r["t_end"]-tf <= .5+1e-9
                      for r in seq)
    n = sum(t >= tf for t in seq[i]["frame_timestamps"]) if has else None
    prior = label(seq[i-1]) if has and i else None
    return dict(opportunity_05=int(has), eligible_pair=int(pair), det_05=int(det),
                det_05_no_prior_tick_fp=int(det and not (pair and prior == BR)),
                transitions=int(pair and prior == IN and label(seq[i]) == BR),
                prior=prior, first=label(seq[i]) if has else None, post_frames=n,
                first_tick=seq[i]["t_end"] if has else None)


def key(r):
    return r["fold"], r["source_id"], r["config"], r["phase"], r["clock"]


def check_series(seq, *, configs=CONFIGS, step=.5):
    check(seq and len({key(r) for r in seq}) == 1, "mixed sequence")
    c = configs[seq[0]["config"]]
    check(all(r["recent_k"] == c["recent_k"] and r["recent_window_sec"] == c["recent_window_sec"]
              and r["step"] == step and r["clock"] == "real" for r in seq), "wrong clock or window")
    check(all(abs(b["t_end"]-a["t_end"]-step) < 1e-8 for a, b in zip(seq, seq[1:])), "gap")


def source_metrics(seq, e, *, configs=CONFIGS, step=.5):
    check_series(seq, configs=configs, step=step)
    r0 = seq[0]
    check(r0["phase"] == 0 and r0["source_id"] == e["source_id"], "not main")
    high = r0["reference"]["first_separated"]
    exact = e["t_frac_post"] is not None
    bounded = not exact and high is not None
    refs = [r["reference"] for r in seq]
    pred = [label(r) for r in seq]
    neg = [r["state"] == IN for r in refs]
    post = [i for i, r in enumerate(refs) if r["state"] == BR]
    alarms = [p == BR and n for p, n in zip(pred, neg)]
    delays = [seq[i]["t_end"]-high for i in post if pred[i] == BR]
    info = endpoint(seq, high) if exact else endpoint([], 0)
    interval = endpoint(seq, high) if bounded else endpoint([], 0)
    n = sum(neg)
    changes = [(i, j) for i, j in zip(post, post[1:]) if pred[i] == BR and pred[j] != BR]
    data = dict(config=r0["config"], fold=r0["fold"], source_id=e["source_id"], material=e["material_type"],
                duration=e["duration_sec"], event="exact" if exact else "range" if bounded else e["source_state"],
                event_time=high, ticks=len(seq), negative_ticks=n, fp_ticks=sum(alarms),
                fp_episodes=episodes(alarms), fp_min=rate(60*episodes(alarms), n*step),
                exact_all=int(exact), exact=int(exact and bool(post)), no_post_opportunity=int(exact and not post),
                range_all=int(bounded), range=int(bounded and bool(post)), range_detected=int(bounded and bool(delays)),
                range_no_post=int(bounded and not post), range_opportunity_05=interval["opportunity_05"],
                range_opportunity_1=int(bounded and any(seq[i]["t_end"]-high <= 1+1e-9 for i in post)),
                range_det_05=interval["det_05"], range_det_1=int(bounded and any(d <= 1+1e-9 for d in delays)),
                range_delay=delays[0] if bounded and delays else None,
                exact_detected=int(exact and bool(delays)), det_1=int(exact and any(d <= 1+1e-9 for d in delays)),
                delay=delays[0] if delays else None, reversals_adjacent=sum(j == i+1 for i, j in changes),
                reversals_skip_mask=len(changes), masked=sum(r["state"] == UN for r in refs),
                masked_called=sum(r["state"] == UN and p == BR for r, p in zip(refs, pred)),
                abstain=sum(p == UN for p in pred), **info)
    counts, bands, hist_gap = Counter(), defaultdict(Counter), []
    warn_fp, leads = [], []
    for i, row in enumerate(seq):
        ref = refs[i]
        observed = ref["observed"]
        target = derive_streaming_target(e, observed, [observed])
        check(ref["state"] == target["head_state"], "bad reference")
        counts["global_equivalent_ticks"] += int(row["global_equivalent"])
        if row["history_n"] >= 2:
            gap = np.diff(row["frame_timestamps"][:row["history_n"]])
            hist_gap.append(float(np.mean(gap)))
        mode, site = label(row, "mode"), label(row, "site")
        warning = pred[i] == IN and (mode != UN or site != UN)
        w = target["is_pre_fracture_warning"]
        warn_fp.append(neg[i] and w is False and warning)
        if neg[i] and w is True and warning and high is not None:
            leads.append(high-row["t_end"])
        counts["warning_n"] += int(w is True)
        counts["warning_tp"] += int(w is True and warning)
        counts["warning_neg"] += int(neg[i] and w is False)
        if ref["state"] == BR or w is True:
            prefix = "post" if ref["state"] == BR else "warning"
            for head, guess in (("mode", mode), ("site", site)):
                true = target["head_"+head]
                valid = true not in (-100, UN)
                counts[f"{prefix}_{head}_n"] += int(valid)
                counts[f"{prefix}_{head}_ok"] += int(valid and guess == true)
                counts[f"{prefix}_{head}_un"] += int(valid and guess == UN)
        for j, h in enumerate(("anomaly", "delam", "unclamped", "explosive")):
            # All three pinned checkpoints have positive temperatures and threshold 0.5.
            if not target["aux_mask"][j]:
                continue
            truth, positive = target["head_aux"][j], row["logits"]["aux"][j] >= 0
            if j == 1 and not e["is_composite"]:
                h = "noncomp_delam"
            counts[h+"_n"] += 1
            counts[h+"_tp"] += int(truth and positive)
            counts[h+"_fp"] += int(not truth and positive)
            counts[h+"_fn"] += int(truth and not positive)
        if neg[i]:
            time = row["t_end"]
            lead = high-time if high is not None else None
            for kind, group in (
                ("warning", str(w)), ("elapsed_s", "<10" if time < 10 else "10-60" if time < 60 else ">=60"),
                ("to_upper_s", "none" if lead is None else "<=1" if lead <= 1 else "1-5" if lead <= 5 else ">5"),
                ("anomaly", str(ref["anomaly_now"]) if target["aux_mask"][0] else "masked")):
                x = bands[kind, group]
                x["negative_ticks"] += 1
                x["fp_ticks"] += int(alarms[i])
                x["starts"] += int(alarms[i] and (not i or not alarms[i-1]))
    data.update(counts)
    data.update(hist_gap=statistics.mean(hist_gap) if hist_gap else None, hist_gap_ticks=len(hist_gap),
                warn_fp=sum(warn_fp), warn_fp_episodes=episodes(warn_fp),
                first_warning_lead=leads[0] if leads else None,
                delam_detected=int(counts["delam_tp"] > 0), delam_eligible=int(counts["delam_tp"]+counts["delam_fn"] > 0))
    return data, bands


def aggregate(rows, *, step=.5):
    out = Counter()
    for r in rows:
        out.update({k: v for k, v in r.items() if type(v) is int and k not in ("fold", "post_frames")})
    mins = [r["fp_min"] for r in rows if r["fp_min"] is not None]
    ds = [r["delay"] for r in rows if r["exact_detected"]]
    ranges = [r["range_delay"] for r in rows if r["range_detected"]]
    gaps = [r["hist_gap"] for r in rows if r["hist_gap"] is not None]
    for k in ("anomaly", "delam", "unclamped", "explosive", "noncomp_delam"):
        tp, fp, fn = (out[k+"_"+x] for x in ("tp", "fp", "fn"))
        out[k+"_f1"] = rate(2*tp, 2*tp+fp+fn)
    return dict(out, sources=len(rows), negative_sources=len(mins),
                fp_min_source_macro=statistics.mean(mins) if mins else None,
                fp_min_micro=rate(out["fp_episodes"]*60, out["negative_ticks"]*step),
                median_delay=statistics.median(ds) if ds else None,
                range_median_delay=statistics.median(ranges) if ranges else None,
                gap_macro=statistics.mean(gaps) if gaps else None, gap_sources=len(gaps),
                first_ge2=sum((r["post_frames"] or 0) >= 2 for r in rows),
                first_ge3=sum((r["post_frames"] or 0) >= 3 for r in rows))


def mcnemar(gain, loss):
    n = gain+loss
    return min(1., 2*sum(comb(n, j) for j in range(min(gain, loss)+1)) / 2**n)


def holm(p):
    out = [0.]*len(p)
    prev = 0.
    for rank, idx in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        prev = min(1., max(prev, (len(p)-rank)*p[idx]))
        out[idx] = prev
    return out


def paired(a, b, metric):
    check(a.keys() == b.keys() and bool(a), "pair mismatch")
    ids = sorted(a)
    check(all(a[s]["fold"] == b[s]["fold"] for s in ids), "fold mismatch")
    delta = np.array([a[s][metric]-b[s][metric] for s in ids], dtype=float)
    rng = np.random.default_rng(20270101)
    sums = np.zeros(10000)
    out = {}
    for f in range(3):
        z = delta[[a[s]["fold"] == f for s in ids]]
        if len(z):
            sums += rng.choice(z, (10000, len(z)), replace=True).sum(axis=1)
        out[f"fold{f}_delta"] = float(z.mean()) if len(z) else None
        out[f"fold{f}_n"] = len(z)
    lo, hi = np.percentile(sums/len(ids), [2.5, 97.5])
    gain, loss = int(sum(delta > 0)), int(sum(delta < 0))
    return dict(metric=metric, n=len(ids), delta=float(delta.mean()), lo=float(lo), hi=float(hi),
                gain=gain, loss=loss, tied=len(ids)-gain-loss,
                gained=" ".join(s for s,v in zip(ids, delta) if v>0),
                lost=" ".join(s for s,v in zip(ids, delta) if v<0), **out)


def comparisons(by_config):
    tests, primary = [], []
    for a, b in CONF["primary_comparisons"] + [[m, "M0"] for m in CONFIGS if m not in ("M0","M1","M3","M6")]:
        for metric in ("transitions", "det_05", "det_05_no_prior_tick_fp", "det_1", "exact_detected", "fp_min"):
            def subset(m):
                return {s: r for s,r in by_config[m].items() if (r["fp_min"] is not None if metric=="fp_min" else r["exact"])}
            row = dict(a=a, b=b, **paired(subset(a), subset(b), metric))
            if metric == "transitions" and [a, b] in CONF["primary_comparisons"]:
                row["p"] = mcnemar(row["gain"], row["loss"])
                primary.append(row)
            tests.append(row)
    check(len(primary) == 3, "primary family")
    for row, p in zip(primary, holm([r["p"] for r in primary])):
        row["holm"] = p
    return tests


def interactions(by_config):
    # Difference (8 recent - 4 recent) at shorter window minus that at 2 seconds.
    for eight, four, window in (("M7","M5",1), ("M8","M6",.5)):
        def contrast(a,b):
            return {s: dict(fold=r["fold"], diff=r["transitions"]-by_config[b][s]["transitions"])
                    for s,r in by_config[a].items() if r["exact"]}
        yield dict(short_s=window, expression=f"({eight}-{four})-(M3-M0)",
                   **paired(contrast(eight,four), contrast("M3","M0"), "diff"))


def phase_tables(by_phase, *, configs=None, phase_offset=.25):
    # Only the original TA-V31-9 experiment has pinned phase denominators.
    for name in (P2 if configs is None else configs):
        for m, flag, expected in (("det_05","opportunity_05",61), ("transitions","eligible_pair",60)):
            groups = [by_phase[name,p] for p in (0., phase_offset)]
            size = len(groups[0])
            check(groups[0].keys() == groups[1].keys() and (configs is not None or size == 65), "phase pool")
            valid = [{s: r for s,r in group.items() if r[flag]} for group in groups]
            common = valid[0].keys() & valid[1].keys()
            check(configs is not None or len(common) == expected, "common denominator")
            x,y = [{s:d[s] for s in common} for d in valid]
            stats = paired(y, x, m) if common else dict(metric=m, n=0)
            for i, d in enumerate(valid):
                stats.update({k+str(i):v for k,v in dict(
                    eligible=len(d), no_opportunity=size-len(d), hits=sum(r[m] for r in d.values()),
                    common_hits=sum(d[s][m] for s in common),
                    ge2=sum(r["post_frames"]>=2 for r in d.values()),
                    common_ge2=sum(d[s]["post_frames"]>=2 for s in common)).items()})
            yield dict(config=name, **stats)
