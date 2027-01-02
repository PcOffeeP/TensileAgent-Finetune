"""Strict final join. Receipts, data checksums and tables are published together."""
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import tempfile

from script.checks.output_guard import assert_safe_output_path
from .audit import archived
from .metrics import (aggregate, check_series, comparisons, endpoint, interactions, label,
                      phase_tables, source_metrics)
from .plan import (CLOCKS, CONF, CONFIGS, OUT, P2, check, compact, digest, identity, local_tick,
                   main_tick, sources)
from .replay import expected_rows, read_source


def csv_file(folder, name, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (folder/(name+".csv")).open("x", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        w.writerows(rows)


def group_results(rows, *, step=.5):
    for field in ("fold", "material", "event", "duration_class"):
        for value in sorted({r[field] for r in rows}):
            group = [r for r in rows if r[field] == value]
            yield dict(config=rows[0]["config"], group=field, value=value, **aggregate(group, step=step))


def p1_details(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["p1"]:
            groups[r["t_end"]][r["clock"]] = r
    for t, group in groups.items():
        check(set(group) == set(CLOCKS), "P1 membership")
        real = group["real"]
        for clock, r in group.items():
            true = r["reference"]["state"]
            diffs = [abs(x-y) for x,y in zip(real["logits"]["state"], r["logits"]["state"], strict=True)]
            yield dict(source_id=r["source_id"], fold=r["fold"], t=t, truth=true, clock=clock,
                       pred=label(r), correct=int(label(r) == true), flip=int(label(r) != label(real)),
                       token_change=int(r["token_sha256"] != real["token_sha256"]), max_diff=max(diffs))


def p1_table(rows):
    for clock in CLOCKS:
        for state in ["all"] + sorted({r["truth"] for r in rows}):
            part = [r for r in rows if r["clock"] == clock and state in ("all", r["truth"])]
            yield dict(clock=clock, state=state, ticks=len(part), sources=len({r["source_id"] for r in part}),
                       flipped_sources=len({r["source_id"] for r in part if r["flip"]}),
                       flips=sum(r["flip"] for r in part), token_changes=sum(r["token_change"] for r in part),
                       mean_max_diff=sum(r["max_diff"] for r in part)/len(part),
                       correct=sum(r["correct"] for r in part))


def baseline(row):
    for k, v in CONF["baseline_M0"].items():
        check(math.isclose(row[k], v, rel_tol=0, abs_tol=1e-10), f"M0 {k} {row[k]} != {v}")


def score(run, videos):
    rid, entries = identity(run), sources()
    dst = assert_safe_output_path(OUT/"results")
    check(not dst.exists(), "results already sealed")
    pred = OUT/"predictions"
    check({p.name for p in pred.iterdir() if not p.name.startswith(".")} == entries.keys(), "shard set")
    by_config, phases, band, files = defaultdict(dict), defaultdict(dict), defaultdict(Counter), {}
    clock_rows, cases, phase_rows = [], [], []
    old = [archived(f) for f in range(3)]
    drift = [Counter() for _ in range(3)]
    total = forwards = main_forwards = 0
    for s, (f, e) in entries.items():
        rows = read_source(pred/s, expected_rows(s, entries, videos, run), rid)
        files[s] = digest(pred/s/"predictions.jsonl")
        total += len(rows)
        forwards += sum(r["origin"] == r["config"] for r in rows)
        main_forwards += sum(r["origin"] == r["config"] and main_tick(r) for r in rows)
        clock_rows.extend(p1_details(rows))
        tf = e["t_frac_post"]
        for m in CONFIGS:
            seq = [r for r in rows if main_tick(r) and r["config"] == m]
            result, local_bands = source_metrics(seq, e)
            result["duration_class"] = ">=180s" if e["duration_sec"] >= 180 else "<180s"
            by_config[m][s] = result
            for (kind, value), counts in local_bands.items():
                band[m,kind,value].update(counts)
            if m == "M0":
                for r in seq:
                    ref = old[f].pop((s,r["t_end"]))
                    drift[f]["n"] += 1
                    for h, v in r["logits"].items():
                        d = max(abs(a-b) for a,b in zip(v, ref["logits"][h], strict=True))
                        drift[f][h] = max(drift[f][h], d)
                    drift[f]["h1_flips"] += int(label(ref) != label(r))
            if tf is None:
                continue
            for r in seq:
                if tf-1 <= r["t_end"] <= tf+1.5:
                    cases.append(dict(source_id=s, fold=f, config=m, tf=tf, t=r["t_end"], dt=r["t_end"]-tf,
                                      truth=r["reference"]["state"], prediction=label(r),
                                      post=sum(t>=tf for t in r["frame_timestamps"]),
                                      indices=" ".join(map(str,r["frame_indices"])),
                                      state_logits=" ".join(map(str,r["logits"]["state"]))))
            if m in P2:
                for phase in (0., .25):
                    clip = [r for r in rows if r["config"] == m and r["phase"] == phase and local_tick(r,tf)]
                    if clip:
                        check_series(clip)
                    data = dict(fold=f, source_id=s, config=m, phase=phase, ticks=len(clip), **endpoint(clip, tf))
                    phases[m,phase][s] = data
                    phase_rows.append(data)
    check(total == run["total"] and main_forwards == run["distinct"] and not any(old), "incomplete")
    check(len(clock_rows) == len(run["p1"])*4, "P1 count")
    totals, strata, per_source = [], [], []
    for m in CONFIGS:
        values = list(by_config[m].values())
        per_source.extend(values)
        summary = aggregate(values)
        check(summary["ticks"] == 14545 and summary["sources"] == 87 and summary["exact"] == 62
              and summary["eligible_pair"] == 62 and summary["opportunity_05"] == 62, "endpoints")
        check(all(summary[k] == CONFIGS[m][k] for k in ("first_ge2", "first_ge3")), "coverage drift")
        if m == "M0":
            baseline(summary)
        totals.append(dict(config=m, **summary))
        strata.extend(group_results(values))
    stage = Path(tempfile.mkdtemp(dir=OUT, prefix=".tables-"))
    csv_file(stage, "summary", totals)
    csv_file(stage, "strata", strata)
    csv_file(stage, "sources", per_source)
    csv_file(stage, "negative_bands", (dict(config=m,kind=k,band=v,**c) for (m,k,v),c in band.items()))
    csv_file(stage, "contrasts", comparisons(by_config))
    csv_file(stage, "interaction", interactions(by_config))
    csv_file(stage, "P1", p1_table(clock_rows))
    csv_file(stage, "P1_detail", clock_rows)
    csv_file(stage, "P2", phase_tables(phases))
    csv_file(stage, "P2_detail", phase_rows)
    csv_file(stage, "event_windows", cases)
    receipt = dict(run_id=rid, rows=total, forwards=forwards, main_forwards=main_forwards,
                   M0_vs_archived=drift, prediction_sha256=files, pilot=digest(OUT/"pilot.json"),
                   table_sha256={p.name:digest(p) for p in stage.iterdir()})
    (stage/"receipt.json").write_text(compact(receipt)+"\n")
    stage.rename(dst)
    print("SCORE_OK", total, digest(dst/"receipt.json"), flush=True)
