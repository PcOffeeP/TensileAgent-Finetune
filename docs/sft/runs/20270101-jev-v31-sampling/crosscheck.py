"""Independent read-only reconciliation of full and diagnostic tables on cub20."""

import csv
import itertools
import json
import math
from collections import Counter, defaultdict

import numpy as np

from script.jev_cls.schema import HEAD_SPECS
from script.jev_sampling.audit import archived
from script.jev_sampling.plan import CONF, CONFIGS, OUT, digest, identity, load, sources


def csv_rows(name):
    p = OUT / "results" / (name + ".csv")
    assert digest(p) == receipt["table_sha256"][p.name]
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def number_equal(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=0)


def bits(row):
    state = row["logits"]["state"]
    return state.index(max(state))


def local_outcome(clip, tf):
    # Reconstruct the two risk sets independently of the scorer.
    candidates = [
        i
        for i, x in enumerate(clip)
        if tf <= x["t_end"] <= tf + 0.5 + 1e-9 and x["reference"]["state"] == "发生断裂"
    ]
    if not candidates:
        return (0, 0, 0, 0, None)
    i = candidates[0]
    can_pair = i > 0 and clip[i - 1]["reference"]["state"] == "未断裂"
    hit = any(bits(clip[j]) == 1 for j in candidates)
    paired = can_pair and bits(clip[i - 1]) == 0 and bits(clip[i]) == 1
    return (1, int(can_pair), int(hit), int(paired), sum(t >= tf for t in clip[i]["frame_timestamps"]))


def phase_check(outcomes):
    detail = csv_rows("P2_detail")
    key = lambda r: (r["source_id"], r["config"], float(r["phase"]))
    assert len(detail) == len(outcomes) == len({key(r) for r in detail}) == 520
    for r in detail:
        n, axes = outcomes[key(r)]
        assert n == int(r["ticks"])
        for fld, expected in zip(
            ("opportunity_05", "eligible_pair", "det_05", "transitions", "post_frames"),
            axes,
            strict=True,
        ):
            assert (int(r[fld]) if r[fld] else None) == expected
    by_id = {s for s, _, _ in outcomes}
    assert len(by_id) == 65
    phase_summary = csv_rows("P2")
    assert len(phase_summary) == len({(r["config"], r["metric"]) for r in phase_summary}) == 8
    for r in phase_summary:
        m = r["config"]
        j = ["det_05", "transitions"].index(r["metric"])
        sides = []
        for phase, n in ((0.0, 306), (0.25, 301)):
            assert sum(outcomes[s, m, phase][0] for s in by_id) == n
            valid = {s: outcomes[s, m, phase][1] for s in by_id if outcomes[s, m, phase][1][j]}
            sides.append(valid)
        common = sides[0].keys() & sides[1].keys()
        assert len(common) == int(r["n"]) == [61, 60][j]
        for i, side in enumerate(sides):
            counts = {
                "eligible": len(side),
                "no_opportunity": 65 - len(side),
                "hits": sum(v[j + 2] for v in side.values()),
                "ge2": sum(v[4] >= 2 for v in side.values()),
                "common_hits": sum(side[s][j + 2] for s in common),
                "common_ge2": sum(side[s][4] >= 2 for s in common),
            }
            assert all(int(r[k + str(i)]) == n for k, n in counts.items())
        diff = Counter(sides[1][s][j + 2] - sides[0][s][j + 2] for s in common)
        assert (diff[1], diff[-1]) == (int(r["gain"]), int(r["loss"]))
        assert number_equal(r["delta"], (diff[1] - diff[-1]) / len(common))


def reported(series, true, tf):
    negs = {i for i, s in enumerate(true) if s == "未断裂"}
    post = [i for i, s in enumerate(true) if s == "发生断裂"]
    predicted = [bits(x) for x in series]
    alarms = {i for i in negs if predicted[i] == 1}
    alarm_runs = sum(i - 1 not in alarms for i in alarms)
    reversals = sum(i + 1 in post and predicted[i] == 1 and predicted[i + 1] != 1 for i in post)
    base = {
        "negative_ticks": len(negs),
        "masked": true.count("无法判断"),
        "fp_ticks": len(alarms),
        "fp_episodes": alarm_runs,
        "reversals_adjacent": reversals,
    }
    if tf is None or not post:
        return base
    times = [series[i]["t_end"] - tf for i in post if predicted[i] == 1]
    first = post[0]
    eligible = series[first]["t_end"] - tf <= 0.500000001 and first - 1 in negs
    short = any(t <= 0.500000001 for t in times)
    base.update(
        transitions=int(eligible and predicted[first - 1 : first + 1] == [0, 1]),
        det_05=int(short),
        det_05_no_prior_tick_fp=int(short and first - 1 not in alarms),
        det_1=int(any(t <= 1.000000001 for t in times)),
        exact_detected=int(bool(times)),
    )
    return base


def indexed(rows, key, expected_size):
    result = {key(row): row for row in rows}
    assert len(result) == len(rows) == expected_size, "duplicate or missing entries"
    return result


def primary_check(rows, exact, folds):
    """Check the ordered family and recompute every reported primary statistic."""
    registered = CONF["primary_comparisons"]
    assert len(registered) == len({tuple(pair) for pair in registered}) == 3
    rest = [[m, "M0"] for m in CONFIGS if m not in ("M0", "M1", "M3", "M6")]
    metrics = ("transitions", "det_05", "det_05_no_prior_tick_fp", "det_1", "exact_detected", "fp_min")
    assert [(r["a"], r["b"], r["metric"]) for r in rows] == [
        (a, b, metric) for a, b in registered + rest for metric in metrics
    ], "comparison matrix or order"
    primary = [r for r in rows if r["p"] or r["holm"]]
    assert [(r["a"], r["b"], r["metric"]) for r in primary] == [
        (a, b, "transitions") for a, b in registered
    ], "primary family"
    assert len(exact) == 62 and Counter(folds[s] for s in exact) == {0: 22, 1: 21, 2: 19}
    for r in primary:
        assert int(r["n"]) == len(exact), "primary denominator"
        diff = {s: values[r["a"]] - values[r["b"]] for s, values in exact.items()}
        gain = sorted(s for s, v in diff.items() if v == 1)
        loss = sorted(s for s, v in diff.items() if v == -1)
        g, lost = len(gain), len(loss)
        assert (g, lost, len(exact) - g - lost) == (int(r["gain"]), int(r["loss"]), int(r["tied"]))
        assert (r["gained"].split(), r["lost"].split()) == (gain, loss)
        assert number_equal(r["delta"], sum(diff.values()) / len(exact))
        rng = np.random.default_rng(20270101)
        boot = np.zeros(10000)
        for fold in range(3):
            d = np.array([diff[s] for s in sorted(diff) if folds[s] == fold])
            assert int(r[f"fold{fold}_n"]) == len(d), "fold denominator"
            assert number_equal(r[f"fold{fold}_delta"], d.mean()), "fold effect"
            boot += d[rng.integers(len(d), size=(10000, len(d)))].sum(axis=1)
        lo, hi = np.quantile(boot / len(exact), [0.025, 0.975])
        assert number_equal(r["lo"], lo) and number_equal(r["hi"], hi), "paired interval"
        n = g + lost
        p = min(
            1.0, sum(math.comb(n, i) / 2**n for i in range(n + 1) if abs(2 * i - n) >= abs(g - lost))
        )
        assert number_equal(r["p"], p)
    ordered = sorted(primary, key=lambda r: float(r["p"]))
    for i, r in enumerate(ordered):
        holm = min(1.0, max((3 - j) * float(t["p"]) for j, t in enumerate(ordered[: i + 1])))
        assert number_equal(r["holm"], holm)
    return len(primary)


def p1_check(plan, raw, detail, summary):
    """Join every pinned source/time/clock before checking the twelve summaries."""
    clocks = CONF["diagnostics"]["P1"]["encoded_times"]
    assert len(set(clocks)) == len(clocks) == 4
    sample = {tuple(item) for item in plan}
    assert len(sample) == len(plan) == 317
    assert len({(s, t) for f, s, t, y in sample}) == 317
    expected = {(*item, c) for item in sample for c in clocks}
    obs = indexed(
        raw,
        lambda r: (r["fold"], r["source_id"], r["t_end"], r["reference"]["state"], r["clock"]),
        1268,
    )
    details = indexed(
        detail, lambda r: (int(r["fold"]), r["source_id"], float(r["t"]), r["truth"], r["clock"]), 1268
    )
    assert set(obs) == set(details) == expected, "P1 sample mismatch"
    summaries = indexed(summary, lambda r: (r["clock"], r["state"]), 12)
    assert set(summaries) == set(itertools.product(clocks, ("all", "未断裂", "发生断裂")))
    grouped = defaultdict(list)
    for fold, s, t, truth, c in sorted(expected):
        k = (fold, s, t, truth, c)
        r, base = obs[k], obs[fold, s, t, truth, "real"]
        assert r["p1"] and r["config"] == "M0" and r["phase"] == 0.0
        assert all(
            r[field] == base[field]
            for field in ("pixels", "frame_indices", "frame_timestamps", "reference")
        )
        ts = r["frame_timestamps"]
        intended = {
            "real": ts,
            "shift_plus_60s": [x + 60 for x in ts],
            "equally_spaced_keep_endpoints": np.linspace(ts[0], ts[-1], 16),
            "synthetic_24fps": [i / 24 for i in range(16)],
        }
        assert len(r["encoded"]) == 16 and np.allclose(r["encoded"], intended[c], atol=1e-9, rtol=0)
        pred = HEAD_SPECS["state"]["labels"][bits(r)]
        feat = {
            "correct": int(pred == truth),
            "flip": int(bits(r) != bits(base)),
            "token_change": int(r["token_sha256"] != base["token_sha256"]),
            "max_diff": max(
                abs(v - w) for v, w in zip(r["logits"]["state"], base["logits"]["state"], strict=True)
            ),
        }
        assert details[k]["pred"] == pred and all(
            number_equal(details[k][name], v) for name, v in feat.items()
        ), "P1 detail"
        for state in ("all", truth):
            grouped[c, state].append((s, feat))
    changes, flips = {}, {}
    for (c, state), row in summaries.items():
        batch = grouped[c, state]
        assert len(batch) == {"all": 317, "未断裂": 248, "发生断裂": 69}[state]
        counts = {
            "ticks": len(batch),
            "sources": len({s for s, _ in batch}),
            "flipped_sources": len({s for s, v in batch if v["flip"]}),
            "correct": sum(v["correct"] for _, v in batch),
            "flips": sum(v["flip"] for _, v in batch),
            "token_changes": sum(v["token_change"] for _, v in batch),
        }
        assert all(int(row[name]) == val for name, val in counts.items()), "P1 stratified counts"
        assert number_equal(
            row["mean_max_diff"], math.fsum(v["max_diff"] for _, v in batch) / len(batch)
        ), "P1 logit difference"
        if state == "all":
            changes[c], flips[c] = counts["token_changes"], counts["flips"]
    return changes, flips


def prior_check(exact, preceding, source_rows):
    counts = {}
    for m, total, continued in (("M0", 6, 4), ("M6", 13, 12)):
        ids = {s for s in exact if preceding[m, s][0]}
        persists = {s for s in ids if preceding[m, s][1]}
        assert (len(ids), len(persists)) == (total, continued), "prior FP or continuation count"
        assert ids == {s for s in exact if source_rows[m, s]["prior"] == "发生断裂"}
        assert persists == {s for s in ids if int(source_rows[m, s]["det_05"])}
        counts[m] = {"prior_fp": len(ids), "continued": len(persists)}
    return counts


def archived_check(by_fold, gross, drift):
    assert len(by_fold) == len(drift) == 3
    assert dict(gross) == dict.fromkeys(HEAD_SPECS, 0), "M0 class changes"
    for f, cell in enumerate(drift):
        assert dict(by_fold[f]) == dict.fromkeys(HEAD_SPECS, 0), "M0 logits differ"
        assert cell == {**by_fold[f], "n": [4730, 5010, 4805][f], "h1_flips": 0}, "M0 archive receipt"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enforce integrity checks")
    manifest = load(OUT / "manifest.json")
    receipt = load(OUT / "results/receipt.json")
    envelope = load(OUT / "dual/assignment.json")
    rid, wid = identity(manifest), identity(envelope)
    assert receipt["run_id"] == rid == envelope["run_id"]
    summary = indexed(csv_rows("summary"), lambda r: r["config"], 9)
    per_source = indexed(csv_rows("sources"), lambda r: (r["config"], r["source_id"]), 783)
    strata = indexed(
        [r for r in csv_rows("strata") if r["group"] == "fold"],
        lambda r: (r["config"], int(r["value"])),
        27,
    )
    source_data = sources()
    old = [archived(f) for f in range(3)]
    counters = defaultdict(Counter)
    exact = {}
    main = Counter()
    bydev = Counter()
    p2, rows, distinct, forward = 0, 0, 0, 0
    maxabs = Counter()
    gross = Counter()
    phase_outcomes = {}
    raw_p1 = []
    prior = {}
    by_fold = [Counter() for _ in range(3)]
    assert rid == "4f34b71696f8ee10209e91af41400439f3fee4503e1f3e195488ebe6569a5af0"
    assert wid == "ff010813971da849a2e277aa45ccc8a4906219c7f313826415b37f86662d7616"
    assert set(source_data) == set(receipt["prediction_sha256"]) == set(envelope["owner"])
    for s, (f, entry) in source_data.items():
        ts = entry["t_frac_post"]
        path = OUT / "predictions" / s / "predictions.jsonl"
        assert digest(path) == receipt["prediction_sha256"][s]
        blocks = defaultdict(list)
        local = defaultdict(list)
        seen = set()
        inputs = set()
        with path.open() as fp:
            for line in fp:
                r = json.loads(line)
                conf = r["config"]
                assert r["fold"] == f and r["source_id"] == s and r["run_id"] == rid
                device = envelope["owner"][s]
                if device == -1:
                    assert "worker_id" not in r and s in envelope["prior"]
                else:
                    assert r["device"] == envelope["devices"][device] and r["worker_id"] == wid
                bydev[device] += 1
                rows += 1
                key = (conf, r["t_end"], r["phase"], r["clock"])
                assert key not in seen
                seen.add(key)
                assert len(r["frame_indices"]) == len(r["frame_timestamps"]) == 16
                assert r["frame_indices"] == sorted(set(r["frame_indices"]))
                assert r["frame_timestamps"] == sorted(set(r["frame_timestamps"]))
                assert r["frame_indices"][-1] == r["end_frame"]
                assert r["reference"]["observed"] == r["frame_timestamps"][-1] <= r["t_end"]
                assert all(math.isfinite(v) for logit in r["logits"].values() for v in logit)
                assert all(len(r["logits"][h]) == len(spec["labels"]) for h, spec in HEAD_SPECS.items())
                forward += conf == r["origin"]
                if r["phase"] == 0 and r["clock"] == "real":
                    blocks[conf].append(r)
                    main[f, conf] += 1
                    inputs.add((r["t_end"], tuple(r["frame_indices"]), tuple(r["frame_timestamps"])))
                    if conf == "M0":
                        reference = old[f].pop((s, r["t_end"]))
                        assert (
                            r["frame_indices"] == reference["frame_indices"]
                            and r["frame_timestamps"] == reference["frame_timestamps"]
                        )
                        for h, vals in r["logits"].items():
                            original = reference["logits"][h]
                            deviation = max(abs(x - y) for x, y in zip(original, vals, strict=True))
                            assert math.isfinite(deviation)
                            maxabs[h] = max(maxabs[h], deviation)
                            by_fold[f][h] = max(by_fold[f][h], deviation)
                            gross[h] += int(
                                (original.index(max(original)) != vals.index(max(vals)))
                                if h != "aux"
                                else any(
                                    (v >= 0) != (t >= 0) for v, t in zip(original, vals, strict=True)
                                )
                            )
                if r["p1"]:
                    assert conf == "M0" and not r["phase"]
                    raw_p1.append(r)
                else:
                    assert r["clock"] == "real"
                if r["phase"]:
                    assert r["phase"] == 0.25 and ts is not None and ts - 1 <= r["t_end"] <= ts + 1.5
                    assert conf in CONF["diagnostics"]["P2"]["settings"]
                    p2 += 1
                if (
                    ts is not None
                    and ts - 1 <= r["t_end"] <= ts + 1.5
                    and r["clock"] == "real"
                    and conf in CONF["diagnostics"]["P2"]["settings"]
                ):
                    local[conf, r["phase"]].append(r)
        distinct += len(inputs)
        if ts is not None:
            for name in CONF["diagnostics"]["P2"]["settings"]:
                for phase in (0.0, 0.25):
                    clip = local[name, phase]
                    assert all(
                        abs(b["t_end"] - a["t_end"] - 0.5) < 1e-8 for a, b in itertools.pairwise(clip)
                    )
                    phase_outcomes[s, name, phase] = len(clip), local_outcome(clip, ts)
        ticks = blocks["M0"]
        true = [r["reference"]["state"] for r in ticks]
        if ts is not None and "发生断裂" in true:
            exact[s] = {}
        for m in CONFIGS:
            assert per_source[m, s]["fold"] == str(f) and int(per_source[m, s]["exact"]) == int(
                s in exact
            )
            series = blocks[m]
            assert all(
                x["t_end"] == y["t_end"] and x["reference"] == y["reference"]
                for x, y in zip(series, ticks, strict=True)
            )
            measured = reported(series, true, ts)
            if s in exact:
                exact[s][m] = measured["transitions"]
                first = true.index("发生断裂")
                assert (
                    first > 0
                    and true[first - 1] == "未断裂"
                    and 0 <= series[first]["t_end"] - ts <= 0.5 + 1e-9
                )
                prior[m, s] = (bits(series[first - 1]) == 1, measured["det_05"])
            for k, v in measured.items():
                assert number_equal(per_source[m, s][k], v), (s, m, k)
            counters[m, f].update(measured)
    for m in CONFIGS:
        all_folds = Counter()
        for f in range(3):
            assert main[f, m] == [4730, 5010, 4805][f]
            all_folds.update(counters[m, f])
            for k, v in counters[m, f].items():
                assert number_equal(strata[m, f][k], v), (f, m, k)
        for k, v in all_folds.items():
            assert number_equal(summary[m][k], v), (m, k)
    for k, v in CONF["baseline_M0"].items():
        assert number_equal(summary["M0"][k], v)
    assert len(exact) == 62 and not any(old)
    primary_n = primary_check(csv_rows("contrasts"), exact, {k: v[0] for k, v in source_data.items()})
    prior_counts = prior_check(exact, prior, per_source)
    archived_check(by_fold, gross, receipt["M0_vs_archived"])
    changes, clocks = p1_check(manifest["p1"], raw_p1, csv_rows("P1_detail"), csv_rows("P1"))
    p1 = len(manifest["p1"])
    phase_check(phase_outcomes)
    assert rows == 133060 == receipt["rows"] == manifest["total"]
    assert distinct == 126035 == receipt["main_forwards"] == manifest["distinct"]
    assert forward == receipt["forwards"] == 128175
    assert dict(bydev) == {-1: 8597, 0: 62226, 1: 62237}
    assert (
        digest(OUT / "results/receipt.json")
        == "721adb0b788fa51470caa198ffc122be86e1657b5cbb14b2e51715a6cbc63083"
    )
    assert (
        digest(OUT / "dual/devices.json")
        == "2f4a4b7449dd7e0bc50b518e40b8b2c835852e22205d4ee06ea4c8fa81604ecd"
    )
    assert p1 == 317 and p2 == 1204
    print(
        json.dumps(
            {
                "status": "cross_check_ok",
                "run_id": rid,
                "worker_id": wid,
                "sources": len(source_data),
                "rows": rows,
                "main_inputs": sum(main.values()),
                "distinct": distinct,
                "forwards": forward,
                "p1_sets": p1,
                "p2_shifted_rows": p2,
                "m0_max_abs": dict(maxabs),
                "m0_class_changes": dict(gross),
                "assignment_rows": dict(bydev),
                "fold_config_cells": len(main),
                "source_config_cells": len(per_source),
                "primary_pairs": primary_n,
                "prior_false_alarms": prior_counts,
                "p1_detail_rows": len(raw_p1),
                "p2_source_phase_cells": len(phase_outcomes),
                "p1_token_changes": dict(changes),
                "p1_flips": dict(clocks),
                "receipt_sha256": digest(OUT / "results/receipt.json"),
                "device_sha256": digest(OUT / "dual/devices.json"),
            },
            indent=2,
        )
    )
