"""Regression checks for the read-only reconciliation of TA-V31-9-M0-M8-20270101."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from runpy import run_path

import pytest

REPORT = Path(__file__).resolve().parents[1] / "docs/sft/runs/20270101-jev-v31-sampling"
CHECKS = run_path(str(REPORT / "crosscheck.py"))
VERIFY = run_path(str(REPORT / "verify_delivery.py"))
INTACT, POST, MASKED = "未断裂", "发生断裂", "无法判断"


def tick(t, truth, guess):
    return {
        "reference": {"state": truth},
        "t_end": t,
        "frame_timestamps": [t - 0.05, t],
        "logits": {"state": [float(guess == i) for i in range(3)]},
    }


@pytest.mark.parametrize(
    ("seq", "expected"),
    [
        ([], (0, 0, 0, 0, None)),
        ([tick(0.6, INTACT, 0), tick(1.1, POST, 1)], (1, 1, 1, 1, 2)),
        ([tick(0.6, INTACT, 2), tick(1.1, POST, 1)], (1, 1, 1, 0, 2)),
        ([tick(1.0, POST, 1)], (1, 0, 1, 0, 1)),
        ([tick(1.1, MASKED, 0), tick(1.6, POST, 1)], (0, 0, 0, 0, None)),
        ([tick(0.5, INTACT, 0), tick(1, POST, 0), tick(1.5, POST, 1)], (1, 1, 1, 0, 1)),
    ],
)
def test_phase_reconciliation_uses_first_eligible_pair(seq, expected):
    assert CHECKS["local_outcome"](seq, 1.0) == expected


@pytest.mark.parametrize(("prior", "clean", "transition"), [(0, 1, 1), (1, 0, 0), (2, 1, 0)])
def test_reconciliation_separates_adjacent_fp_and_abstention(prior, clean, transition):
    seq = [tick(0.6, INTACT, prior), tick(1.1, POST, 1)]
    result = CHECKS["reported"](seq, [INTACT, POST], 1.0)
    assert result["det_05"] == result["det_1"] == result["exact_detected"] == 1
    assert result["det_05_no_prior_tick_fp"] == clean
    assert result["transitions"] == transition


def test_masked_gaps_split_alarm_episodes_and_reversals():
    truth = [INTACT, INTACT, MASKED, INTACT, POST, MASKED, POST, POST, POST]
    guess = [1, 1, 1, 1, 1, 1, 2, 1, 0]
    seq = [tick(0.6 + i / 2, t, guess[i]) for i, t in enumerate(truth)]
    result = CHECKS["reported"](seq, truth, 2.5)
    assert result["negative_ticks"] == result["fp_ticks"] == 3
    assert result["fp_episodes"] == result["masked"] == 2
    assert result["reversals_adjacent"] == 1


def table(name):
    with (REPORT / "results" / f"{name}.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture()
def matched():
    exact, folds, prior, lookup = defaultdict(dict), {}, {}, {}
    for row in table("sources"):
        if row["exact"] != "1":
            continue
        s, m = row["source_id"], row["config"]
        exact[s][m] = int(row["transitions"])
        folds[s] = int(row["fold"])
        prior[m, s] = (row["prior"] == POST, int(row["det_05"]))
        lookup[m, s] = row
    return exact, folds, prior, lookup


@pytest.mark.parametrize(
    "error", ["duplicate", "reorder", "n", "fold0_n", "fold1_delta", "gained", "hi"]
)
def test_primary_matrix_rejects_substitutions_and_mistyped_counts(matched, error):
    exact, folds, _, _ = matched
    rows = table("contrasts")
    assert CHECKS["primary_check"](rows, exact, folds) == 3
    if error == "duplicate":
        rows[12] = rows[0].copy()
    elif error == "reorder":
        rows[0], rows[6] = rows[6], rows[0]
    else:
        rows[0][error] = "65"
    with pytest.raises(AssertionError):
        CHECKS["primary_check"](rows, exact, folds)


def test_all_prior_false_alarms_vs_continuations(matched):
    exact, _, prior, lookup = matched
    assert CHECKS["prior_check"](exact, prior, lookup) == {
        "M0": {"prior_fp": 6, "continued": 4},
        "M6": {"prior_fp": 13, "continued": 12},
    }
    prior["M6", "video_0091"] = (True, 1)
    with pytest.raises(AssertionError, match="continuation count"):
        CHECKS["prior_check"](exact, prior, lookup)
    prior["M6", "video_0091"] = (False, 0)
    with pytest.raises(AssertionError, match="prior FP"):
        CHECKS["prior_check"](exact, prior, lookup)


@pytest.fixture()
def p1_case():
    # Use the registered sample IDs with synthetic logits only for fault injection.
    plan = json.loads((REPORT / "manifest.json").read_bytes())["p1"]
    ts = [i / 30 for i in range(16)]
    raw, details, summary = [], [], []
    clocks = {
        "real": ts,
        "shift_plus_60s": [x + 60 for x in ts],
        "equally_spaced_keep_endpoints": ts,
        "synthetic_24fps": [i / 24 for i in range(16)],
    }
    for c, encoded in clocks.items():
        shift = c == "shift_plus_60s"
        predicted = POST if shift else INTACT
        for f, s, t, y in plan:
            raw.append(
                {
                    "fold": f,
                    "source_id": s,
                    "t_end": t,
                    "reference": {"state": y},
                    "clock": c,
                    "pixels": "same",
                    "frame_indices": list(range(16)),
                    "frame_timestamps": ts,
                    "encoded": encoded,
                    "config": "M0",
                    "phase": 0.0,
                    "p1": True,
                    "token_sha256": c,
                    "logits": {"state": [0.0, 1.0, 0.0] if shift else [1.0, 0.0, 0.0]},
                }
            )
            details.append(
                {
                    "fold": f,
                    "source_id": s,
                    "t": t,
                    "truth": y,
                    "clock": c,
                    "pred": predicted,
                    "correct": int(predicted == y),
                    "flip": int(shift),
                    "token_change": int(c != "real"),
                    "max_diff": int(shift),
                }
            )
        for state, n, sources in (("all", 317, 84), (POST, 69, 69), (INTACT, 248, 84)):
            correct = (69 if shift else 248) if state == "all" else (n if state == predicted else 0)
            summary.append(
                {
                    "clock": c,
                    "state": state,
                    "ticks": n,
                    "sources": sources,
                    "correct": correct,
                    "flipped_sources": sources if shift else 0,
                    "flips": n if shift else 0,
                    "token_changes": n if c != "real" else 0,
                    "mean_max_diff": int(shift),
                }
            )
    return plan, raw, details, summary


def test_all_p1_cells_and_groups_are_accepted(p1_case):
    changes, flips = CHECKS["p1_check"](*p1_case)
    assert flips["shift_plus_60s"] == 317 and changes["synthetic_24fps"] == 317


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "wrong_correct",
        "logit",
        "missing_detail",
        "duplicate_detail",
        "wrong_detail",
        "clock",
        "sample",
    ],
)
def test_p1_receipt_rejects_missing_or_corrupt_rows(p1_case, fault):
    plan, raw, details, summary = p1_case
    if fault == "missing":
        summary.pop(3)
    elif fault == "duplicate":
        summary[3] = summary[0].copy()
    elif fault == "wrong_correct":
        summary[4]["correct"] = 68
    elif fault == "logit":
        summary[3]["mean_max_diff"] = 0.5
    elif fault == "missing_detail":
        details.pop()
    elif fault == "duplicate_detail":
        details[0] = details[1].copy()
    elif fault == "wrong_detail":
        details[0]["max_diff"] = 1.0
    elif fault == "clock":
        raw[-1]["clock"] = "real"
    else:
        plan[0][2] += 0.2
    with pytest.raises(AssertionError):
        CHECKS["p1_check"](plan, raw, details, summary)


@pytest.mark.parametrize(
    "fault", ["class", "drift", "missing", "diagnostics", "counts", "score", "head_missing"]
)
def test_receipt_mismatch_fails_closed(fault):
    result = json.loads((REPORT / "crosscheck.json").read_bytes())
    score = json.loads((REPORT / "results/receipt.json").read_bytes())
    VERIFY["verify_crosscheck"](result, score)
    if fault == "class":
        result["m0_class_changes"]["mode"] = 1
    elif fault == "drift":
        result["m0_max_abs"]["aux"] = 1e-9
    elif fault == "missing":
        result.pop("p2_source_phase_cells")
    elif fault == "diagnostics":
        result["p1_flips"]["synthetic_24fps"] = 0
    elif fault == "counts":
        result["source_config_cells"] = 782
    elif fault == "head_missing":
        result["m0_class_changes"].pop("state")
    else:
        score["M0_vs_archived"][1]["site"] = 0.15
    with pytest.raises(ValueError):
        VERIFY["verify_crosscheck"](result, score)


def test_raw_m0_drift_prevents_successful_reconciliation():
    score = json.loads((REPORT / "results/receipt.json").read_bytes())
    z = dict.fromkeys(("state", "mode", "site", "aux"), 0)
    by_fold = [z.copy() for _ in range(3)]
    CHECKS["archived_check"](by_fold, z, score["M0_vs_archived"])
    with pytest.raises(AssertionError, match="class changes"):
        CHECKS["archived_check"](by_fold, {**z, "mode": 1}, score["M0_vs_archived"])
    by_fold[1]["aux"] = 1e-9
    with pytest.raises(AssertionError, match="logits differ"):
        CHECKS["archived_check"](by_fold, z, score["M0_vs_archived"])
