"""Integrity check of the frozen tables, manifests, source hashes and optional GPFS shards.

Run from the repository with Python 3.11+. Does not load models, video or labels.
No copying or rewriting. The check is specific to TA-V31-9-M0-M8-20270101.
"""

import argparse
import json
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = (HERE / "../../../..").resolve()
RUN = "4f34b71696f8ee10209e91af41400439f3fee4503e1f3e195488ebe6569a5af0"
WORKER = "ff010813971da849a2e277aa45ccc8a4906219c7f313826415b37f86662d7616"
SCORE_SHA = "721adb0b788fa51470caa198ffc122be86e1657b5cbb14b2e51715a6cbc63083"
DEVICES_SHA = "2f4a4b7449dd7e0bc50b518e40b8b2c835852e22205d4ee06ea4c8fa81604ecd"
LIVE = Path("/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/TA-V31-9-M0-M8-20270101")
CSV = {
    name + ".csv"
    for name in (
        "summary",
        "strata",
        "sources",
        "negative_bands",
        "contrasts",
        "interaction",
        "P1",
        "P1_detail",
        "P2",
        "P2_detail",
        "event_windows",
    )
}


def require(v, msg):
    if not v:
        raise ValueError(msg)


def key(d):
    return sha256(
        json.dumps(
            d, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def digest(path):
    require(path.is_file() and not path.is_symlink(), str(path))
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify_crosscheck(report, tables):
    """Check all fields of the independent receipt against the pinned experiment."""
    zero = dict.fromkeys(("state", "mode", "site", "aux"), 0)
    require(
        tables["M0_vs_archived"] == [{**zero, "n": n, "h1_flips": 0} for n in (4730, 5010, 4805)],
        "M0 discrepancy in score receipt",
    )
    expected = {
        "status": "cross_check_ok",
        "run_id": RUN,
        "worker_id": WORKER,
        "sources": 87,
        "rows": 133060,
        "main_inputs": 130905,
        "distinct": 126035,
        "forwards": 128175,
        "p1_sets": 317,
        "p1_detail_rows": 1268,
        "p2_shifted_rows": 1204,
        "m0_max_abs": zero,
        "m0_class_changes": zero,
        "assignment_rows": {"-1": 8597, "0": 62226, "1": 62237},
        "fold_config_cells": 27,
        "source_config_cells": 783,
        "primary_pairs": 3,
        "prior_false_alarms": {
            "M0": {"prior_fp": 6, "continued": 4},
            "M6": {"prior_fp": 13, "continued": 12},
        },
        "p2_source_phase_cells": 520,
        "p1_token_changes": {
            "real": 0,
            "shift_plus_60s": 317,
            "equally_spaced_keep_endpoints": 274,
            "synthetic_24fps": 317,
        },
        "p1_flips": {
            "real": 0,
            "shift_plus_60s": 34,
            "equally_spaced_keep_endpoints": 27,
            "synthetic_24fps": 48,
        },
        "receipt_sha256": SCORE_SHA,
        "device_sha256": DEVICES_SHA,
    }
    require(report.keys() == expected.keys(), "incomplete or unexpected cross-check fields")
    for name, value in expected.items():
        require(key(report[name]) == key(value), f"cross-check mismatch: {name}")
    for field, score_key in (
        ("forwards", "forwards"),
        ("distinct", "main_forwards"),
        ("rows", "rows"),
        ("run_id", "run_id"),
    ):
        require(report[field] == tables[score_key], f"score mismatch: {field}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpfs", action="store_true", help="Also verify frozen predictions on cub20")
    args = ap.parse_args()
    root = LIVE if args.gpfs else HERE
    repo = LIVE / "code" if args.gpfs else REPO
    worker = LIVE / "dual/worker.py" if args.gpfs else REPO / "script/jev_dual/worker.py"

    def load(name):
        return json.loads((root / name).read_bytes())

    m, pilot, a = map(load, ("manifest.json", "pilot.json", "dual/assignment.json"))
    require(key(m) == pilot["run_id"] == a["run_id"] == RUN and key(a) == WORKER, "run identity")
    for p, h in m["code_and_data"].items():
        require(digest(repo / p) == h, f"code or input drift {p}")
    require(digest(worker) == a["worker_sha256"], "worker drift")
    require(Counter(a["owner"].values()) == {-1: 4, 0: 41, 1: 42}, "assignment")
    require(digest(root / "results/receipt.json") == SCORE_SHA, "unrecognized score receipt")
    require(digest(root / "dual/devices.json") == DEVICES_SHA, "unrecognized device receipt")
    tables, devs = map(load, ("results/receipt.json", "dual/devices.json"))
    require(
        tables["run_id"] == devs["run_id"] == RUN and devs["worker_id"] == WORKER, "device identity"
    )
    require(digest(root / "pilot.json") == tables["pilot"], "pilot receipt")
    require(set(tables["table_sha256"]) == CSV, "missing or unexpected table name")
    require({p.name for p in (root / "results").iterdir()} == CSV | {"receipt.json"}, "result set")
    for name, h in tables["table_sha256"].items():
        require(digest(root / "results" / name) == h, f"table {name}")
    ids = set(m["plan_sha256"])
    require(
        len(ids) == 87 and ids == set(a["owner"]) == set(tables["prediction_sha256"]), "source coverage"
    )
    require(Counter(r["source"] for r in devs["records"]) == Counter(ids), "device records")
    require(
        sum(r["rows"] for r in devs["records"]) == tables["rows"] == m["total"] == 133060, "row count"
    )
    require(tables["main_forwards"] == m["distinct"] == 126035, "main count")
    require(Counter(r["fold"] for r in devs["records"]) == {0: 29, 1: 29, 2: 29}, "fold assignment")
    require(m["phase"] == [306, 301, 61, 60] and len(m["p1"]) == 317, "diagnostic plan")
    require(m["references_updated"] == [756, 0, 0], "reference changes")
    if args.gpfs:
        require({p.name for p in (LIVE / "predictions").iterdir()} == ids, "GPFS shard set")
    else:
        verify_crosscheck(load("crosscheck.json"), tables)
    for r in devs["records"]:
        s = r["source"]
        d = a["owner"][s]
        require(r["gpu"] == max(0, d) and r["device"] == a["devices"][r["gpu"]], f"device {s}")
        require(r["sha256"] == tables["prediction_sha256"][s], f"source {s}")
        if d == -1:
            require(a["prior"][s] == r["sha256"], f"handover {s}")
        else:
            require(r["worker_id"] == WORKER, f"worker {s}")
        if args.gpfs:
            folder = LIVE / "predictions" / s
            require(
                not folder.is_symlink()
                and digest(folder / "predictions.jsonl")
                == r["sha256"]
                == (folder / "sha256").read_text().strip(),
                f"GPFS {s}",
            )
    print(f"OK  {len(ids)} sources, {tables['rows']} rows, 11 tables. GPFS checked = {args.gpfs}")


if __name__ == "__main__":
    main()
