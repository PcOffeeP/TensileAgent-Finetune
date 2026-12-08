"""Freeze reviewed eval-virtual-v1 clips and their independently audited eight-frame inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from script.checks.virtual_dataset import check_dataset
from script.subvideo_review.server import ReviewApp, ReviewError, validate_labels
from . import frames
from .exclusions import EVAL_SUBSET_SCHEMA, REPO_ROOT, VIRTUAL_SUBSET, VIRTUAL_MANIFEST
from .infer import _resolve_record_frames, _record_sampling_policy
from .manifest_convert import source_type_rationale
from .score import InputError, SINGLES, allowed, flatten, label_digest, read_json, read_jsonl, validate_pairs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_rows(rows, ids, label):
    result = {}
    for row in rows:
        cid = row.get("candidate_id")
        if cid not in ids or cid in result:
            raise InputError(f"{label}: unknown or duplicate candidate {cid!r}")
        result[cid] = row
    if result.keys() != ids:
        raise InputError(f"{label}: incomplete candidate coverage")
    return result


def freeze_pairs(path, reviews, candidates):
    """Resolve upstream source/role selectors (or explicit clip IDs) to reviewed L2 pairs."""
    obj = read_json(path)
    pairs = obj.get("eval_pairs") if isinstance(obj, dict) else obj
    if not isinstance(pairs, list) or not pairs:
        raise InputError("eval_pairs must contain at least one pair")
    result = []
    for row in pairs:
        if not isinstance(row, dict):
            raise InputError("invalid eval_pairs entry")
        pair = {key: row.get(key) for key in ("pair_id", "field")}
        for side in ("positive", "negative"):
            key = side + "_candidate_id"
            if key in row:
                pair[key] = row[key]
            else:
                matches = [cid for cid, c in candidates.items() if c["source_id"] == row.get(side + "_source_id")
                           and c["window"]["window_role"] == row.get(side + "_role")]
                if len(matches) != 1:
                    raise InputError(f"ambiguous or missing {side} source/role in {pair['pair_id']}")
                pair[key] = matches[0]
        result.append(pair)
    validate_pairs(result, candidates)
    for pair in result:
        field = pair["field"]
        values = [flatten(reviews[pair[side + "_candidate_id"]]["labels"])[field]
                  for side in ("positive", "negative")]
        if (values[0] == values[1] or "无法判断" in values
                or (field not in SINGLES and values != ["是", "否"])):
            raise InputError(f"{pair['pair_id']}: pair direction disagrees with confirmed full-clip labels")
    return result


def check_input(record, audit, candidate, directory):
    cid = candidate["candidate_id"]
    for row in (record, audit):
        if any(row.get(k) != candidate[k] for k in ("clip_sha256", "manifest_sha256")):
            raise InputError(f"{cid}: stale frame or audit identity")
    if (record.get("record_schema") != frames.RECORD_SCHEMA or frames.verify_lineage(record)
            or record["verification"]["method"] == "unverified"):
        raise InputError(f"{cid}: complete frame lineage required")
    _record_sampling_policy(record)
    _, _, images = _resolve_record_frames(record, directory)
    image_shas = [hashlib.sha256(image).hexdigest() for image in images]
    input_id = frames.compute_record_input_id(record, frame_sha256s=image_shas)
    if record.get("input_id") != input_id or audit.get("input_id") != input_id or audit.get("review_status") != "confirmed":
        raise InputError(f"{cid}: visibility audit must confirm these exact eight frames")
    for field, cell in flatten(audit.get("fields")).items():
        if not isinstance(cell, dict) or cell.get("evidence") not in ("sufficient", "insufficient"):
            raise InputError(f"{cid}: incomplete visibility audit for {field}")
        choices = allowed(field) if cell["evidence"] == "sufficient" else (None, "无法判断")
        if "label" not in cell or cell["label"] not in choices:
            raise InputError(f"{cid}: visibility label disagrees with evidence for {field}")
    return input_id


def build(root):
    root = Path(root).resolve()
    dataset = (root / VIRTUAL_MANIFEST).parents[1]
    result = check_dataset(dataset)
    if not result["ok"]:
        raise InputError(f"invalid virtual package: {result['errors']}")
    app = ReviewApp(root, domain="virtual")
    source_type_rationale(app.manifest, "virtual")
    inputs = dataset / "eval_inputs"
    paths = dict(manifest=app.manifest_path, dataset_manifest=dataset / "manifest.json",
                 labels=dataset / "labels.csv", reviews=app.records_path, eval_pairs=dataset / "eval_pairs.json",
                 frames=inputs / "records.jsonl", input_reviews=inputs / "input_reviews.jsonl",
                 label_rules=app.label_rules_path)
    digests = {key + "_sha256": sha(path) for key, path in paths.items()}
    candidates = app.candidates
    ids = set(candidates)
    if not ids or len(ids) != len(app.manifest["candidates"]):
        raise InputError("all candidates must be cropped before freezing")
    reviews = index_rows([json.loads(line) for line in app.export().splitlines()], ids, "reviews")
    records = index_rows(frames.read_records(paths["frames"]), ids, "frames")
    audits = index_rows(read_jsonl(paths["input_reviews"]), ids, "input_reviews")
    review_ids, input_ids = {}, {}
    for cid in sorted(ids):
        row = reviews[cid]
        if row["review_status"] != "confirmed" or row["manifest_sha256"] != app.manifest_sha256:
            raise InputError(f"{cid}: current confirmed full-clip review required")
        validate_labels(row["labels"], complete=True)
        with app.media(cid):
            pass
        review_ids[cid] = row["review_id"]
        input_ids[cid] = check_input(records[cid], audits[cid], candidates[cid], inputs)
    pairs = freeze_pairs(paths["eval_pairs"], reviews, candidates)
    app.assert_manifest()
    if any(sha(p) != digests[k + "_sha256"] for k, p in paths.items()):
        raise InputError("freeze inputs changed during verification")
    return {"schema": EVAL_SUBSET_SCHEMA, "subset_id": VIRTUAL_SUBSET, "source_type": "virtual",
            "forbidden_uses": ["training", "prompt_tuning", "mixing_with_real_main_benchmark"],
            "candidate_ids": sorted(ids), "review_ids": review_ids, "input_ids": input_ids,
            "full_labels_sha256": {cid: label_digest(r["labels"]) for cid, r in reviews.items()},
            "input_fields_sha256": {cid: label_digest(r["fields"]) for cid, r in audits.items()},
            "eval_pairs": pairs, "inputs": {"manifest_path": VIRTUAL_MANIFEST, **digests}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--verify", action="store_true", help="Rebuild and compare exact frozen bytes")
    args = parser.parse_args(argv)
    path = args.project_root / "data/eval-subsets" / (VIRTUAL_SUBSET + ".json")
    try:
        frozen = build(args.project_root)
        raw = (json.dumps(frozen, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        if args.verify:
            if path.read_bytes() != raw:
                raise InputError("virtual frozen subset differs from verified inputs")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                tmp.write(raw)
                tmp.flush()
                os.link(tmp.name, path)
        print(f"{'Verified' if args.verify else 'Froze'} {path}: {len(frozen['candidate_ids'])} clips")
        return 0
    except (InputError, ReviewError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
