"""Migrate reviewed v1 prefixes to v1.5 without regenerating frames or other targets."""
import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from script.checks.output_guard import assert_safe_output_path
from script.jev_cls.schema import MATERIALS
from .derive_labels import recent_visible_times
from .timeline import merge_spans


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _migrate_row(row, index):
    sid = row["source_id"]
    material = row["material_type"]
    composite = material == "复材"
    if material not in MATERIALS or row.get("is_composite", composite) is not composite:
        raise ValueError(f"inconsistent material for {sid}")
    if composite:
        return "composite"
    targets = row["targets"]
    mask = targets["aux_mask"]
    if targets["head_aux"][1] != 0 or mask[1] not in (0, 1):
        raise ValueError(f"invalid non-composite delamination for {sid}")
    if mask[1]:
        return None
    entry = index.get(sid)
    if (entry is None or entry.get("is_composite", False) is not False
            or entry.get("material_type", material) != material
            or entry.get("has_delamination") is True or entry.get("delamination_start_sec") is not None):
        raise ValueError(f"missing or contradictory timeline for {sid}")
    times = row["frame_timestamps"]
    if (not times or any(not isfinite(t) or t < 0 for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError(f"invalid frame_timestamps for {sid}")
    if not recent_visible_times(times, merge_spans(entry["state_unjudgeable_spans"])):
        return "still_hidden"
    mask[1] = 1
    return "flipped"


def migrate(in_jsonl, out_jsonl, timeline):
    out = assert_safe_output_path(out_jsonl)
    if out in (in_jsonl.resolve(), timeline.resolve()):
        raise ValueError("output must differ from inputs")
    doc = json.loads(timeline.read_text(encoding="utf-8-sig"))
    sources = doc["sources"] if isinstance(doc, dict) else doc
    index = {entry["source_id"]: entry for entry in sources}
    if len(index) != len(sources):
        raise ValueError("duplicate timeline source_id")
    counts = dict(total=0, flipped=0, still_hidden=0, composite=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "rows.jsonl"
        with in_jsonl.open(encoding="utf-8-sig") as src, stage.open("w", encoding="utf-8") as dst:
            for i, line in enumerate(src, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    status = _migrate_row(row, index)
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=dst)
                except (KeyError, IndexError, ValueError, TypeError) as exc:
                    raise ValueError(f"{in_jsonl}:{i}: {exc}") from exc
                counts["total"] += 1
                if status:
                    counts[status] += 1
        counts.update(input_sha256=_sha256(in_jsonl), output_sha256=_sha256(stage))
        stage.replace(out)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("in-jsonl", "out-jsonl", "timeline"):
        parser.add_argument("--" + option, type=Path, required=True)
    print(json.dumps(migrate(**vars(parser.parse_args(argv)))))


if __name__ == "__main__":
    main()
