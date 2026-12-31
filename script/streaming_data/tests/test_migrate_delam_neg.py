import hashlib
import json

import pytest

from script.streaming_data.migrate_delam_neg import main, migrate


def sample(sid="A", times=(0, 1, 2, 3, 4), mask=0):
    return dict(source_id=sid, material_type="复材" if sid == "B" else "金属", is_composite=sid == "B",
                frames=[f"../帧 路径/{i}.png" for i in times], frame_timestamps=list(times),
                targets=dict(head_aux=[1, 0, 1, 0], aux_mask=[0, mask, 1, 1], head_site=-100,
                             head_mode=-100, is_pre_fracture_warning=None, head_state="未断裂"),
                review_override=True, note="人工改标")


def test_incremental_migration(tmp_path, capsys):
    src, out, timeline = (tmp_path / name for name in ("审核 1.jsonl", "审核 1.5.jsonl", "timeline.json"))
    timeline.write_text(json.dumps({"sources": [{"source_id": "A", "state_unjudgeable_spans": [[1, 5]]}]}))
    rows = [sample(), sample(times=(1, 2, 3, 4, 5)), sample("B"), sample(mask=1), sample(times=(0, 1))]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8-sig")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    main(["--in-jsonl", str(src), "--out-jsonl", str(out), "--timeline", str(timeline)])
    assert json.loads(capsys.readouterr().out) == dict(
        total=5, flipped=2, still_hidden=1, composite=1, input_sha256=digest,
        output_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
    for i in (1, 4):
        rows[i]["targets"]["aux_mask"][1] = 1
    assert [json.loads(line) for line in out.read_text().splitlines()] == rows
    again = tmp_path / "again.jsonl"
    assert migrate(out, again, timeline)["flipped"] == 0
    assert again.read_bytes() == out.read_bytes()


@pytest.mark.parametrize("error", ["positive", "missing", "duplicate", "mismatch", "bad_time", "same_file"])
def test_rejects_invalid_input_before_publish(tmp_path, error):
    src, out, timeline = (tmp_path / name for name in ("in.jsonl", "out.jsonl", "timeline.json"))
    entry = dict(source_id="A", state_unjudgeable_spans=[])
    timeline.write_text(json.dumps([entry] * (2 if error == "duplicate" else 1)))
    bad = sample()
    if error == "positive":
        bad["targets"]["head_aux"][1] = 1
        bad["targets"]["aux_mask"][1] = 1
    elif error == "missing":
        bad["source_id"] = "X"
    elif error == "mismatch":
        bad["is_composite"] = True
    elif error == "bad_time":
        bad["frame_timestamps"] = [0, float("nan")]
    src.write_text(json.dumps(sample()) + "\n" + json.dumps(bad))
    old = src.read_bytes()
    out.write_text("previous")
    with pytest.raises(ValueError):
        migrate(src, src if error == "same_file" else out, timeline)
    assert out.read_text() == "previous" and src.read_bytes() == old
