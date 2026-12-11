import json

import pytest

from script.jev_cls.train import load_rows


def test_streaming_target_and_split_guard(tmp_path):
    path = tmp_path / "有 空格.jsonl"
    row = dict(material_type="金属", frames=["帧 1.png"], targets=dict(
        head_state="未断裂", head_mode="无法判断", head_site="无法判断", head_aux=[0, 0], aux_mask=[1, 0]))
    def load(sid, split, **kw):
        path.write_text(json.dumps(dict(row, source_id=sid, **kw)), encoding="utf-8-sig")
        return load_rows(path, 0, split)
    good = load("video_0001", "val")[0]
    assert good["targets"]["site"] == 3 and good["frames"] == [tmp_path / "帧 1.png"]
    for sid, split in [("video_0001", "train"), ("video_0006", "val"), ("video_0010", "train")]:
        with pytest.raises(ValueError, match="forbidden"):
            load(sid, split)
    with pytest.raises(ValueError):
        load("video_0001", "val", source_video_id="video_0010")
    row["targets"]["aux_mask"] = [1, 1]
    with pytest.raises(ValueError, match="supervision"):
        load("video_0001", "val")
