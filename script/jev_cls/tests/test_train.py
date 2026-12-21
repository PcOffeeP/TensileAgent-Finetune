import json

import pytest

from script.jev_cls.train import load_rows


def test_streaming_target_and_split_guard(tmp_path):
    path = tmp_path / "有 空格.jsonl"
    row = dict(material_type="金属", frames=["帧 1.png"], t_end=0.0, frame_timestamps=[0.0], targets=dict(
        head_state="未断裂", head_mode="无法判断", head_site="无法判断", head_aux=[0, 0, 0, 0], aux_mask=[1, 0, 1, 1]))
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
    row["targets"]["aux_mask"] = [1, 1, 1, 1]
    with pytest.raises(ValueError, match="supervision"):
        load("video_0001", "val")
    # Wrong aux vector length (legacy 2-dim) must be rejected.
    row["targets"]["aux_mask"] = [1, 0]
    row["targets"]["head_aux"] = [0, 0]
    with pytest.raises(ValueError, match="supervision"):
        load("video_0001", "val")
    # Candidate belonging to sealed test source video_0010 must be rejected even if source_id claims train source.
    row["targets"]["aux_mask"] = [1, 0, 1, 1]
    row["targets"]["head_aux"] = [0, 0, 0, 0]
    matched = load("video_0002", "train", candidate_id="video_0002_unclamped_01")[0]
    assert matched["candidate_id"] == "video_0002_unclamped_01"
    with pytest.raises(ValueError, match="video_0010"):
        load("video_0002", "train", candidate_id="video_0010_pre_01")
    with pytest.raises(ValueError, match="unknown candidate_id"):
        load("video_0002", "train", candidate_id="video_0002_unclamped_01 ")
    # Missing required frame_timestamps or t_end must be rejected (no silent 24 fps fallback).
    no_ts = {k: v for k, v in row.items() if k != "frame_timestamps"}
    path.write_text(json.dumps(dict(no_ts, source_id="video_0002")), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="frame_timestamps"):
        load_rows(path, 0, "train")
    no_end = {k: v for k, v in row.items() if k != "t_end"}
    path.write_text(json.dumps(dict(no_end, source_id="video_0002")), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="t_end"):
        load_rows(path, 0, "train")
    # Valid streaming prefix with timestamps <= t_end passes; timestamp > t_end is rejected.
    two_frames = dict(row, frames=["f0.png", "f1.png"])
    path.write_text(json.dumps(dict(two_frames, source_id="video_0002", t_end=1.0, frame_timestamps=[0.0, 1.0],
                                    targets=dict(row["targets"], is_pre_fracture_warning=True))), encoding="utf-8-sig")
    loaded = load_rows(path, 0, "train")[0]
    assert loaded["is_pre_fracture_warning"] is True
    path.write_text(json.dumps(dict(two_frames, source_id="video_0002", t_end=1.0, frame_timestamps=[0.0, 2.0])),
                    encoding="utf-8-sig")
    with pytest.raises(ValueError, match="exceeds t_end"):
        load_rows(path, 0, "train")


def test_missing_subvideo_manifest_rejects_candidate_rows_but_allows_source_only(tmp_path, monkeypatch):
    import script.jev_cls.train as train_mod

    monkeypatch.setattr(train_mod, "SUBVIDEO_MANIFEST", tmp_path / "missing_manifest.json")
    path = tmp_path / "rows.jsonl"
    base = dict(source_id="video_0002", material_type="金属", frames=["f0.png"], t_end=0.0, frame_timestamps=[0.0],
                targets=dict(head_state="未断裂", head_mode="无法判断", head_site="无法判断",
                             head_aux=[0, 0, 0, 0], aux_mask=[1, 0, 1, 1]))
    path.write_text(json.dumps(base), encoding="utf-8-sig")
    assert len(load_rows(path, 0, "train")) == 1
    path.write_text(json.dumps(dict(base, candidate_id="video_0010_pre_01")), encoding="utf-8-sig")
    with pytest.raises(FileNotFoundError, match="subvideo manifest missing"):
        load_rows(path, 0, "train")


def test_non_uniform_streaming_timestamps_preserved_in_processor_metadata(tmp_path):
    from PIL import Image
    from script.jev_cls.train import forward_row
    from script.streaming_data.sampler import sample_streaming_frame_indices

    indices = sample_streaming_frame_indices(240, 24.0)
    timestamps = [i / 24.0 for i in indices]
    frames = [Image.new("RGB", (32, 32), (10, 20, 30)) for _ in indices]
    names = []
    for k, img in enumerate(frames):
        name = f"f{k}.png"
        img.save(tmp_path / name)
        names.append(name)
    path = tmp_path / "stream.jsonl"
    path.write_text(json.dumps(dict(
        source_id="video_0002", material_type="金属", frames=names, t_end=10.0, frame_timestamps=timestamps,
        targets=dict(head_state="未断裂", head_mode="无法判断", head_site="无法判断",
                     head_aux=[0, 0, 0, 0], aux_mask=[1, 0, 1, 1]),
    )), encoding="utf-8-sig")
    loaded = load_rows(path, 0, "train")[0]
    captured = {}

    class _FakeBatch(dict):
        def to(self, device):
            return self

    def fake_processor(**kwargs):
        captured.update(kwargs)
        return _FakeBatch(kwargs)

    forward_row(lambda **kw: kw, fake_processor, loaded, "cpu")
    meta = captured["video_metadata"][0]
    expected_indices = [round(t * 1000000) for t in timestamps]
    assert meta["fps"] == 1000000
    assert meta["frames_indices"] == expected_indices
    assert meta["total_num_frames"] == expected_indices[-1] + 1
