from PIL import Image
import pytest

from script.streaming_data.qa_gate import classify_sample_bin, evaluate_green_bin_audit, render_4x4_contact_sheet


@pytest.mark.parametrize("n,errors,status", [
    (0, 0, "CONTINUE_TO_59"), (58, 0, "CONTINUE_TO_59"), (59, 0, "PASS"),
    (59, 1, "EXPAND_TO_118"), (117, 1, "EXPAND_TO_118"),
    (118, 0, "PASS_EXPANDED"), (118, 1, "PASS_EXPANDED"),
    (2, 2, "FUSE_TRIPPED_FIX_TIMELINE"), (118, 2, "FUSE_TRIPPED_FIX_TIMELINE"),
])
def test_green_acceptance(n, errors, status):
    assert evaluate_green_bin_audit(n, errors)["status"] == status


def test_impossible_audit_counts():
    with pytest.raises(ValueError):
        evaluate_green_bin_audit(1, 2)


def test_review_routing():
    entry = dict(
        fold_assignment={"fold_0": "train", "fold_1": "val", "fold_2": "train"},
        t_frac_pre=10, t_frac_post=10.1, video_anomaly_spans=[(2.5, 3.5)],
    )
    def route(end, **more):
        return classify_sample_bin(dict(fold="fold_0", split="train", t_end=end, **more), entry)
    for end in (1, 3, 5, 8.5, 10.1):
        assert route(end) == "train_yellow_bin"
    assert route(15) == "train_green_bin"
    assert route(15, frame_timestamps=[0, 3, 15]) == "train_yellow_bin"
    assert classify_sample_bin(dict(fold="fold_0", split="train", t_end=15), entry, model_conflict=True) == "train_yellow_bin"
    entry["audit_flags"] = ["pending_source_relabel"]
    assert route(15) == "train_yellow_bin"
    assert classify_sample_bin(dict(fold="fold_1", split="val", t_end=15), entry) == "val_all_review"
    for split in ("excluded", "test"):
        with pytest.raises(ValueError):
            classify_sample_bin(dict(fold="fold_0", split=split, t_end=15), entry)


def test_fold_specific_split_validation_and_pending_delamination_routing():
    entry = dict(
        fold_assignment={"fold_0": "val", "fold_1": "train", "fold_2": "train"},
        t_frac_pre=10, t_frac_post=10.1, is_composite=False,
    )
    # Missing or empty fold_assignment must be rejected (cannot bypass sealed test isolation).
    for bad_entry in (
        dict(t_frac_pre=10, t_frac_post=10.1),
        dict(fold_assignment={}, t_frac_pre=10, t_frac_post=10.1),
    ):
        with pytest.raises(ValueError, match="fold_assignment"):
            classify_sample_bin(dict(fold="fold_0", split="train", t_end=15), bad_entry)
    # Fixed test source claiming train must be rejected.
    test_entry = dict(
        fold_assignment={"fold_0": "test", "fold_1": "test", "fold_2": "test"},
        t_frac_pre=10, t_frac_post=10.1,
    )
    with pytest.raises(ValueError, match="inconsistent"):
        classify_sample_bin(dict(fold="fold_0", split="train", t_end=15), test_entry)
    with pytest.raises(ValueError):
        classify_sample_bin(dict(split="train", t_end=15), entry)
    with pytest.raises(ValueError):
        classify_sample_bin(dict(fold="fold_0", split="train", t_end=15), entry)
    assert classify_sample_bin(dict(fold="fold_0", split="val", t_end=15), entry) == "val_all_review"
    assert classify_sample_bin(dict(fold="fold_1", split="train", t_end=15), entry) == "train_green_bin"
    comp_pending = dict(entry, is_composite=True, has_delamination=True, delamination_start_sec=None)
    assert classify_sample_bin(dict(fold="fold_1", split="train", t_end=15), comp_pending) == "train_yellow_bin"
    unclamped_pending = dict(entry, has_unclamped=True, unclamped_start_sec=None)
    assert classify_sample_bin(dict(fold="fold_1", split="train", t_end=15), unclamped_pending) == "train_yellow_bin"
    unclamped_near = dict(entry, has_unclamped=True, unclamped_start_sec=14.0)
    assert classify_sample_bin(dict(fold="fold_1", split="train", t_end=15), unclamped_near) == "train_yellow_bin"
    assert classify_sample_bin(dict(fold="fold_1", split="train", t_end=20), unclamped_near) == "train_green_bin"
    # Direct source_video_anomaly_unknown=True must route to yellow bin even with empty audit_flags/spans.
    src_unk = dict(entry, source_video_anomaly_unknown=True)
    assert classify_sample_bin(dict(fold="fold_1", split="train", t_end=15), src_unk) == "train_yellow_bin"


def test_contact_sheet_visually_preserves_row_order_and_aspect_ratio(tmp_path):
    path = tmp_path / "审核 拼图.png"
    colors = [(20, 10 * i, 200) for i in range(16)]
    frames = [Image.new("RGB", (20, 10), color) for color in colors]
    render_4x4_contact_sheet(frames, path, "材料拉伸")
    with Image.open(path) as sheet:
        assert sheet.size == (960, 756)
        for i, color in enumerate(colors):
            assert sheet.getpixel((i % 4 * 240 + 120, 36 + i // 4 * 180 + 90)) == color
        assert sheet.getpixel((120, 36)) != colors[0]
    render_4x4_contact_sheet(frames[:1], path)
    with Image.open(path) as sheet:
        assert sheet.getpixel((120, 90)) == colors[0]
        assert sheet.getpixel((360, 90)) != colors[0]
    with pytest.raises(ValueError):
        render_4x4_contact_sheet(frames * 2, path)
