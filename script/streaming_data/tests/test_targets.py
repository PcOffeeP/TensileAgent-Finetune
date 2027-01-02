import pytest

from script.streaming_data.derive_labels import (
    AUX_LABELS, DISABLED_SLOTS, MODE_LABELS, SITE_LABELS, STATE_LABELS,
    apply_inference_gate, derive_streaming_target, recent_visible_times,
)


ENTRY = dict(t_frac_pre=10, t_frac_post=11, authoritative_mode="半脆半韧断裂",
             authoritative_site="标距内", is_composite=False)


@pytest.mark.parametrize("end,neck,state,mode,site,warning", [
    (0, None, "未断裂", "无法判断", "无法判断", False),
    (7.99, 8, "未断裂", "无法判断", "无法判断", False),
    (8, 8, "未断裂", "韧性断裂", "标距内", True),
    (10, None, "未断裂", "无法判断", "无法判断", False),
    (10.5, 8, "无法判断", "无法判断", "无法判断", False),
    (11, 8, "发生断裂", "半脆半韧断裂", "标距内", False),
])
def test_state_and_future_information(end, neck, state, mode, site, warning):
    target = derive_streaming_target(dict(ENTRY, t_necking_start=neck), end, [end])
    assert (target["head_state"], target["head_mode"], target["head_site"],
            target["is_pre_fracture_warning"]) == (state, mode, site, warning)


@pytest.mark.parametrize("source_state,expected", [("未断裂", "未断裂"), ("发生断裂", "无法判断"),
                                                 ("无法判断", "无法判断")])
def test_missing_anchor_requires_confirmed_intact_source(source_state, expected):
    target = derive_streaming_target(dict(ENTRY, t_frac_pre=None, t_frac_post=None,
                                          source_state=source_state), 50, [0, 50])
    assert target["head_state"] == expected


def test_unjudgeable_fracture_window_and_unrelated_anomaly():
    entry = dict(
        ENTRY,
        video_anomaly_spans=[(9, 12)],
        state_unjudgeable_spans=[(10.5, 12)],
        t_necking_start=8,
    )
    # Pre-fracture anchor t_end == low stays intact (preserving necking warning); > low becomes uncertain.
    at_pre = derive_streaming_target(entry, 10, [0, 10])
    assert at_pre["head_state"] == "未断裂"
    assert at_pre["is_pre_fracture_warning"] is True
    assert at_pre["head_mode"] == "韧性断裂"
    target = derive_streaming_target(entry, 11, [0, 11])
    assert [target[k] for k in ("head_state", "head_mode", "head_site")] == ["无法判断"] * 3
    assert target["head_aux"] == [1, 0, 0, 0]
    assert target["aux_mask"] == [1, 1, 1, 0]
    entry["video_anomaly_spans"] = [(0, 5)]
    entry["state_unjudgeable_spans"] = []
    assert derive_streaming_target(entry, 12, [12])["head_state"] == "发生断裂"


def test_unknown_anomaly_masks_supervision_unless_confirmed_positive():
    entry = dict(ENTRY, video_anomaly_unknown_spans=[(2, 5)])
    masked = derive_streaming_target(entry, 4, [0, 1, 3, 4])
    assert masked["head_aux"][0] == 0 and masked["aux_mask"][0] == 0
    clean = derive_streaming_target(entry, 15, [0, 1, 6, 7, 8, 9, 10, 15])
    assert clean["head_aux"][0] == 0 and clean["aux_mask"][0] == 1
    confirmed = derive_streaming_target(dict(entry, video_anomaly_spans=[(3, 5)]), 4, [0, 1, 3, 4])
    assert confirmed["head_aux"][0] == 1 and confirmed["aux_mask"][0] == 1
    # 7 confirmed + 1 unknown out of 16 frames can reach >=50% -> mask negative supervision.
    mixed = derive_streaming_target(
        dict(ENTRY, video_anomaly_spans=[(0, 7)], video_anomaly_unknown_spans=[(7, 8)]),
        15, list(range(16)),
    )
    assert mixed["head_aux"][0] == 0 and mixed["aux_mask"][0] == 0
    # Overlapping confirmed and unknown spans on the same 7 frames count each frame only once (7/16 < 50%).
    overlap = derive_streaming_target(
        dict(ENTRY, video_anomaly_spans=[(0, 7)], video_anomaly_unknown_spans=[(0, 7)]),
        15, list(range(16)),
    )
    assert overlap["head_aux"][0] == 0 and overlap["aux_mask"][0] == 1


def test_anomaly_depends_on_actual_sampled_frames():
    def bit(span):
        entry = dict(ENTRY, video_anomaly_spans=[span])
        return derive_streaming_target(entry, 15, list(range(16)))["head_aux"][0]

    assert bit((0, 7)) == 0
    assert bit((0, 8)) == 1
    assert bit((11.5, 12.1)) == 1
    assert bit((11.5, 12)) == 0


@pytest.mark.parametrize("composite,has_delam,onset,end,bit,mask", [
    (True, False, None, 3, 0, 1),      # confirmed no delamination
    (True, True, None, 3, 0, 0),       # occurred, onset pending -> masked
    (True, None, None, 3, 0, 0),       # unknown -> masked
    (True, True, 2, 1.99, 0, 1),       # onset confirmed, before onset
    (True, True, 2, 2, 1, 1),          # onset confirmed, at/after onset
    (False, False, None, 3, 0, 1),     # visible non-composite negative
])
def test_aux_mask_and_onset(composite, has_delam, onset, end, bit, mask):
    entry = dict(ENTRY, is_composite=composite, has_delamination=has_delam, delamination_start_sec=onset)
    target = derive_streaming_target(entry, end, [end])
    assert target["head_aux"] == [0, bit, 0, 0]
    assert target["aux_mask"] == [1, mask, 1, 1]


@pytest.mark.parametrize("has_unclamped,onset,hidden,times,bit,mask", [
    (False, None, [], [0, 3], 0, 1),                      # confirmed no unclamped
    (False, None, [(2, 4)], [2.5, 3], 0, 0),              # no recent visible frames -> masked
    (True, None, [], [0, 3], 0, 0),                       # occurred, onset pending -> masked
    (None, None, [], [0, 3], 0, 0),                       # unknown -> masked
    (True, 5.8, [], [0, 5.0], 0, 1),                      # before onset
    (True, 5.8, [], [0, 5.8], 1, 1),                      # at onset
    (True, 5.8, [(5.5, 6.5)], [0, 5.0, 6.0], 1, 0),       # observed >= onset > recent_visible[-1] -> masked
    (True, 5.8, [(5.0, 6.5)], [5.5, 6.0], 1, 0),          # all recent hidden -> masked
])
def test_unclamped_aux_slot(has_unclamped, onset, hidden, times, bit, mask):
    entry = dict(ENTRY, has_unclamped=has_unclamped, unclamped_start_sec=onset,
                 video_anomaly_spans=hidden, state_unjudgeable_spans=hidden)
    target = derive_streaming_target(entry, times[-1], times)
    assert target["head_aux"][2] == bit
    assert target["aux_mask"][2] == mask


@pytest.mark.parametrize("end,has_explosive,bit,mask", [
    (5.0, True, 0, 1),     # intact -> mutually exclusive (0, 1) even if source has explosive fracture
    (5.0, False, 0, 1),    # intact -> (0, 1)
    (5.0, None, 0, 1),     # intact -> (0, 1)
    (10.5, True, 0, 0),    # transition uncertain -> masked (0, 0)
    (11.0, True, 1, 1),    # fractured + explosive True -> (1, 1)
    (11.0, False, 0, 1),   # fractured + explosive False -> (0, 1)
    (11.0, None, 0, 0),    # fractured + explosive None -> (0, 0)
])
def test_explosive_fracture_aux_slot(end, has_explosive, bit, mask):
    entry = dict(ENTRY, has_explosive_fracture=has_explosive)
    target = derive_streaming_target(entry, end, [0, end])
    assert target["head_aux"][3] == bit
    assert target["aux_mask"][3] == mask


@pytest.mark.parametrize("end,expected", [(10.0, "未断裂"), (10.5, "无法判断"), (11.0, "发生断裂")])
def test_range_bounded_fracture_state(end, expected):
    entry = dict(ENTRY, t_frac_pre=None, t_frac_post=None,
                 fracture_range_lower_sec=10.0, fracture_range_upper_sec=11.0)
    assert derive_streaming_target(entry, end, [0, end])["head_state"] == expected


@pytest.mark.parametrize("times", [[], [0, 6], [3, 1], [float("nan")]])
def test_reject_invalid_or_future_evidence(times):
    with pytest.raises(ValueError):
        derive_streaming_target(ENTRY, 5, times)


def test_inference_gate_and_label_order():
    assert STATE_LABELS == ("未断裂", "发生断裂", "无法判断")
    assert MODE_LABELS == ("韧性断裂", "半脆半韧断裂", "脆性断裂", "无法判断")
    assert SITE_LABELS == ("标距内", "标距外非根部", "夹持根部", "无法判断")
    assert AUX_LABELS == ("视频异常", "界面分离", "未夹紧", "爆炸性断裂")
    pred = dict(state="未断裂", mode="无法判断", site="标距内", delamination=1)
    assert apply_inference_gate(pred, None)["delamination"] == 1
    out = apply_inference_gate(pred, False)
    assert out["stage"] == "pre_fracture_warning"
    assert out["delamination"] == "不适用"
    assert DISABLED_SLOTS == ()
    assert "未夹紧" not in out and "爆炸性断裂" not in out
    assert pred["delamination"] == 1
    out = apply_inference_gate(dict(pred, state="发生断裂"), True)
    assert out["stage"] == "fracture_event"
    assert out["delamination"] == 1
    out_unc = apply_inference_gate(dict(pred, state="无法判断"), True)
    assert out_unc["stage"] == "uncertain"


def test_stage_enum_matches_jev_schema():
    from script.jev_cls.schema import decode_and_gate_predictions

    cases = [
        ("未断裂", "无法判断", "无法判断", [1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1], "unfractured"),
        ("未断裂", "韧性断裂", "标距内", [1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], "pre_fracture_warning"),
        ("发生断裂", "脆性断裂", "夹持根部", [0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0], "fracture_event"),
        ("无法判断", "无法判断", "无法判断", [0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], "uncertain"),
    ]
    for state, mode, site, p_s, p_m, p_si, expected in cases:
        s_out = apply_inference_gate(dict(state=state, mode=mode, site=site, delamination=0), False)
        j_out = decode_and_gate_predictions(dict(state=p_s, mode=p_m, site=p_si, aux=[0.1, 0.1, 0.1, 0.1]), False)
        assert s_out["stage"] == j_out["stage"] == expected


def test_future_anomaly_cannot_erase_an_observed_intact_frame():
    entry = dict(ENTRY, video_anomaly_spans=[(11, 12)], state_unjudgeable_spans=[(11, 12)])
    assert derive_streaming_target(entry, 10, [0, 10])["head_state"] == "未断裂"
    assert derive_streaming_target(entry, 11, [0, 11])["head_state"] == "无法判断"


@pytest.mark.parametrize("conflict", [{"has_delamination": True}, {"delamination_start_sec": 0.0}])
def test_non_composite_conflict_and_visibility(conflict):
    entry = dict(ENTRY, state_unjudgeable_spans=[[1, 5]])
    assert derive_streaming_target(entry, 4, [0, 1, 2, 3, 4])["aux_mask"][1] == 0
    assert derive_streaming_target(entry, 5, [1, 2, 3, 4, 5])["aux_mask"][1] == 1
    with pytest.raises(ValueError, match="non-composite"):
        derive_streaming_target(dict(entry, **conflict), 4, [1, 2, 3, 4])


def test_m7_dense_window_controls_visibility_anomaly_and_delam():
    times = [8 + i / 7 for i in range(8)]
    entry = dict(ENTRY, state_unjudgeable_spans=[(8.5, 10)], video_anomaly_spans=[(8, 8.1)])
    legacy = derive_streaming_target(entry, 9, times)
    assert legacy == derive_streaming_target(entry, 9, times, label_window_sec=None)
    assert recent_visible_times(times, []) == times[-4:]
    assert recent_visible_times(times, [], label_window_sec=2) == times
    fixed = derive_streaming_target(entry, 9, times, label_window_sec=2)
    assert (legacy["head_state"], legacy["head_aux"][0], legacy["aux_mask"][1]) == ("无法判断", 0, 0)
    assert (fixed["head_state"], fixed["head_aux"][0], fixed["aux_mask"][1]) == ("未断裂", 1, 1)
    entry["video_anomaly_unknown_spans"] = entry.pop("video_anomaly_spans")
    assert derive_streaming_target(entry, 9, times)["aux_mask"][0] == 1
    assert derive_streaming_target(entry, 9, times, label_window_sec=2)["aux_mask"][0] == 0


def test_window_uses_observed_boundary_and_preserves_majority():
    times = [0, 1-2e-9, 1-5e-10, 1, 2, 3]
    assert recent_visible_times(times, [], label_window_sec=2) == times[2:]
    assert recent_visible_times(times, [], label_window_sec=0) == [3]
    entry = dict(ENTRY, video_anomaly_spans=[(1-5e-10, 1)])
    assert derive_streaming_target(entry, 4, times, label_window_sec=2)["head_aux"][0] == 1
    assert derive_streaming_target(entry, 4, times, label_window_sec=0)["head_aux"][0] == 0
    entry["video_anomaly_spans"] = [(0, 1)]
    assert derive_streaming_target(entry, 4, times, label_window_sec=0)["head_aux"][0] == 1


@pytest.mark.parametrize("window", [-.1, float("nan"), float("inf"), True])
def test_invalid_label_windows(window):
    with pytest.raises(ValueError, match="label_window_sec"):
        recent_visible_times([1], [], label_window_sec=window)
    with pytest.raises(ValueError, match="label_window_sec"):
        derive_streaming_target(ENTRY, 1, [1], label_window_sec=window)
