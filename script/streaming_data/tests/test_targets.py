import pytest

from script.streaming_data.derive_labels import (
    AUX_LABELS, DISABLED_SLOTS, MODE_LABELS, SITE_LABELS, STATE_LABELS,
    apply_inference_gate, derive_streaming_target,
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
    entry = dict(ENTRY, fracture_window_unjudgeable=True, video_anomaly_spans=[(9, 12)], t_necking_start=8)
    # Pre-fracture anchor t_end == low stays intact (preserving necking warning); > low becomes uncertain.
    at_pre = derive_streaming_target(entry, 10, [0, 10])
    assert at_pre["head_state"] == "未断裂"
    assert at_pre["is_pre_fracture_warning"] is True
    assert at_pre["head_mode"] == "韧性断裂"
    target = derive_streaming_target(entry, 11, [0, 11])
    assert [target[k] for k in ("head_state", "head_mode", "head_site")] == ["无法判断"] * 3
    assert target["head_aux"] == [1, 0]
    entry["video_anomaly_spans"] = [(0, 5)]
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
    (False, False, 2, 3, 0, 0),        # non-composite -> masked
])
def test_aux_mask_and_onset(composite, has_delam, onset, end, bit, mask):
    entry = dict(ENTRY, is_composite=composite, has_delamination=has_delam, delamination_start_sec=onset)
    target = derive_streaming_target(entry, end, [end])
    assert target["head_aux"] == [0, bit]
    assert target["aux_mask"] == [1, mask]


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
    assert AUX_LABELS == ("视频异常", "界面分离")
    pred = dict(state="未断裂", mode="无法判断", site="标距内", delamination=1)
    out = apply_inference_gate(pred, False)
    assert out["stage"] == "pre_fracture_warning"
    assert out["delamination"] == "不适用"
    assert DISABLED_SLOTS == ("未夹紧", "爆炸性断裂")
    for slot in DISABLED_SLOTS:
        assert out[slot] == {"status": "disabled_insufficient_sources", "value": None}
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
        j_out = decode_and_gate_predictions(dict(state=p_s, mode=p_m, site=p_si, aux=[0.1, 0.1]), False)
        assert s_out["stage"] == j_out["stage"] == expected


def test_future_anomaly_cannot_erase_an_observed_intact_frame():
    entry = dict(ENTRY, fracture_window_unjudgeable=True, video_anomaly_spans=[(11, 12)])
    assert derive_streaming_target(entry, 10, [0, 10])["head_state"] == "未断裂"
    assert derive_streaming_target(entry, 11, [0, 11])["head_state"] == "无法判断"
