import base64
from io import BytesIO

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from script.jev_cls.eval_metrics import (aggregate_metrics, binary_auroc, fit_temperature, probabilities,
                                       site_collapse_diagnostics)
from script.jev_cls.schema import DISABLED_SLOTS, HEAD_SPECS, SCHEMA_VERSION, decode_and_gate_predictions, schema_sha256
from script.jev_cls.serve_fastapi import create_app


def prediction(state=0, mode=3, site=3, aux=(0.2, 0.6, 0.1, 0.3)):
    return dict(state=np.eye(3)[state], mode=np.eye(4)[mode], site=np.eye(4)[site], aux=aux)


def test_schema_and_gating():
    assert SCHEMA_VERSION == "tensile-jev-4head/2"
    assert HEAD_SPECS["aux"]["labels"] == ("视频异常", "界面分离", "未夹紧", "爆炸性断裂")
    assert DISABLED_SLOTS == ()
    probs = prediction(mode=0, aux=(0.2, 0.6, 0.8, 0.7))
    out = decode_and_gate_predictions(probs, False)
    assert out["stage"] == "pre_fracture_warning"
    assert out["aux"]["视频异常"] == {"value": "否", "prob": 0.2, "applicable": True}
    assert out["aux"]["界面分离"] == {"value": "不适用", "prob": None, "applicable": False}
    assert out["aux"]["未夹紧"] == {"value": "是", "prob": 0.8, "applicable": True}
    assert out["aux"]["爆炸性断裂"] == {"value": "是", "prob": 0.7, "applicable": True}
    assert out["disabled_slots"] == {}
    assert decode_and_gate_predictions(probs, None)["aux"]["界面分离"]["value"] == "是"
    assert decode_and_gate_predictions(probs, True, {"界面分离": 0.8, "未夹紧": 0.9})["aux"]["界面分离"]["value"] == "否"
    assert decode_and_gate_predictions(probs, True, {"未夹紧": 0.9})["aux"]["未夹紧"]["value"] == "否"
    for state, stage in [(1, "fracture_event"), (2, "uncertain")]:
        assert decode_and_gate_predictions(prediction(state), True)["stage"] == stage
    assert decode_and_gate_predictions(prediction(site=1), True)["stage"] == "pre_fracture_warning"


def test_calibration():
    logits = [[1000, 1004, 1000]] * 4
    stats = fit_temperature("state", logits, [1, 1, 0, -100])
    assert stats["n"] == 3 and stats["temperature"] > 1
    for metric in ("nll", "ece"):
        assert stats["after"][metric] < stats["before"][metric]
    assert probabilities("state", logits, stats["temperature"]).sum(axis=1) == pytest.approx(np.ones(4))
    z = [[10, 1000, 8, -6], [10, -400, -8, 6], [-10, 3, 8, -6]]
    y = [[1, 1, 1, 0], [0, 1, 0, 1], [0, 1, 0, 0]]
    mask = [[1, 0, 1, 1], [1, 0, 1, 1], [1, 0, 1, 0]]
    aux = fit_temperature("aux", z, y, mask)
    assert aux["n"] == 8 and aux["before"]["nll"] > aux["after"]["nll"]
    assert probabilities("aux", z, aux["temperature"]).shape == (3, 4)
    aux_vec = fit_temperature("aux", z, y, mask, per_label=True)
    assert len(aux_vec["temperature"]) == 4 and aux_vec["temperature"][1] == 1.0
    assert aux_vec["n"] == 8 and aux_vec["before"]["nll"] > aux_vec["after"]["nll"]
    probs_vec = probabilities("aux", z, aux_vec["temperature"])
    assert probs_vec.shape == (3, 4) and np.all((probs_vec >= 0) & (probs_vec <= 1))
    with pytest.raises(ValueError, match="temperature"):
        probabilities("aux", z, [1.0, 2.0])
    assert fit_temperature("aux", z, [[1, 1, 1, 1]] * 3, np.zeros((3, 4)))["n"] == 0
    assert fit_temperature("aux", z, [[1, 1, 1, 1]] * 3, np.zeros((3, 4)), per_label=True)["temperature"] == [1.0] * 4


def row(sid, truth, pred, mat="复材", delam=1, unclamped=0, explosive=0, aux_mask=(1, 1, 1, 1), aux_pred=None, **meta):
    p = prediction(*pred, aux=aux_pred) if aux_pred is not None else prediction(*pred)
    return dict(source_id=sid, material_type=mat, is_composite=mat == "复材",
                targets=dict(state=truth[0], mode=truth[1], site=truth[2],
                             aux=[0, delam if mat == "复材" else 0, unclamped, explosive], aux_mask=list(aux_mask)),
                prediction=decode_and_gate_predictions(p, None), **meta)


def test_binary_auroc():
    y = [0, 1, 0, 1]
    assert binary_auroc(y, [-1, 1, 0, 2]) == 1.0
    assert binary_auroc(y, [1, -1, 0, -2]) == 0.0
    assert binary_auroc(y, [4] * 4) == 0.5
    assert binary_auroc(y, [0, 1, 1, 2]) == 0.875
    for targets in ([], [0, 0], [1, 1]):
        assert binary_auroc(targets, targets) is None
    for targets, scores in [([0], []), ([1], [np.nan]), ([0, 1], [np.inf, 2]), ([np.nan], [0])]:
        with pytest.raises(ValueError):
            binary_auroc(targets, scores)


@pytest.mark.parametrize("sites,correct,passed", [
    ([3, 3, 3], 0, False), ([0, 0, 0], 2, False), ([1, 2, 0], 0, False), ([0, 1, 1], 2, True),
])
def test_site_collapse_diagnostics(sites, correct, passed):
    excluded = [row("pre", (0, 0, 0), (1, 0, 2)), row("masked", (1, 0, -100), (1, 0, 2))]
    empty = site_collapse_diagnostics(excluded)
    assert empty["n"] == 0 and empty["passed"] is False and empty["majority_baseline"] is None
    assert empty["pred_histogram"] == [0] * 4 and all(v is None for v in empty["per_class_recall"].values())
    rows = [row("post", (1, 0, t), (0, 0, p)) for t, p in zip([0, 0, 1], sites)]
    diag = site_collapse_diagnostics(rows + excluded)
    assert diag["n"] == 3 and diag["majority_baseline"] == 2 / 3
    assert diag["pred_histogram"] == [sites.count(i) for i in range(4)]
    assert diag["unique_pred_classes"] == len(set(sites))
    assert diag["correct"] == correct and diag["passed"] is passed
    if passed:
        assert diag["per_class_recall"] == {"标距内": 0.5, "标距外非根部": 1.0, "夹持根部": None, "无法判断": None}


def test_conditional_and_triggered_denominators():
    a = row("A", (1, 0, 0), (1, 0, 0))
    b = row("B", (1, 0, 0), (0, 1, 0), "金属")
    false_trigger = row("B", (0, 3, 3), (1, 1, 0), "金属")
    report = aggregate_metrics([a, a, b, false_trigger])
    human = report["post_fracture"]["human_conditioned"]
    assert human["mode"]["micro"]["rate"] == 2 / 3
    assert human["mode"]["source_macro"] == {"n": 2, "rate": 0.5}
    assert human["site"]["micro"]["rate"] == 1
    e2e = report["post_fracture"]["end_to_end"]["site"]
    assert e2e["micro"] == dict(correct=2, rate=0.5, n=4)
    assert e2e["by_material"]["金属"]["rate"] == 0
    assert e2e["by_material"]["高分子"]["n"] == 0
    # Masked state (-100) must not count as a false trigger in end_to_end metrics,
    # while true unfractured (state=0) false triggers still count as wrong.
    masked_row = row("M", (-100, -100, -100), (1, 0, 0), "金属")
    r_masked = aggregate_metrics([masked_row])
    assert r_masked["post_fracture"]["end_to_end"]["joint"] == {
        "micro": dict(correct=0, n=0, rate=None),
        "source_macro": dict(n=0, rate=None),
        "by_material": {m: dict(correct=0, n=0, rate=None) for m in ("金属", "复材", "高分子", "其他(编织结构)", "其他(无机非)")},
    }
    r_mixed = aggregate_metrics([masked_row, false_trigger])
    assert r_mixed["post_fracture"]["end_to_end"]["joint"]["micro"] == dict(correct=0, n=1, rate=0.0)


def test_nested_pre_fracture_warning_flag_with_partial_mask():
    r = row("P", (0, 0, -100), (0, 0, 3), "金属")
    r["targets"]["is_pre_fracture_warning"] = True
    out = aggregate_metrics([r])
    assert out["pre_fracture"]["warning_accuracy"] == dict(correct=1, n=1, rate=1.0)


def test_composite_and_early_warning():
    rows = [row("A", (0, 0, 0), (0, 0, 0), authoritative_mode="韧性断裂", t_end=t, t_frac_post=10)
            for t in (8, 3)]
    rows += [row("B", (0, 0, 0), (0, 0, 0), "金属", authoritative_mode="韧性断裂", t_end=5, t_frac_post=8),
             row("C", (0, 3, 3), (0, 0, 1), delam=0, authoritative_mode="脆性断裂")]
    out = aggregate_metrics(rows)
    assert out["delamination"] == dict(n=3, tp=2, fp=1, fn=0, precision=2/3, recall=1, f1=0.8, positive_sources=1)
    assert out["unclamped"] == dict(n=4, tp=0, fp=0, fn=0, precision=None, recall=None, f1=None, positive_sources=0)
    assert out["explosive_fracture"] == dict(n=4, tp=0, fp=0, fn=0, precision=None, recall=None, f1=None, positive_sources=0)
    pre = out["pre_fracture"]
    assert pre["warning_accuracy"]["rate"] == 0.75
    assert pre["brittle_false_warning_rate"]["rate"] == 1
    assert pre["mean_lead_seconds"] == 5 and pre["warned_ductile_sources"] == 2


def test_brittle_false_warning_excludes_masked_and_visible_precursors():
    masked_brittle = row("B1", (0, -100, -100), (0, 0, 1), "金属", authoritative_mode="脆性断裂")
    masked_brittle["targets"]["is_pre_fracture_warning"] = None
    visible_brittle = row("B2", (0, 0, 0), (0, 0, 0), "金属", authoritative_mode="脆性断裂")
    visible_brittle["targets"]["is_pre_fracture_warning"] = True
    out_excluded = aggregate_metrics([masked_brittle, visible_brittle])
    assert out_excluded["pre_fracture"]["warning_accuracy"] == dict(correct=1, n=1, rate=1.0)
    assert out_excluded["pre_fracture"]["brittle_false_warning_rate"] == dict(correct=0, n=0, rate=None)

    normal_brittle = row("B3", (0, 3, 3), (0, 0, 1), "金属", authoritative_mode="脆性断裂")
    normal_brittle["targets"]["is_pre_fracture_warning"] = False
    out_mixed = aggregate_metrics([masked_brittle, visible_brittle, normal_brittle])
    assert out_mixed["pre_fracture"]["brittle_false_warning_rate"] == dict(correct=1, n=1, rate=1.0)


def test_unclamped_and_explosive_fracture_metrics():
    rows = [
        row("U1", (0, 3, 3), (0, 3, 3), "高分子", unclamped=1, explosive=0, aux_mask=(1, 0, 1, 1), aux_pred=(0.1, 0.1, 0.9, 0.1)),
        row("U1", (0, 3, 3), (0, 3, 3), "高分子", unclamped=1, explosive=0, aux_mask=(1, 0, 1, 1), aux_pred=(0.1, 0.1, 0.2, 0.1)),
        row("U2", (0, 3, 3), (0, 3, 3), "金属", unclamped=0, explosive=0, aux_mask=(1, 0, 1, 1), aux_pred=(0.1, 0.1, 0.8, 0.7)),
        row("U3", (0, 3, 3), (0, 3, 3), "金属", unclamped=1, explosive=1, aux_mask=(1, 0, 0, 0), aux_pred=(0.1, 0.1, 0.9, 0.9)),
        row("E1", (1, 1, 0), (1, 1, 0), "复材", unclamped=0, explosive=1, aux_mask=(1, 1, 1, 1), aux_pred=(0.1, 0.6, 0.1, 0.85)),
    ]
    out = aggregate_metrics(rows)
    assert out["unclamped"] == dict(n=4, positive_sources=1, tp=1, fp=1, fn=1, precision=0.5, recall=0.5, f1=0.5)
    assert out["explosive_fracture"] == dict(n=4, positive_sources=1, tp=1, fp=1, fn=0, precision=0.5, recall=1.0, f1=2/3)


def test_http_contract_and_png_requests(monkeypatch):
    monkeypatch.delenv("JEV_ARTIFACT_DIR", raising=False)
    monkeypatch.delenv("JEV_STUB_MODE", raising=False)

    seen_t_end = []

    def predictor(frames, times, t_end=None):
        assert 2 <= len(frames) <= 16 and all(f.mode == "RGB" for f in frames)
        assert len(times) == len(frames)
        seen_t_end.append(t_end)
        return prediction(mode=0)

    client = TestClient(create_app(predictor, "unit-model"))
    contract = client.get("/v1/tensile/contract").json()
    assert contract["schema_sha256"] == schema_sha256() and contract["model_identity"] == "unit-model"
    assert contract["stub_mode"] is False
    assert contract["head_specs"]["aux"]["labels"] == list(HEAD_SPECS["aux"]["labels"])
    buf = BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    frames = [base64.b64encode(buf.getvalue()).decode()] * 16
    for mat, value in [("复材", "是"), ("金属", "不适用"), ("其他(编织结构)", "不适用"), (None, "是")]:
        res = client.post(
            "/v1/jev/predict",
            json=dict(frames=frames, material_type=mat, frame_timestamps=list(range(16)), t_end=15.5),
        )
        assert res.status_code == 200
        out = res.json()
        assert out["aux"]["界面分离"]["value"] == value and out["stage"] == "pre_fracture_warning"
        assert out["probabilities"]["aux"] == [0.2, 0.6, 0.1, 0.3] and out["latency_ms"] >= 0
        assert out["stub_mode"] is False
    assert seen_t_end[-1] == 15.5

    predictor.aux_thresholds = {"界面分离": 0.7}
    # Short prefix (2 real frames) must be accepted with matching strictly increasing timestamps.
    short_res = client.post(
        "/v1/jev/predict",
        json=dict(frames=frames[:2], frame_timestamps=[0.0, 0.6], t_end=0.6),
    )
    assert short_res.status_code == 200
    assert short_res.json()["aux"]["界面分离"]["value"] == "否"

    # Invalid payloads: empty, missing timestamps, 1 frame, 17 frames, length mismatch,
    # non-increasing timestamps, frame timestamp > t_end, invalid base64/PNG.
    invalid_payloads = [
        {},
        dict(frames=frames),
        dict(frames=frames[:1], frame_timestamps=[0.0]),
        dict(frames=frames + [frames[0]], frame_timestamps=list(range(17))),
        dict(frames=frames[:4], frame_timestamps=[0.0, 1.0, 2.0]),
        dict(frames=frames, frame_timestamps=[0] * 16),
        dict(frames=frames[:2], frame_timestamps=[0.0, 1.0], t_end=0.9),
        dict(frames=["*"] * 2, frame_timestamps=[0.0, 1.0]),
        dict(frames=["YQ=="] * 2, frame_timestamps=[0.0, 1.0]),
    ]
    for payload in invalid_payloads:
        assert client.post("/v1/jev/predict", json=payload).status_code == 422

    # Without JEV_ARTIFACT_DIR or JEV_STUB_MODE, server fails closed with 503.
    unconfigured = TestClient(create_app())
    assert unconfigured.post("/v1/jev/predict", json=dict(frames=frames[:2], frame_timestamps=[0.0, 0.5])).status_code == 503

    # Explicit JEV_STUB_MODE=1 enables deterministic offline stub mode.
    monkeypatch.setenv("JEV_STUB_MODE", "1")
    stub_client = TestClient(create_app())
    assert stub_client.get("/v1/tensile/contract").json()["stub_mode"] is True
    assert stub_client.get("/v1/tensile/contract").json()["model_identity"] == "stub-offline"
    stub_resp = stub_client.post(
        "/v1/jev/predict",
        json=dict(frames=frames[:2], frame_timestamps=[0.0, 0.6], t_end=0.6, material_type="金属"),
    )
    assert stub_resp.status_code == 200
    stub_body = stub_resp.json()
    assert stub_body["stub_mode"] is True and stub_body["model_identity"] == "stub-offline"
    assert stub_body["stage"] == "unfractured" and stub_body["aux"]["界面分离"]["value"] == "不适用"
    assert stub_body["probabilities"]["aux"] == [0.0, 0.0, 0.0, 0.0]
    assert stub_body["aux"]["未夹紧"]["value"] == "否" and stub_body["aux"]["爆炸性断裂"]["value"] == "否"

    # Setting both JEV_ARTIFACT_DIR and JEV_STUB_MODE=1 must fail closed rather than silently stubbing.
    monkeypatch.setenv("JEV_ARTIFACT_DIR", "/nonexistent/artifact")
    with pytest.raises(ValueError, match="JEV_STUB_MODE"):
        create_app()

    # Mechanical guard: every HTTP route documented in script/jev_cls/README.md must exist in OpenAPI.
    import re
    from pathlib import Path
    readme_text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    documented = re.findall(r"`(GET|POST)\s+(/v1/[^\s`]+)`", readme_text)
    assert documented
    openapi_paths = client.app.openapi()["paths"]
    for method, route in documented:
        assert route in openapi_paths and method.lower() in openapi_paths[route]


def test_per_label_temperature_skips_masked_single_class_and_empty():
    z = [[-8, 8, 5, -3], [-7, 7, 4, 3], [8, -8, 3, 0]]
    y = [[0, 1, 0, 0], [0, 1, 1, 1], [1, 0, 1, 0]]
    mask = [[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 0]]
    result = fit_temperature("aux", z, y, mask, per_label=True)
    assert result["temperature"][:3] == [1.0, 1.0, 1.0]
    for label in ("视频异常", "界面分离"):
        stats = result["per_label"][label]
        assert stats["temperature"] == 1.0 and stats["n"] == 2
        assert stats["skipped_reason"] == "single_class"
        assert stats["before"] == stats["after"] and stats["before"]["nll"] > 0
    assert result["per_label"]["未夹紧"] == dict(temperature=1.0, n=0, before=None, after=None,
                                               skipped_reason="no_valid_samples")
    assert result["temperature"][3] < 1 and "skipped_reason" not in result["per_label"]["爆炸性断裂"]
    empty = fit_temperature("aux", z, y, np.zeros_like(mask), per_label=True)
    assert empty["before"] is empty["after"] is None
    assert all(col["skipped_reason"] == "no_valid_samples" for col in empty["per_label"].values())


def test_state_confusion_and_zero_positive_video_anomaly():
    rows = [row("A", (0, 3, 3), (0,), aux_pred=(0.8, 0.1, 0.1, 0.1)),
            row("B", (0, 3, 3), (1,)), row("C", (1, 0, 0), (1,)),
            row("D", (-100, -100, -100), (2,), aux_mask=(0, 0, 0, 0))]
    report = aggregate_metrics(rows)
    assert report["state"] == dict(confusion_matrix=[[1, 1, 0], [0, 1, 0], [0, 0, 0]],
                                   accuracy=dict(correct=2, n=3, rate=2/3),
                                   per_class_f1={"未断裂": 2/3, "发生断裂": 2/3, "无法判断": None}, macro_f1=2/3)
    assert report["video_anomaly"] == dict(n=3, positive_sources=0, tp=0, fp=1, fn=0,
                                          precision=0.0, recall=None, f1=None)
    assert aggregate_metrics(rows[-1:])["state"]["macro_f1"] is None
    predicted_only = aggregate_metrics(rows[:2])["state"]
    assert predicted_only["per_class_f1"]["发生断裂"] == 0
    assert predicted_only["macro_f1"] == 1/3
    rows[0]["targets"]["aux"][0] = 1
    assert aggregate_metrics(rows)["video_anomaly"]["f1"] == 1


def test_delamination_all_and_non_composite_sources():
    rows = [row("comp", (0, 3, 3), (0,))]
    for sid, mask, score in [("a", 1, .9), ("a", 1, .6), ("b", 1, .1), ("c", 0, .8)]:
        rows.append(row(sid, (0, 3, 3), (0,), "金属", aux_mask=(1, mask, 1, 1), aux_pred=(0, score, 0, 0)))
    m = aggregate_metrics(rows)
    assert m["delamination"]["n"] == 1 and m["delamination"]["fp"] == 0
    assert m["delamination_all"]["n"] == 4 and m["delamination_all"]["fp"] == 2
    assert m["delamination_non_composite"] == dict(n=3, fp=2, fpr=2/3, fp_sources=1, total_sources=2, source_fpr=.5)
    empty = aggregate_metrics(rows[:1])["delamination_non_composite"]
    assert empty["fpr"] is None and empty["source_fpr"] is None
    rows[1]["prediction"] = decode_and_gate_predictions(prediction(), False)
    with pytest.raises(ValueError, match="ungated"):
        aggregate_metrics(rows)


def test_replay_metrics_tracks_delamination_and_video_anomaly():
    from script.jev_cls.eval_metrics import replay_metrics

    timeline = {
        "sources": [
            {"source_id": "M1", "material_type": "金属", "is_composite": False,
             "state_unjudgeable_spans": [[1.0, 2.0]]},
            {"source_id": "C1", "material_type": "复材", "is_composite": True,
             "delamination_start_sec": 1.0, "state_unjudgeable_spans": []},
        ]
    }

    def build_pair(recent_k, frames_for_hidden_tick, comp_mask_for_null_ref):
        frozen, scored = [], []

        def add(sid, t_end, ref_anom, ref_delam, d_mask, aux_pred, frames=None):
            base = dict(
                source_id=sid, fold=0, recent_k=recent_k, stage="replay", step=0.5, t_end=t_end,
                frame_timestamps=frames or [0.0, max(0.1, t_end - 0.1), t_end],
                reference=dict(state="未断裂", evaluable=True, exact=True, first_separated=None,
                               warning=False, observed=t_end, anomaly_now=ref_anom, delamination=ref_delam),
                targets=dict(head_aux=[ref_anom, ref_delam or 0, 0, 0], aux_mask=[1, d_mask, 1, 1]),
            )
            frozen.append(base)
            scored.append(dict(base, prediction=decode_and_gate_predictions(prediction(aux=aux_pred), None)))

        # Metal: 0.5 visible FP, 1.0 hidden (obs in [1.0, 2.0)), 1.5 hidden (obs in [1.0, 2.0))
        add("M1", 0.5, 0, None, 0, (0.8, 0.9, 0.1, 0.1))
        add("M1", 1.0, 0, None, 0, (0.1, 0.9, 0.1, 0.1), frames=frames_for_hidden_tick)
        add("M1", 1.5, 1, None, 0, (0.9, 0.9, 0.1, 0.1), frames=frames_for_hidden_tick)
        # Composite: 0.5 pre-onset FP, 1.0 onset missed, 1.5 onset detected, 2.0 shared ref=None (ignored regardless of mask)
        add("C1", 0.5, 0, 0, 1, (0.1, 0.8, 0.1, 0.1))
        add("C1", 1.0, 0, 1, 1, (0.1, 0.2, 0.1, 0.1))
        add("C1", 1.5, 0, 1, 1, (0.1, 0.9, 0.1, 0.1))
        add("C1", 2.0, 0, None, comp_mask_for_null_ref, (0.1, 0.9, 0.1, 0.1))
        return scored, frozen

    # Cross-recent_k invariance: different frame_timestamps and targets.aux_mask must yield identical event metrics.
    out_k4 = replay_metrics(*build_pair(4, [0.2, 0.8, 1.0], 1), timeline=timeline)
    out_k8 = replay_metrics(*build_pair(8, [1.1, 1.3, 1.5], 0), timeline=timeline)
    assert out_k4 == out_k8
    assert out_k4["delamination"]["available"] is True
    nc = out_k4["delamination"]["non_composite"]
    assert nc["ticks"] == 1 and nc["fp_ticks"] == 1 and nc["fp_episodes"] == 1
    assert nc["fp_sources"] == 1 and nc["total_sources"] == 1 and nc["source_fpr"] == 1.0 and nc["gated_ticks"] == 0
    comp = out_k4["delamination"]["composite"]
    assert comp["eligible_sources"] == 1 and comp["detected_sources"] == 1 and comp["missed_sources"] == 0
    assert comp["delays"] == pytest.approx([0.5]) and comp["neg_ticks"] == 1 and comp["fp_ticks"] == 1
    anom = out_k4["video_anomaly"]
    assert anom["n"] == 7 and anom["tp"] == 1 and anom["fp"] == 1 and anom["fn"] == 0 and anom["fp_episodes"] == 1

    # Without timeline and without row-level material metadata, delamination is explicitly unavailable (never fake 0).
    scored, frozen = build_pair(4, [0.2, 0.8, 1.0], 1)
    out_no_tl = replay_metrics(scored, frozen)
    assert out_no_tl["delamination"] == dict(available=False, reason="missing_material_metadata",
                                             non_composite=None, composite=None)
    # Timeline missing a source or missing material fields must fail closed.
    with pytest.raises(ValueError, match="missing source"):
        replay_metrics(scored, frozen, timeline={"sources": [timeline["sources"][0]]})
    with pytest.raises(ValueError, match="missing valid material_type"):
        replay_metrics(scored, frozen, timeline={"sources": [{"source_id": "M1"}, timeline["sources"][1]]})


def test_replay_rejects_mixed_recent_windows():
    from script.jev_cls.eval_metrics import replay_metrics

    frozen = [dict(source_id="X", fold=0, recent_k=4, step=.5, stage="replay", t_end=t,
                   recent_window_sec=w) for t, w in ((.6, 2.), (1.1, 1.))]
    for legacy in (False, True):
        if legacy:
            del frozen[0]["recent_window_sec"]
        scored = [dict(r, prediction={"stage": "uncertain"}) for r in frozen]
        with pytest.raises(ValueError, match="sampling budget"):
            replay_metrics(scored, frozen)
