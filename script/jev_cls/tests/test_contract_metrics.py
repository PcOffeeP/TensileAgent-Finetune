import base64
from io import BytesIO

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from script.jev_cls.eval_metrics import aggregate_metrics, fit_temperature, probabilities
from script.jev_cls.schema import DISABLED_SLOTS, HEAD_SPECS, decode_and_gate_predictions, schema_sha256
from script.jev_cls.serve_fastapi import create_app


def prediction(state=0, mode=3, site=3, aux=(0.2, 0.6)):
    return dict(state=np.eye(3)[state], mode=np.eye(4)[mode], site=np.eye(4)[site], aux=aux)


def test_schema_and_gating():
    probs = prediction(mode=0)
    out = decode_and_gate_predictions(probs, False)
    assert out["stage"] == "pre_fracture_warning"
    assert out["aux"]["界面分离"] == {"value": "不适用", "prob": None, "applicable": False}
    assert out["disabled_slots"] == {s: dict(status="disabled_insufficient_sources", value=None) for s in DISABLED_SLOTS}
    assert decode_and_gate_predictions(probs, None)["aux"]["界面分离"]["value"] == "是"
    assert decode_and_gate_predictions(probs, True, {"界面分离": 0.8})["aux"]["界面分离"]["value"] == "否"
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
    z = [[10, 1000], [10, -400], [-10, 3]]
    mask = [[1, 0], [1, 0], [1, 0]]
    aux = fit_temperature("aux", z, [[1, 1], [0, 1], [0, 1]], mask)
    assert aux["n"] == 3 and aux["before"]["nll"] > aux["after"]["nll"]
    assert fit_temperature("aux", z, [[1, 1]] * 3, np.zeros((3, 2)))["n"] == 0


def row(sid, truth, pred, mat="复材", delam=1, **meta):
    return dict(source_id=sid, material_type=mat, is_composite=mat == "复材",
                targets=dict(state=truth[0], mode=truth[1], site=truth[2], aux=[0, delam], aux_mask=[1, 1]),
                prediction=decode_and_gate_predictions(prediction(*pred), mat == "复材"), **meta)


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
    pre = out["pre_fracture"]
    assert pre["warning_accuracy"]["rate"] == 0.75
    assert pre["brittle_false_warning_rate"]["rate"] == 1
    assert pre["mean_lead_seconds"] == 5 and pre["warned_ductile_sources"] == 2


def test_http_contract_and_png_requests():
    def predictor(frames, times=None):
        if times is not None:
            assert times == list(range(16))
        assert len(frames) == 16 and all(f.mode == "RGB" for f in frames)
        return prediction(mode=0)

    client = TestClient(create_app(predictor, "unit-model"))
    contract = client.get("/v1/tensile/contract").json()
    assert contract["schema_sha256"] == schema_sha256() and contract["model_identity"] == "unit-model"
    assert contract["head_specs"]["aux"]["labels"] == list(HEAD_SPECS["aux"]["labels"])
    buf = BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    frames = [base64.b64encode(buf.getvalue()).decode()] * 16
    for mat, value in [("复材", "是"), ("金属", "不适用"), ("其他(编织结构)", "不适用"), (None, "是")]:
        res = client.post("/v1/jev/predict", json=dict(frames=frames, material_type=mat, frame_timestamps=list(range(16))))
        assert res.status_code == 200
        out = res.json()
        assert out["aux"]["界面分离"]["value"] == value and out["stage"] == "pre_fracture_warning"
        assert out["probabilities"]["aux"] == [0.2, 0.6] and out["latency_ms"] >= 0
    for payload in [{}, dict(frames=frames[:15]), dict(frames=frames, frame_timestamps=[0]*16), dict(frames=["*"] * 16), dict(frames=["YQ=="] * 16)]:
        assert client.post("/v1/jev/predict", json=payload).status_code == 422
    # Mechanical guard: every HTTP route documented in script/jev_cls/README.md must exist in OpenAPI.
    import re
    from pathlib import Path
    readme_text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    documented = re.findall(r"`(GET|POST)\s+(/v1/[^\s`]+)`", readme_text)
    assert documented
    openapi_paths = client.app.openapi()["paths"]
    for method, route in documented:
        assert route in openapi_paths and method.lower() in openapi_paths[route]
