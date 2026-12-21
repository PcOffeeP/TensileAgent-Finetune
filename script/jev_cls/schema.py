"""Public Jev prediction contract, shared by training, evaluation and serving."""
import hashlib
import json
import math

HEAD_SPECS = {
    "state": {"type": "softmax", "labels": ("未断裂", "发生断裂", "无法判断")},
    "mode": {"type": "softmax", "labels": ("韧性断裂", "半脆半韧断裂", "脆性断裂", "无法判断")},
    "site": {"type": "softmax", "labels": ("标距内", "标距外非根部", "夹持根部", "无法判断")},
    "aux": {"type": "sigmoid", "labels": ("视频异常", "界面分离", "未夹紧", "爆炸性断裂")},
}
DISABLED_SLOTS = ()
SCHEMA_VERSION = "tensile-jev-4head/2"
MATERIALS = ("金属", "复材", "高分子", "其他(编织结构)", "其他(无机非)")


def schema_sha256():
    # The query order and label order are both part of the checkpoint layout.
    payload = [SCHEMA_VERSION, list(HEAD_SPECS.items()), DISABLED_SLOTS]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def decode_and_gate_predictions(probs: dict, is_composite: bool | None,
                                thresholds: dict | None = None) -> dict:
    thresholds = thresholds or {}
    result = {}
    for head, spec in HEAD_SPECS.items():
        labels = spec["labels"]
        values = [float(p) for p in probs[head]]
        if len(values) != len(labels) or not all(0 <= p <= 1 for p in values):
            raise ValueError(f"{head}: invalid probability vector")
        if head != "aux":
            if not math.isclose(sum(values), 1.0, abs_tol=1e-5):
                raise ValueError(f"{head}: softmax probabilities must sum to one")
            i = max(range(len(labels)), key=values.__getitem__)
            result[head] = {"value": labels[i], "prob": values[i]}
        else:
            result[head] = {}
            for label, p in zip(labels, values):
                threshold = thresholds.get(label, 0.5)
                if not 0 <= threshold <= 1:
                    raise ValueError(f"{label}: invalid threshold")
                applicable = label != "界面分离" or is_composite is not False
                result[head][label] = {"value": ("是" if p >= threshold else "否") if applicable else "不适用",
                                       "prob": p if applicable else None, "applicable": applicable}
    state = result["state"]["value"]
    stage = {"发生断裂": "fracture_event", "无法判断": "uncertain", "未断裂": "unfractured"}[state]
    if state == "未断裂" and any(result[h]["value"] != "无法判断" for h in ("mode", "site")):
        stage = "pre_fracture_warning"
    return dict(result, stage=stage, disabled_slots={
        label: {"status": "disabled_insufficient_sources", "value": None} for label in DISABLED_SLOTS})
