"""Four streaming heads. Class indices follow the tuple order; unknown is a trained class."""

from math import isfinite

from .timeline import fields_of

STATE_LABELS = ("未断裂", "发生断裂", "无法判断")
MODE_LABELS = ("韧性断裂", "半脆半韧断裂", "脆性断裂", "无法判断")
SITE_LABELS = ("标距内", "标距外非根部", "夹持根部", "无法判断")
AUX_LABELS = ("视频异常", "界面分离")
DISABLED_SLOTS = ("未夹紧", "爆炸性断裂")
UNKNOWN = "无法判断"


def _state(entry, t_end, spans):
    pre, post = entry.get("t_frac_pre"), entry.get("t_frac_post")
    if post is None and entry.get("source_state") == "未断裂":
        return "未断裂"
    if pre is not None and post is not None and entry.get("fracture_window_unjudgeable"):
        if t_end >= pre and any(start <= min(post, t_end) and stop > pre for start, stop in spans):
            return UNKNOWN
    if post is not None and t_end >= post:
        return "发生断裂"
    # pre is the last intact frame. Between the two observations, state is unknown.
    return "未断裂" if pre is not None and t_end <= pre else UNKNOWN


def derive_streaming_target(entry, t_end, frame_timestamps):
    """Derive from an observed prefix. Anomaly fires at >=50% hits or any last-four hit."""
    entry = fields_of(entry)
    times = list(frame_timestamps)
    if not isfinite(t_end) or t_end < 0 or not times:
        raise ValueError("a finite nonnegative end time and sampled frames are required")
    if any(not 0 <= t <= t_end for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("sampled times must strictly increase within the observed prefix")
    spans = entry.get("video_anomaly_spans", ())
    hits = [any(start <= t < stop for start, stop in spans) for t in times]
    anomaly = any(hits[-4:]) or 2 * sum(hits) >= len(times)
    state = _state(entry, t_end, spans)
    necking = entry.get("t_necking_start")
    warning = state == "未断裂" and necking is not None and t_end >= necking

    mode = site = UNKNOWN
    if warning or state == "发生断裂":
        site = entry.get("authoritative_site")
        mode = "韧性断裂" if warning else entry.get("authoritative_mode")
    composite = entry["is_composite"]
    onset = entry.get("delamination_start_sec")
    return {
        "head_state": state,
        "head_mode": mode if mode in MODE_LABELS else UNKNOWN,
        "head_site": site if site in SITE_LABELS else UNKNOWN,
        "head_aux": [int(anomaly), int(composite and onset is not None and t_end >= onset)],
        "aux_mask": [1, int(composite)],
        "is_pre_fracture_warning": warning,
    }


def apply_inference_gate(pred, is_composite):
    """Gate decoded predictions (state, mode, site, video_anomaly, delamination)."""
    state, mode, site = pred["state"], pred["mode"], pred["site"]
    if state not in STATE_LABELS or mode not in MODE_LABELS or site not in SITE_LABELS:
        raise ValueError("predictions must use the four-head label vocabulary")
    out = dict(pred)
    if not is_composite:
        out["delamination"] = "不适用"
    if state == "发生断裂":
        out["stage"] = "fracture_event"
    elif state == "未断裂" and (mode != UNKNOWN or site != UNKNOWN):
        out["stage"] = "pre_fracture_warning"
    else:
        out["stage"] = "unfractured" if state == "未断裂" else "unknown"
    for slot in DISABLED_SLOTS:
        out[slot] = {"status": "disabled_insufficient_sources", "value": None}
    return out
