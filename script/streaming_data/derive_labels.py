"""Four streaming heads. Class indices follow the tuple order; unknown is a trained class."""

from bisect import bisect_left
from math import isfinite, ulp

from .timeline import bounds, fields_of

STATE_LABELS = ("未断裂", "发生断裂", "无法判断")
MODE_LABELS = ("韧性断裂", "半脆半韧断裂", "脆性断裂", "无法判断")
SITE_LABELS = ("标距内", "标距外非根部", "夹持根部", "无法判断")
AUX_LABELS = ("视频异常", "界面分离", "未夹紧", "爆炸性断裂")
DISABLED_SLOTS = ()
UNKNOWN = "无法判断"


def _state(entry, observed, visible):
    low, high = bounds(entry)
    if not visible:
        return UNKNOWN
    if high is not None and observed >= high:
        return "发生断裂" if visible[-1] >= high else UNKNOWN
    if entry.get("source_state") == "未断裂" or (low is not None and observed <= low):
        return "未断裂"
    return UNKNOWN


def _recent_slice(times, label_window_sec):
    if label_window_sec is None:
        return slice(-4, None)
    if isinstance(label_window_sec, bool) or not isfinite(label_window_sec) or label_window_sec < 0:
        raise ValueError("label_window_sec must be finite and nonnegative")
    if not times:
        return slice(0, None)
    observed = times[-1]
    tol = max(1e-9, 8.0 * ulp(max(abs(observed), abs(label_window_sec), 1.0)))
    return slice(bisect_left(times, observed - label_window_sec - tol), None)


def _visible(times, hidden):
    return [t for t in times if not any(a <= t < b for a, b in hidden)]


def recent_visible_times(times, hidden, *, label_window_sec: float | None = None):
    return _visible(times[_recent_slice(times, label_window_sec)], hidden)


def derive_streaming_target(entry, t_end, frame_timestamps, *, label_window_sec: float | None = None):
    """Derive from an observed prefix. Anomaly fires at >=50% hits or any recent hit."""
    entry = fields_of(entry)
    times = list(frame_timestamps)
    if not isfinite(t_end) or t_end < 0 or not times:
        raise ValueError("a finite nonnegative end time and sampled frames are required")
    if any(not 0 <= t <= t_end for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("sampled times must strictly increase within the observed prefix")
    observed = times[-1]
    spans = entry.get("video_anomaly_spans", ())
    hidden = entry.get("state_unjudgeable_spans", ())
    recent = _recent_slice(times, label_window_sec)
    recent_visible = _visible(times[recent], hidden)
    hits = [any(start <= t < stop for start, stop in spans) for t in times]
    anomaly = any(hits[recent]) or 2 * sum(hits) >= len(times)
    unknown_spans = entry.get("video_anomaly_unknown_spans", ())
    unknown_hits = [any(start <= t < stop for start, stop in unknown_spans) for t in times]
    possible_hits = [h or u for h, u in zip(hits, unknown_hits)]
    anomaly_possible = (
        bool(entry.get("source_video_anomaly_unknown"))
        or bool(entry.get("source_video_anomaly_unlocalized"))
        or any(possible_hits[recent])
        or 2 * sum(possible_hits) >= len(times)
    )
    anomaly_bit = int(anomaly)
    anomaly_mask = 1 if anomaly or not anomaly_possible else 0
    state = _state(entry, observed, recent_visible)
    necking = entry.get("t_necking_start")
    warning = state == "未断裂" and necking is not None and recent_visible[-1] >= necking

    mode = site = UNKNOWN
    if warning or state == "发生断裂":
        site = entry.get("authoritative_site")
        mode = "韧性断裂" if warning else entry.get("authoritative_mode")
    composite = entry["is_composite"]
    onset = entry.get("delamination_start_sec")
    has_delam = entry.get("has_delamination")
    if not composite:
        if has_delam is True or onset is not None:
            raise ValueError("non-composite source cannot have delamination or an onset")
        delam_label, delam_mask = 0, int(bool(recent_visible))
    elif onset is not None:
        delam_label, delam_mask = int(observed >= onset), 1
    elif has_delam is False:
        delam_label, delam_mask = 0, 1
    else:
        # Delamination occurred or is unknown, but onset timestamp is not yet localized:
        # mask out supervision rather than emitting a false negative.
        delam_label, delam_mask = 0, 0
    if not recent_visible or (onset is not None and observed >= onset > recent_visible[-1]):
        delam_mask = 0
    unclamped_onset = entry.get("unclamped_start_sec")
    has_unclamped = entry.get("has_unclamped", False)
    if unclamped_onset is not None:
        unclamped_label, unclamped_mask = int(observed >= unclamped_onset), 1
        if not recent_visible or observed >= unclamped_onset > recent_visible[-1]:
            unclamped_mask = 0
    elif has_unclamped is False:
        unclamped_label, unclamped_mask = 0, (1 if recent_visible else 0)
    else:
        unclamped_label, unclamped_mask = 0, 0
    has_explosive = entry.get("has_explosive_fracture", False)
    if state == "未断裂":
        explosive_label, explosive_mask = 0, 1
    elif state == "发生断裂":
        if has_explosive is True:
            explosive_label, explosive_mask = 1, 1
        elif has_explosive is False:
            explosive_label, explosive_mask = 0, 1
        else:
            explosive_label, explosive_mask = 0, 0
    else:
        explosive_label, explosive_mask = 0, 0
    # An unreviewable precursor is not a negative warning example.
    ignore_warning = state == "未断裂" and (
        entry.get("necking_status") == "unjudgeable" or
        (necking is not None and observed >= necking and not warning))
    if warning and entry.get("source_state") in ("未断裂", "无法判断"):
        site = UNKNOWN  # No confirmed final break location to forecast.
    return {
        "head_state": state,
        "head_mode": -100 if ignore_warning else (mode if mode in MODE_LABELS else UNKNOWN),
        "head_site": -100 if ignore_warning else (site if site in SITE_LABELS else UNKNOWN),
        "head_aux": [anomaly_bit, delam_label, unclamped_label, explosive_label],
        "aux_mask": [anomaly_mask, delam_mask, unclamped_mask, explosive_mask],
        "is_pre_fracture_warning": None if ignore_warning else warning,
    }


def apply_inference_gate(pred, is_composite):
    """Gate decoded predictions (state, mode, site, video_anomaly, delamination, unclamped, explosive_fracture)."""
    state, mode, site = pred["state"], pred["mode"], pred["site"]
    if state not in STATE_LABELS or mode not in MODE_LABELS or site not in SITE_LABELS:
        raise ValueError("predictions must use the four-head label vocabulary")
    out = dict(pred)
    if is_composite is False:
        out["delamination"] = "不适用"
    if state == "发生断裂":
        out["stage"] = "fracture_event"
    elif state == "未断裂" and (mode != UNKNOWN or site != UNKNOWN):
        out["stage"] = "pre_fracture_warning"
    else:
        out["stage"] = "unfractured" if state == "未断裂" else "uncertain"
    for slot in DISABLED_SLOTS:
        out[slot] = {"status": "disabled_insufficient_sources", "value": None}
    return out
