"""One validation contract for interactive review and training export."""
from math import isfinite

from .timeline import bounds, merge_spans
from .derive_labels import SITE_LABELS

AUX_MIGRATION_FIELDS = ("has_unclamped", "unclamped_start_sec", "has_explosive_fracture")

ANOMALY_TYPES = (
    "severe_occlusion",
    "upper_grip_hidden",
    "lower_grip_hidden",
    "blur_low_res",
    "frame_jump",
    "camera_shift",
    "other",
)

OVERRIDABLE_SOURCE_FIELDS = (
    "source_state",
    "authoritative_mode",
    "authoritative_site",
    "t_frac_pre",
    "t_frac_post",
    "fracture_frame_pre",
    "fracture_frame_post",
)
MODE_LABELS = ("韧性断裂", "脆性断裂", "半脆半韧断裂", "无法判断")


def normalize_anomaly_records(records, *, duration=None):
    """Validate typed anomaly records and derive merged ordinary/severe spans."""
    normalized = []
    for raw in records or ():
        start = float(raw["start"])
        end = float(raw["end"])
        kind = raw.get("type")
        if kind not in ANOMALY_TYPES:
            raise ValueError(f"未知异常类型: {kind}")
        if not (isfinite(start) and isfinite(end)) or start < 0 or end <= start:
            raise ValueError("异常区间起止时间无效")
        if duration is not None and end > duration:
            raise ValueError("异常区间超出片长")
        severe = True if kind == "severe_occlusion" else bool(raw.get("severe", False))
        normalized.append({"start": start, "end": end, "type": kind, "severe": severe})
    normalized.sort(key=lambda r: (r["start"], r["end"], r["type"], r["severe"]))
    ordinary = merge_spans([(r["start"], r["end"]) for r in normalized])
    severe_spans = merge_spans([(r["start"], r["end"]) for r in normalized if r["severe"]])
    return normalized, ordinary, severe_spans


def records_from_spans(video_anomaly_spans, state_unjudgeable_spans):
    """Build fallback typed anomaly records from legacy ordinary/severe span arrays."""
    ordinary = merge_spans(video_anomaly_spans or ())
    severe = merge_spans(state_unjudgeable_spans or ())
    records = [{"start": a, "end": b, "type": "severe_occlusion", "severe": True} for a, b in severe]
    for a, b in ordinary:
        cur = a
        for sa, sb in severe:
            if sb <= cur or sa >= b:
                continue
            if sa > cur:
                records.append({"start": cur, "end": sa, "type": "other", "severe": False})
            cur = max(cur, sb)
        if cur < b:
            records.append({"start": cur, "end": b, "type": "other", "severe": False})
    records.sort(key=lambda r: (r["start"], r["end"], r["type"]))
    return records


def backfill_aux_fields(entry, original):
    """Backfill missing v2 aux fields from authoritative source metadata without overwriting explicit values."""
    out = dict(entry)
    for field in AUX_MIGRATION_FIELDS:
        if field not in out:
            out[field] = original.get(field)
    return out


def check_review(entry, *, pts=None, require_review=True):
    """Reject inconsistent edits even in drafts. Never infer a decision from a blank."""
    if require_review and (entry.get("qa_status") != "reviewed" or entry.get("review_version") != 2):
        raise ValueError("仅可导出已按 v2 逐项确认的时间轴")
    duration = entry["duration_sec"]
    if not isfinite(duration) or duration <= 0:
        raise ValueError("视频时长无效")
    low, high = bounds(entry)
    precise = entry.get("t_frac_pre") is not None
    state = entry["source_state"]
    if state not in ("未断裂", "发生断裂", "无法判断"):
        raise ValueError("未知断裂状态")
    if entry.get("authoritative_mode") is not None and entry["authoritative_mode"] not in MODE_LABELS:
        raise ValueError("未知断裂模式")
    if entry.get("authoritative_site") is not None and entry["authoritative_site"] not in SITE_LABELS:
        raise ValueError("未知断裂位置")
    if precise != (entry.get("t_frac_post") is not None) or (precise and any(
            entry.get(k) is not None for k in ("fracture_range_lower_sec", "fracture_range_upper_sec"))):
        raise ValueError("精确前后帧与断裂范围冲突")
    if state == "发生断裂":
        if low is None or high is None or not low < high:
            raise ValueError("断裂源需满足最后连通帧早于首次分离帧")
        if require_review and not precise and entry.get("boundary_reviewed") is not True:
            raise ValueError("请复核断裂范围")
    elif high is not None or (state == "未断裂" and low is not None):
        raise ValueError("未断源不能填写断裂范围，结局不明源仅可填写下界")
    elif state == "无法判断" and require_review and entry.get("boundary_reviewed") is not True:
        raise ValueError("请记录最晚确认连通帧或明确全片不可判")

    neck = entry.get("t_necking_start")
    onset = entry.get("delamination_start_sec")
    unclamped_onset = entry.get("unclamped_start_sec")
    for t in (low, high, neck, onset, unclamped_onset):
        if t is not None and (not 0 <= t < duration or (pts is not None and t not in pts)):
            raise ValueError(f"{t} 秒不是有效 ROI 帧，请重新逐帧打点")
    if pts is not None and precise:
        for side in ("pre", "post"):
            idx = entry["fracture_frame_" + side]
            if not 0 <= idx < len(pts) or pts[idx] != entry["t_frac_" + side]:
                raise ValueError("精确断裂帧和当前 ROI 时间轴不符")
    status = entry.get("necking_status", "pending")
    if status not in ("has_necking", "no_visible_necking", "unjudgeable", "pending"):
        raise ValueError("颈缩状态无效")
    if require_review and status == "pending":
        raise ValueError("请明确颈缩判断")
    if (status == "has_necking") != (neck is not None):
        raise ValueError("有颈缩须填写起点，其他状态不能填起点")
    if neck is not None:
        if state != "未断裂" and (low is None or neck > low):
            raise ValueError("颈缩起点必须在最后确认连通帧及以前")
        if require_review and entry.get("necking_site") not in SITE_LABELS:
            raise ValueError("请记录颈缩部位，可选无法判断")
    elif entry.get("necking_site") is not None:
        raise ValueError("无颈缩起点不能填写部位")

    has = entry.get("has_delamination")
    if entry["is_composite"] != (entry["material_type"] == "复材"):
        raise ValueError("材料类型不一致")
    if not entry["is_composite"] and (has is not False or onset is not None):
        raise ValueError("非复材不能填写分层")
    if entry["is_composite"] and require_review and (
            entry.get("delamination_reviewed") is not True or "has_delamination" not in entry):
        raise ValueError("请明确分层判断")
    if (has is not None and type(has) is not bool) or (
            (has is True) != (onset is not None) and (require_review or onset is not None)):
        raise ValueError("分层判断和分层起点不一致")

    if require_review and ("has_unclamped" not in entry or "has_explosive_fracture" not in entry):
        raise ValueError("缺少未夹紧或爆炸性断裂字段，请先完成 v2 迁移或核对")
    has_unclamped = entry.get("has_unclamped", False)
    if (has_unclamped is not None and type(has_unclamped) is not bool) or (
            (has_unclamped is True) != (unclamped_onset is not None) and (require_review or unclamped_onset is not None)):
        raise ValueError("未夹紧判断和未夹紧起点不一致")
    has_explosive = entry.get("has_explosive_fracture", False)
    if has_explosive is not None and type(has_explosive) is not bool:
        raise ValueError("爆炸性断裂判断无效")
    if state == "未断裂" and has_explosive is True:
        raise ValueError("未断裂源不能标注为爆炸性断裂")

    ordinary = merge_spans(entry.get("video_anomaly_spans", []))
    severe = merge_spans(entry.get("state_unjudgeable_spans", []))
    if any(b > duration for a, b in ordinary + severe):
        raise ValueError("异常区间超出片长")
    if any(not any(a <= start < stop <= b for a, b in ordinary) for start, stop in severe):
        raise ValueError("严重遮挡必须同时计入视频异常")
    if not precise and any(t is not None and a <= t < b for t in (low, high) for a, b in severe):
        raise ValueError("手工确认的连通或分离帧不能位于严重遮挡区间")
    if any(t is not None and a <= t < b for t in (neck, onset, unclamped_onset) for a, b in severe):
        raise ValueError("严重遮挡时不能标记首次可见现象")
    if entry.get("anomaly_records") is not None:
        normalize_anomaly_records(entry["anomaly_records"], duration=duration)
    if require_review:
        if (entry.get("anomaly_reviewed") is not True or entry.get("source_video_anomaly_unknown")
                or entry.get("source_video_anomaly_unlocalized") or entry.get("video_anomaly_unknown_spans")):
            raise ValueError("请核实全片异常区间并消解未知标记")
        if bool(entry.get("fracture_window_unjudgeable")) != window_hidden(entry):
            raise ValueError("断裂窗口遮挡标记与区间不一致")


def window_hidden(entry):
    low, high = bounds(entry)
    return high is not None and low is not None and any(
        a <= high and b > low for a, b in entry.get("state_unjudgeable_spans", ()))

def check_authority(entry, original):
    """Apply the same immutable source contract at each export boundary."""
    override = entry.get("source_label_override")
    override_orig = override.get("original") if isinstance(override, dict) else None
    for field in ("source_id", "material_type", "fold_assignment", "total_frames", "duration_sec"):
        if entry[field] != original[field]:
            raise ValueError(f"{entry['source_id']} stale source metadata: {field}")
    for field in OVERRIDABLE_SOURCE_FIELDS:
        if entry[field] != original[field]:
            if isinstance(override_orig, dict) and field in override_orig and override_orig[field] == original[field]:
                continue
            raise ValueError(f"{entry['source_id']} stale source metadata: {field}")
    if original["source_video_anomaly_unlocalized"] and (
            entry.get("anomaly_reviewed") is not True or entry.get("source_video_anomaly_unlocalized")):
        raise ValueError(f"{entry['source_id']} unlocalized anomaly not reviewed")
