"""Plan event-rich prefixes and a separate, label-independent replay clock."""
from bisect import bisect_left, bisect_right
from math import ceil, isfinite

from .derive_labels import derive_streaming_target
from .timeline import bounds


def event_anchors(entry, pts, *, intact_stride_sec=None, max_extra_intact=0):
    """Select actual observations in priority order, retaining every skip reason."""
    if (intact_stride_sec is None) != (max_extra_intact == 0):
        raise ValueError("intact_stride_sec and max_extra_intact must both be set or both omitted")
    if intact_stride_sec is not None:
        if isinstance(intact_stride_sec, bool) or not isfinite(intact_stride_sec) or intact_stride_sec <= 0:
            raise ValueError(f"intact_stride_sec must be finite and > 0, got {intact_stride_sec!r}")
        if isinstance(max_extra_intact, bool) or not isinstance(max_extra_intact, int) or max_extra_intact <= 0:
            raise ValueError(f"max_extra_intact must be a positive int, got {max_extra_intact!r}")
    low, high = bounds(entry)
    neck = entry.get("t_necking_start")
    end = pts[-1]
    first = max(0.6, pts[1])
    selected, skipped = {}, []

    def add(name, t, *, left=0, right=end):
        i = bisect_right(pts, min(t, end)) - 1
        if i < 1 or not max(first, left) <= pts[i] <= right:
            reason = "outside_window"
        elif i in selected:
            reason = "same_frame"
        elif any(abs(pts[i] - pts[j]) < 0.25 - 1e-9 for j in selected):
            reason = "spacing"
        else:
            selected[i] = name
            return
        skipped.append(dict(reason=reason, stage=name, requested=t))

    def spread(name, a, b, count):
        a = max(a, first)
        if b < a:
            skipped.append(dict(reason="empty_window", stage=name))
            return
        for n in range(count):
            add(name, a + (b - a) * n / (count - 1), left=a, right=b)

    if high is not None:
        add("first_separated", high)
    if low is not None:
        add("last_intact", low)
        if high is not None and bisect_left(pts, high) - bisect_right(pts, low) >= 1:
            add("transition", (low + high) / 2, left=pts[bisect_right(pts, low)])
    if neck is not None:
        add("necking", neck)
    onset = entry.get("delamination_start_sec")
    if onset is not None:
        add("delamination", onset)
    unclamped = entry.get("unclamped_start_sec")
    if unclamped is not None:
        add("unclamped", unclamped)
    for key in ("state_unjudgeable_spans", "video_anomaly_spans"):
        for a, b in entry[key]:
            i = bisect_left(pts, b) - 1
            if i >= 0 and pts[i] >= a:
                add(key, pts[i])
            else:
                skipped.append(dict(stage=key, reason="no_frame", requested=a))
            if b <= end:
                add("recovery", pts[bisect_left(pts, b)])
    if high is not None:
        for delta in (0.3, 0.6, 1.0):
            add("early_post", high + delta)
        if end - high >= 2:
            add("tail", end)
            add("stable", high + 2.5)
    if onset is not None:
        for delta in (-1, 0.5, 1.5):
            add("layer_before" if delta < 0 else "layer_after", onset + delta)
    if unclamped is not None:
        for delta in (-1.0, 0.5, 1.5):
            add("unclamped_before" if delta < 0 else "unclamped_after", unclamped + delta)
    intact = end if entry["source_state"] == "未断裂" else low
    if intact is not None:
        if neck is not None:
            spread("warning", neck + 0.3, intact, 3)
        limit = (neck if neck is not None else intact) - 0.5
        spread("intact", first, limit, 3)
        if intact_stride_sec is not None and limit > first:
            bad_spans = (*entry.get("state_unjudgeable_spans", ()), *entry.get("video_anomaly_spans", ()))
            valid = []
            seen_cand = set()
            k = 1
            while True:
                t_req = first + k * intact_stride_sec
                if t_req >= limit:
                    break
                k += 1
                i = bisect_right(pts, min(t_req, limit)) - 1
                if i < 1 or not first <= pts[i] <= limit:
                    skipped.append(dict(reason="outside_window", stage="intact_extra", requested=t_req))
                    continue
                if i in selected or i in seen_cand:
                    skipped.append(dict(reason="same_frame", stage="intact_extra", requested=t_req))
                    continue
                t_act = pts[i]
                if any(abs(t_act - pts[j]) < 0.25 - 1e-9 for j in selected):
                    skipped.append(dict(reason="spacing", stage="intact_extra", requested=t_req))
                    continue
                if any(a <= t_act <= b for a, b in bad_spans):
                    skipped.append(dict(reason="bad_span", stage="intact_extra", requested=t_req))
                    continue
                if derive_streaming_target(entry, t_act, [t_act])["head_state"] != "未断裂":
                    skipped.append(dict(reason="non_intact_target", stage="intact_extra", requested=t_req))
                    continue
                seen_cand.add(i)
                valid.append(t_act)
            if len(valid) > max_extra_intact:
                if max_extra_intact == 1:
                    chosen = [valid[0]]
                else:
                    chosen = [valid[round(j * (len(valid) - 1) / (max_extra_intact - 1))]
                              for j in range(max_extra_intact)]
            else:
                chosen = valid
            for t_act in chosen:
                add("intact_extra", t_act, left=first, right=limit)
        if first > limit and first <= intact:
            add("short_intact", first, right=intact)
    if entry["source_state"] == "无法判断":
        spread("uncertain", first if low is None else low + 0.25, end, 3)
    if not selected:
        add("fallback", end)
    if not selected:
        raise ValueError(f"{entry['source_id']} has no admissible prefix")
    return [dict(stage=selected[i], t_end=pts[i], end_frame=i) for i in sorted(selected)], skipped


def replay_anchors(pts, duration, step):
    if not isfinite(step) or step < 0.001:
        raise ValueError("replay step must be at least 0.001 s")
    first = max(0.6, pts[1])
    for n in range(ceil((duration - first) / step) + 1):
        t = round(first + n * step, 9)
        if t <= duration:
            yield dict(stage="replay", t_end=t, end_frame=bisect_right(pts, t) - 1)


def reference_event(entry, pts, i):
    """Shared evaluation label at the observed frame, independent of the frame budget."""
    t = pts[i]
    target = derive_streaming_target(entry, t, [t])
    _, high = bounds(entry)
    return dict(observed=t, state=target["head_state"], warning=target["is_pre_fracture_warning"],
                first_separated=high, exact=entry.get("t_frac_post") is not None,
                evaluable=target["head_state"] != "无法判断", anomaly_now=target["head_aux"][0],
                delamination=target["head_aux"][1] if target["aux_mask"][1] else None,
                unclamped=target["head_aux"][2] if target["aux_mask"][2] else None,
                explosive_fracture=target["head_aux"][3] if target["aux_mask"][3] else None)
