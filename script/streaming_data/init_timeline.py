"""Export an editable source timeline draft with python -m script.streaming_data.init_timeline."""

import argparse
import csv
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from script.five_label.subvideo_review.server import ReviewApp

from .derive_labels import MODE_LABELS, SITE_LABELS
from .timeline import SourceTimeline, merge_spans

DATA = Path(__file__).resolve().parents[2] / "data"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latest_confirmed(revisions, *, candidates=None):
    """Select the latest revision per matched candidate identity first, then keep only confirmed."""
    latest = {}
    for review in revisions:
        cid = review.get("candidate_id")
        if not cid:
            continue
        if candidates is not None:
            candidate = candidates.get(cid)
            if candidate is None or not ReviewApp.matches(review, candidate):
                continue
        created = datetime.fromisoformat(review["created_at"])
        if cid not in latest or created >= latest[cid][0]:
            latest[cid] = (created, review)
    return {
        cid: review
        for cid, (_, review) in latest.items()
        if review.get("review_status") == "confirmed"
    }


def _assignments(data, source_ids):
    folder = data / "splits/three-fold"
    test = set(_read(folder / "test.json")["video_ids"])
    excluded = {e["source_id"] for e in _read(data / "splits/dev-exclusions.json")["excluded_dev_sources"]}
    assignments = {sid: {} for sid in source_ids}
    if not excluded <= source_ids - test:
        raise ValueError("dev exclusions must be development sources")
    for i in range(3):
        fold = f"fold_{i}"
        groups = {role: set(_read(folder / f"{fold}_{role}.json")["video_ids"])
                  for role in ("train", "val")}
        groups["test"] = test
        if set.union(*groups.values()) != source_ids or sum(map(len, groups.values())) != len(source_ids):
            raise ValueError(f"{fold} must partition the annotated sources exactly once")
        for role, ids in groups.items():
            for sid in ids:
                assignments[sid][fold] = "excluded" if sid in excluded else role
    return assignments


def _anchor(value, media):
    if value in ("无", ""):
        return None, None
    index = int(value)
    if not 0 <= index < media["total_frames"]:
        raise ValueError(f"fracture frame {index} outside source")
    return index, media["timestamps"][index]


def _range_bound_pts(seconds_str, label_fps_str, media):
    if seconds_str in ("无", "", None) or label_fps_str in ("无", "", None):
        return None
    rate = float(label_fps_str)
    if rate <= 0:
        raise ValueError(f"invalid annotation fps: {label_fps_str!r}")
    raw = float(seconds_str) * rate
    frame = round(raw)
    if abs(raw - frame) > 0.001 or not 0 <= frame < media["total_frames"]:
        raise ValueError(f"range boundary {seconds_str!r} cannot map cleanly to source frame")
    return media["timestamps"][frame]


def _clip_roi_span(clip, media):
    start_frame, end_frame = clip["source_frame_range"]
    pts = media["timestamps"]
    total = media["total_frames"]
    if not 0 <= start_frame < end_frame <= total:
        raise ValueError(f"clip frame range {[start_frame, end_frame]} outside ROI [0, {total}]")
    return (pts[start_frame], media["duration"] if end_frame == total else pts[end_frame])


def _tribool(value):
    if value == "是":
        return True
    if value == "否":
        return False
    return None


def _authority(source_value, observed, vocabulary, conflict_flag, flags):
    # Adjudicated source annotation stays authoritative; historical clip disagreement flags review.
    concrete = observed.intersection(vocabulary[:-1])
    if len(concrete) > 1:
        flags.add(conflict_flag)
    if concrete - {source_value}:
        flags.add("clip_source_disagreement")
    return source_value if source_value in vocabulary[:-1] else None


def build_timeline(data=DATA):
    data = Path(data)
    with (data / "annotation-table-full.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    manifest = _read(data / "sub_video/manifest.json")
    media = {s["video_id"]: s["roi_media"] for s in manifest["sources"]}
    ids = {row["id"] for row in rows}
    if len(rows) != len(ids) or media.keys() != ids:
        raise ValueError("source IDs in annotations and manifest must agree")
    assignments = _assignments(data, ids)
    review_app = ReviewApp(data.parent)
    if not review_app.records_path.is_file():
        raise FileNotFoundError(f"missing review store: {review_app.records_path}")
    reviews = latest_confirmed(review_app.read_store(), candidates=review_app.candidates)
    by_source = defaultdict(list)
    for clip in manifest["candidates"]:
        sid = clip["source_video_id"]
        review = reviews.pop(clip["candidate_id"], None)
        if sid not in ids or (review and review["source_id"] != sid):
            raise ValueError(f"source mismatch for {clip['candidate_id']}")
        by_source[sid].append((clip, review))
    if reviews:
        raise ValueError("confirmed review missing from candidate manifest")

    sources, checks = [], []
    jump_count = 0
    for row in rows:
        sid = row["id"]
        metadata = media[sid]
        pre, t_pre = _anchor(row["断裂帧_前"], metadata)
        post, t_post = _anchor(row["断裂帧_后"], metadata)
        range_lower = None
        range_upper = None
        if pre is None and post is None:
            range_lower = _range_bound_pts(row.get("断裂时间范围_下界"), row.get("视频帧率"), metadata)
            range_upper = _range_bound_pts(row.get("断裂时间范围_上界"), row.get("视频帧率"), metadata)
            if range_lower is not None and range_upper is not None and range_lower >= range_upper:
                raise ValueError(f"invalid fracture time range for {sid}: [{range_lower}, {range_upper}]")
        flags, modes, sites = set(), set(), set()
        anomalies, unknown_anomalies, jumps = [], [], []
        delam_observed = set()
        for clip, review in by_source[sid]:
            if review is None:
                if assignments[sid]["fold_0"] == "val":
                    jumps.append(tuple(clip["source_frame_range"]))
                continue
            labels = review["labels"]
            modes.add(labels["断裂模式"])
            sites.add(labels["断裂位置"])
            delam_observed.add(labels["断裂现象"]["界面分离"])
            clip_anomaly = labels["异常情况"]["视频异常"]
            if clip_anomaly == "是":
                anomalies.append(_clip_roi_span(clip, metadata))
            elif clip_anomaly == "无法判断":
                unknown_anomalies.append(_clip_roi_span(clip, metadata))
            if (labels["断裂状态"] == "未断裂" and labels["断裂现象"]["颈缩"] == "否"
                    and labels["断裂模式"] == "韧性断裂"):
                checks.append(clip["candidate_id"])
                flags.add("unfractured_ductile_without_necking_check")
        if (pre is None or post is None) and row["断裂状态"] != "未断裂":
            flags.add("missing_exact_fracture_frame")
        source_anomaly_unknown = row["异常_视频异常"] == "无法判断"
        source_anomaly_unlocalized = row["异常_视频异常"] == "是" and not anomalies
        if source_anomaly_unknown or unknown_anomalies:
            flags.add("video_anomaly_unknown")
        if source_anomaly_unlocalized:
            # No localized evidence: mask negative supervision and queue yellow-bin review.
            flags.add("pending_source_relabel")
        elif row["异常_视频异常"] == "否" and anomalies:
            # Whole-source anomaly was adjudicated "否", but historical clips flagged local spans.
            flags.add("video_anomaly_source_clip_disagreement")
        is_composite = row["材料类型"] == "复材"
        csv_delam = row.get("现象_界面分离", "")
        if csv_delam == "是" or "是" in delam_observed:
            has_delamination = True
        elif csv_delam == "否" and "无法判断" not in delam_observed:
            has_delamination = False
        else:
            has_delamination = None
        if is_composite and has_delamination is not False:
            flags.add("delamination_start_pending")
        mode = _authority(row["断裂模式"], modes, MODE_LABELS, "mode_conflict_in_reviews", flags)
        site = _authority(row["断裂位置"], sites, SITE_LABELS, "site_conflict_in_reviews", flags)
        sources.append(SourceTimeline(
            source_id=sid, fold_assignment=assignments[sid], material_type=row["材料类型"],
            fps=metadata["fps"], total_frames=metadata["total_frames"], duration_sec=metadata["duration"],
            source_state=row["断裂状态"], fracture_frame_pre=pre, fracture_frame_post=post,
            t_frac_pre=t_pre, t_frac_post=t_post,
            fracture_range_lower_sec=range_lower, fracture_range_upper_sec=range_upper,
            authoritative_mode=mode, authoritative_site=site,
            is_composite=is_composite, has_delamination=has_delamination if is_composite else False,
            has_unclamped=_tribool(row.get("异常_未夹紧", "")),
            unclamped_start_sec=None,
            has_explosive_fracture=_tribool(row.get("异常_爆炸性断裂", "")),
            audit_flags=sorted(flags),
            video_anomaly_spans=merge_spans(anomalies),
            video_anomaly_unknown_spans=merge_spans(unknown_anomalies),
            source_video_anomaly_unknown=source_anomaly_unknown,
            source_video_anomaly_unlocalized=source_anomaly_unlocalized,
            unreviewed_jump_spans=merge_spans(jumps),
        ))
        jump_count += len(jumps)

    groups = {
        "mode_conflict_sources": [s.source_id for s in sources if "mode_conflict_in_reviews" in s.audit_flags],
        "site_conflict_sources": [s.source_id for s in sources if "site_conflict_in_reviews" in s.audit_flags],
        "known_video_anomaly_sources": [s.source_id for s in sources if s.video_anomaly_spans],
        "fold_0_val_unreviewed_sources": [s.source_id for s in sources if s.unreviewed_jump_spans],
        "unfractured_ductile_without_necking_candidates": sorted(checks),
    }
    summary = {"source_count": len(sources), "fold_0_val_unreviewed_clip_count": jump_count,
               "counts": {key: len(items) for key, items in groups.items()}, **groups}
    return {"sources": [asdict(s) for s in sources], "summary": summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args(argv).output.resolve()
    if path.is_relative_to(DATA):
        parser.error("--output must be outside the controlled data directory")
    result = build_timeline()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / "timeline.json"
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
        temp.replace(path)


if __name__ == "__main__":
    main()
