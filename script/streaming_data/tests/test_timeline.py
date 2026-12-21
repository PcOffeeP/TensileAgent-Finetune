import csv
import json
import subprocess
import sys

import pytest

from script.streaming_data.derive_labels import derive_streaming_target
from script.streaming_data.init_timeline import DATA, latest_confirmed, main
from script.streaming_data.timeline import merge_spans


def test_cli_export_current_repo_and_causal_target(tmp_path):
    output = tmp_path / "源级 时间轴.json"
    subprocess.run([sys.executable, "-m", "script.streaming_data.init_timeline",
                    "--output", str(output)], cwd=DATA.parent, check=True)
    draft = json.loads(output.read_text(encoding="utf-8"))
    src = {s["source_id"]: s for s in draft["sources"]}
    with (DATA / "annotation-table-full.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert set(src) == {row["id"] for row in csv.DictReader(stream)}
    summary = draft["summary"]
    assert len(src) == summary["source_count"] == 110
    assert summary["counts"] == {
        "mode_conflict_sources": 10, "site_conflict_sources": 4,
        "known_video_anomaly_sources": 33, "fold_0_val_unreviewed_sources": 24,
        "unfractured_ductile_without_necking_candidates": 27,
    }
    assert len(set(summary["unfractured_ductile_without_necking_candidates"])) == 27
    assert summary["fold_0_val_unreviewed_clip_count"] == 223
    assert {sid for sid, s in src.items() if s["fold_assignment"]["fold_0"] == "excluded"} == {
        "video_0006", "video_0079"}
    for s in src.values():
        jumps = s["unreviewed_jump_spans"]
        if jumps:
            assert s["fold_assignment"]["fold_0"] == "val"
            assert all(0 <= start < stop <= s["total_frames"] for start, stop in jumps)
            assert all(a[1] < b[0] for a, b in zip(jumps, jumps[1:]))
        assert s["is_composite"] == (s["material_type"] == "复材")
    for sid in ("video_0006", "video_0079"):
        assert set(src[sid]["fold_assignment"].values()) == {"excluded"}
    s = src["video_0093"]
    assert set(s["fold_assignment"].values()) == {"test"}
    assert (s["fracture_frame_pre"], s["fracture_frame_post"], s["total_frames"]) == (727, 728, 733)
    assert derive_streaming_target(s, s["t_frac_post"], [0, s["t_frac_post"]])["head_state"] == "发生断裂"
    assert derive_streaming_target(src["video_0002"], 0, [0])["head_state"] == "未断裂"
    # Unclamped & explosive fracture defaults seeded from annotation-table-full.csv.
    assert src["video_0002"]["has_unclamped"] is True
    assert src["video_0002"]["unclamped_start_sec"] is None
    assert src["video_0002"]["has_explosive_fracture"] is False
    assert src["video_0040"]["has_unclamped"] is False
    assert src["video_0040"]["has_explosive_fracture"] is True
    dev_sources = [s for s in src.values() if s["fold_assignment"]["fold_0"] in ("train", "val")]
    assert len(dev_sources) == 87
    assert [s["source_id"] for s in dev_sources if s["has_unclamped"] is True] == ["video_0002"]
    assert [s["source_id"] for s in dev_sources if s["has_explosive_fracture"] is True] == ["video_0040"]
    assert sum(s["has_unclamped"] is False and s["has_explosive_fracture"] is False for s in dev_sources) == 85
    # Range-bounded fracture source: exact anchors stay None, bounds decide intact/unknown/fractured.
    v24 = src["video_0024"]
    assert v24["t_frac_pre"] is None and v24["t_frac_post"] is None
    assert v24["fracture_range_lower_sec"] == pytest.approx(31.3, abs=0.05)
    assert v24["fracture_range_upper_sec"] == pytest.approx(31.7333, abs=0.05)
    assert derive_streaming_target(v24, 0, [0])["head_state"] == "未断裂"
    assert derive_streaming_target(v24, v24["fracture_range_lower_sec"], [0, v24["fracture_range_lower_sec"]])["head_state"] == "未断裂"
    mid24 = 0.5 * (v24["fracture_range_lower_sec"] + v24["fracture_range_upper_sec"])
    assert derive_streaming_target(v24, mid24, [0, mid24])["head_state"] == "无法判断"
    assert derive_streaming_target(v24, v24["fracture_range_upper_sec"], [0, v24["fracture_range_upper_sec"]])["head_state"] == "发生断裂"
    # Composite with delamination=是 and pending onset masks supervision instead of false negative.
    for cid_src in ("video_0043", "video_0053"):
        comp = src[cid_src]
        assert comp["has_delamination"] is True
        assert "delamination_start_pending" in comp["audit_flags"]
        tgt = derive_streaming_target(comp, comp["duration_sec"], [0, comp["duration_sec"]])
        assert tgt["aux_mask"] == [1, 0, 1, 1]
    # Adjudicated source mode (video_0043 -> 半脆半韧断裂) stays authoritative despite old clip labels.
    v43 = src["video_0043"]
    assert v43["authoritative_mode"] == "半脆半韧断裂"
    assert "clip_source_disagreement" in v43["audit_flags"]
    v43_post = derive_streaming_target(v43, v43["t_frac_post"], [0.0, v43["t_frac_post"]])
    assert v43_post["head_state"] == "发生断裂"
    assert v43_post["head_mode"] == "半脆半韧断裂"
    # Whole-source video_anomaly=否 with historical abnormal clips is flagged for review.
    assert "video_anomaly_source_clip_disagreement" in src["video_0025"]["audit_flags"]
    # Unknown anomaly evidence (video_0096) is preserved and masks anomaly supervision instead of training negative.
    v96 = src["video_0096"]
    assert v96["source_video_anomaly_unknown"] is True
    assert v96["video_anomaly_unknown_spans"]
    assert "video_anomaly_unknown" in v96["audit_flags"]
    v96_span = v96["video_anomaly_unknown_spans"][0]
    v96_t = 0.5 * (v96_span[0] + v96_span[1])
    v96_tgt = derive_streaming_target(v96, v96_t, [0.0, v96_t])
    assert v96_tgt["head_aux"][0] == 0 and v96_tgt["aux_mask"][0] == 0
    # Unlocalized positive source anomaly (video_0036) masks negative supervision and routes to yellow bin.
    from script.streaming_data.qa_gate import classify_sample_bin
    v36 = src["video_0036"]
    assert v36["source_video_anomaly_unlocalized"] is True
    assert not v36["video_anomaly_spans"]
    v36_tgt = derive_streaming_target(v36, 0.0, [0.0])
    assert v36_tgt["head_aux"][0] == 0 and v36_tgt["aux_mask"][0] == 0
    assert classify_sample_bin(dict(fold="fold_0", split="train", t_end=0.0), v36) == "train_yellow_bin"


def test_revisions_respect_latest_status_and_candidate_identity():
    cand = dict(candidate_id="a", clip_sha256="c1", review_subject_sha256="s1",
                source_id="video_0001", source_type="real")

    def review(cid, time, status="confirmed", subj="s1"):
        return dict(candidate_id=cid, clip_sha256="c1", review_subject_sha256=subj,
                    source_id="video_0001", source_type="real",
                    created_at="2026-01-01T" + time, review_status=status)

    c1 = review("a", "00:01:00+00:00", "confirmed")
    ret = review("a", "00:02:00+00:00", "returned")
    c2 = review("a", "00:03:00+00:00", "confirmed")
    stale = review("a", "00:04:00+00:00", "confirmed", subj="stale_subject")
    # confirmed -> returned invalidates earlier confirmation
    assert latest_confirmed([c1, ret], candidates={"a": cand}) == {}
    # confirmed -> returned -> re-confirmed restores confirmation; stale subject is ignored
    assert latest_confirmed([c1, ret, c2, stale], candidates={"a": cand}) == {"a": c2}
    # candidate whose only revision has stale subject stays unreviewed
    assert latest_confirmed([stale], candidates={"a": cand}) == {}


def test_merge_original_frame_windows():
    assert merge_spans([(20, 30), (8, 15), (3, 10), (6, 9), (15, 17)]) == [(3, 17), (20, 30)]


def test_cli_requires_explicit_non_data_destination():
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--output", str(DATA / "sub_video/manifest.json")])


def test_build_timeline_fails_when_review_store_missing(monkeypatch, tmp_path):
    from script.streaming_data.init_timeline import build_timeline
    from script.five_label.subvideo_review.server import ReviewApp

    orig_init = ReviewApp.__init__

    def patched_init(self, root):
        orig_init(self, root)
        self.records_path = tmp_path / "missing_reviews.json"

    monkeypatch.setattr(ReviewApp, "__init__", patched_init)
    with pytest.raises(FileNotFoundError, match="missing review store"):
        build_timeline(DATA)
