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
    assert summary["fold_0_val_unreviewed_clip_count"] == 221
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
    assert derive_streaming_target(src["video_0024"], 0, [0])["head_state"] == "无法判断"


def test_revisions_use_latest_confirmed_instant_per_candidate():
    def review(cid, time, status="confirmed"):
        return dict(candidate_id=cid, created_at="2026-01-01T" + time, review_status=status)
    latest = review("a", "08:05:00+08:00")
    second = review("b", "00:00:00+00:00")
    assert latest_confirmed([latest, review("a", "00:04:59+00:00"), second,
                             review("a", "00:06:00+00:00", "draft")]) == {"a": latest, "b": second}


def test_merge_original_frame_windows():
    assert merge_spans([(20, 30), (8, 15), (3, 10), (6, 9), (15, 17)]) == [(3, 17), (20, 30)]


def test_cli_requires_explicit_non_data_destination():
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--output", str(DATA / "sub_video/manifest.json")])
