import pytest

from script.subvideo_generation.virtual import plan_event_windows, VirtualError


def test_decoded_windows_keep_event_and_controls_separate():
    media = dict(timestamps=[n / 10 for n in range(120)], duration=12, total_frames=120, fps=10)
    row = {"id": "veval_positive", "视频总帧数": "120", "视频帧率": "10", "断裂状态": "发生断裂",
           "断裂帧_前": "59", "断裂帧_后": "60", "异常_未夹紧": "否"}
    pre, fracture, post = plan_event_windows(media, row)
    assert [pre["role"], fracture["role"], post["role"]] == ["pre", "fracture", "post"]
    assert pre["end_frame"] <= 60 <= post["start_frame"]
    assert fracture["start_frame"] < 59 < 60 < fracture["end_frame"]
    assert all(3 <= w["end_seconds"] - w["start_seconds"] <= 5 for w in (pre, fracture, post))
    row["断裂帧_前"], row["断裂帧_后"] = "2", "3"
    with pytest.raises(VirtualError, match="edge"):
        plan_event_windows(media, row)
    row["断裂状态"] = "未断裂"
    assert plan_event_windows(media, row)[0]["role"] == "no_fracture"
    row["异常_未夹紧"] = "是"
    assert plan_event_windows(media, row)[0]["role"] == "unclamped"


def test_event_windows_share_whitespace_normalization_with_dataset_check():
    media = dict(timestamps=[n / 10 for n in range(120)], duration=12, total_frames=120, fps=10)
    unclamped_row = {"id": "veval_slip", "视频总帧数": " 120 ", "视频帧率": " 10 ", "断裂状态": " 未断裂 ",
                     "断裂帧_前": " 无 ", "断裂帧_后": " 无 ", "断裂时间点": " 无 ", "异常_未夹紧": " 是 "}
    assert [w["role"] for w in plan_event_windows(media, unclamped_row)] == ["unclamped"]

    fracture_row = {"id": "veval_break", "视频总帧数": " 120 ", "视频帧率": " 10 ", "断裂状态": " 发生断裂 ",
                    "断裂帧_前": " 59 ", "断裂帧_后": " 60 ", "断裂时间点": " 6 ", "异常_未夹紧": " 否 "}
    assert [w["role"] for w in plan_event_windows(media, fracture_row)] == ["pre", "fracture", "post"]


def test_pre_window_omitted_when_before_falls_back_to_fracture_time_point():
    media = dict(timestamps=[n / 10 for n in range(120)], duration=12, total_frames=120, fps=10)
    # 断裂时间点 is defined from the after-frame (35): without 断裂帧_前 or 断裂时间范围_下界,
    # pre must be omitted so fractured frame 35 is never included in an intact control window.
    row = {"id": "veval_point_fallback", "视频总帧数": "120", "视频帧率": "10", "断裂状态": "发生断裂",
           "断裂帧_前": "无", "断裂帧_后": "35", "断裂时间点": "3.5",
           "断裂时间范围_下界": "无", "断裂时间范围_上界": "无", "异常_未夹紧": "否"}
    windows = plan_event_windows(media, row)
    assert [w["role"] for w in windows] == ["fracture", "post"]

    # When an explicit intact lower time bound is provided (last confirmed intact frame per docs/label.md),
    # pre includes frames at or before 断裂时间范围_下界 and excludes frames after it (e.g. 2.9s -> [0, 30) = 3.0s).
    range_row = {**row, "断裂帧_后": "无", "断裂时间点": "无", "断裂时间范围_下界": "2.9", "断裂时间范围_上界": "3.5"}
    range_windows = plan_event_windows(media, range_row)
    assert [w["role"] for w in range_windows] == ["pre", "fracture", "post"]
    assert range_windows[0]["start_frame"] == 0 and range_windows[0]["end_frame"] == 30

    # VFR / dropped-frame regression: annotated 10 fps with a dropped timestamp at 1.2s (frame 12 has PTS 1.3s).
    # Lower range bound 1.2s (= 12 / 10 fps) must recover source frame 12 (PTS 1.3s), keeping fracture centered.
    vfr_ts = [n / 10 for n in range(12)] + [(n + 1) / 10 for n in range(12, 120)]
    vfr_media = dict(timestamps=vfr_ts, duration=12.1, total_frames=120, fps=10)
    vfr_row = {"id": "veval_vfr_drop", "视频总帧数": "120", "视频帧率": "10", "断裂状态": "发生断裂",
               "断裂帧_前": "无", "断裂帧_后": "13", "断裂时间点": "1.3",
               "断裂时间范围_下界": "1.2", "断裂时间范围_上界": "无", "异常_未夹紧": "否"}
    vfr_windows = plan_event_windows(vfr_media, vfr_row)
    frac = next(w for w in vfr_windows if w["role"] == "fracture")
    assert frac["start_frame"] < 12 < 13 < frac["end_frame"]

    # VFR +1s shift from frame 20 onward: 断裂时间点 fallback (6s -> frame 60) must match explicit 断裂帧_后=60,
    # and range-only 5.9-6.0s must start post at frame 60 (never frame 50).
    shifted_ts = [n / 10 for n in range(20)] + [n / 10 + 1.0 for n in range(20, 120)]
    shifted_media = dict(timestamps=shifted_ts, duration=13.0, total_frames=120, fps=10)
    point_row = {"id": "veval_vfr_point", "视频总帧数": "120", "视频帧率": "10", "断裂状态": "发生断裂",
                 "断裂帧_前": "59", "断裂帧_后": "无", "断裂时间点": "6",
                 "断裂时间范围_下界": "无", "断裂时间范围_上界": "无", "异常_未夹紧": "否"}
    explicit_row = {**point_row, "断裂帧_后": "60"}
    assert plan_event_windows(shifted_media, point_row) == plan_event_windows(shifted_media, explicit_row)

    shifted_range_row = {**point_row, "断裂帧_前": "无", "断裂时间点": "无",
                         "断裂时间范围_下界": "5.9", "断裂时间范围_上界": "6.0"}
    shifted_range_windows = plan_event_windows(shifted_media, shifted_range_row)
    assert next(w for w in shifted_range_windows if w["role"] == "post")["start_frame"] == 60
