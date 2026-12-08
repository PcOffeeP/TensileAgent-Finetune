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
