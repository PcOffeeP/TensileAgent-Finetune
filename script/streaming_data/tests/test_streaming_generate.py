import json
from pathlib import Path

from PIL import Image
import pytest

from script.streaming_data import generate
from script.streaming_data.derive_labels import derive_streaming_target
from script.streaming_data.extract_prefix import sample_causal_prefix

TIMELINE = Path(__file__).resolve().parents[3] / "data/streaming-timeline/dev-timeline-v2.json"


@pytest.mark.parametrize("k", [8, 10, 12])
def test_auto_export(tmp_path, monkeypatch, k):
    ids = ["video_0003", "video_0001"]
    entries = {e["source_id"]: (e, m) for e, _, m, _ in generate._entries(TIMELINE, 0, ids)}

    def extract(video, indices, folder):
        folder.mkdir(parents=True)
        paths = [folder / f"{i}.png" for i in indices]
        for path in paths:
            Image.new("RGB", (3, 4)).save(path)
        return paths

    monkeypatch.setattr(generate, "extract_frames_png", extract)
    monkeypatch.setattr(generate, "verify_video_identity", lambda p, source_id: entries[source_id][1]["roi_sha256"])
    monkeypatch.setattr(generate, "probe_frame_timestamps", lambda p: entries[p.stem][1]["roi_media"]["timestamps"])
    monkeypatch.setattr(generate, "render_4x4_contact_sheet", lambda *a: pytest.fail("unexpected sheet"))
    dest = tmp_path / "纯自动 导出"
    generate.main(["--timeline", str(TIMELINE), "--fold", "0", "--source-id", ids[0], "--source-id", ids[1],
                   "--roi-dir", str(tmp_path), "--output-dir", str(dest), "--recent-k", str(k),
                   "--recent-window-sec", "1", "--label-window-sec", "2", "--no-contact-sheets"])
    schedule = json.loads((dest / "schedule.json").read_text())
    assert (schedule["recent_k"], schedule["recent_window_sec"], schedule["label_window_sec"]) == (k, 1, 2)
    for name in ("train", "val", "replay"):
        rows = [json.loads(line) for line in (dest / f"{name}.jsonl").read_text().splitlines()]
        assert rows
        for row in rows:
            assert (row["recent_k"], row["recent_window_sec"], row["label_window_sec"]) == (k, 1, 2)
            entry, media = entries[row["source_id"]]
            indices, times = sample_causal_prefix(media["roi_media"]["timestamps"], row["t_end"],
                                                  recent_k=k, recent_window_sec=1)
            assert (row["frame_indices"], row["frame_timestamps"]) == (indices, times)
            assert row["targets"] == derive_streaming_target(entry, row["t_end"], times, label_window_sec=2)
            if name != "replay":
                assert all((dest / p).is_file() for p in row["frames"])
                assert not (dest / row["qa_bin"]).exists()


@pytest.mark.parametrize("option", ["--recent-window-sec", "--label-window-sec"])
@pytest.mark.parametrize("value", ["nan", "inf", "-0.1"])
def test_reject_bad_window_before_export(tmp_path, option, value):
    with pytest.raises(SystemExit):
        generate.main(["--timeline", "missing", "--fold", "0", "--output-dir", str(tmp_path), option, value])
