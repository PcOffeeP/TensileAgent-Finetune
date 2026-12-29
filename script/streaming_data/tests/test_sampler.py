import pytest

from script.streaming_data.sampler import StreamingFrameBuffer, sample_streaming_frame_indices as sample


def test_short_and_exact_budget():
    for end in (0, 1, 14, 15):
        assert sample(end, 30) == list(range(end + 1))


def test_history_and_recent_are_independently_uniform():
    history, recent = sample(6000, 30)[:12], sample(6000, 30)[12:]
    assert (history[0], history[-1]) == (0, 5939)
    gaps = [b - a for a, b in zip(history, history[1:])]
    assert max(gaps) - min(gaps) <= 1
    assert recent == [5940, 5960, 5980, 6000]


@pytest.mark.parametrize("fps", [0.2, 1, 24, 29.97, 60])
def test_distinct_frames_and_locked_endpoints(fps):
    for end in range(150):
        for total, recent in ((16, 4), (2, 1), (12, 1), (6, 5)):
            indices = sample(end, fps, total, recent)
            assert indices == sorted(set(indices))
            assert (indices[0], indices[-1]) == (0, end)
            assert len(indices) == min(total, end + 1)


def test_too_little_history_uses_whole_prefix():
    for end in (32, 63):
        indices = sample(end, 30)
        assert max(b - a for a, b in zip(indices, indices[1:])) <= (end + 14) // 15


def test_live_buffer_preserves_payload_and_uses_actual_irregular_timestamps():
    buf = StreamingFrameBuffer()
    assert buf.sample() == []
    times = list(range(30)) + [100, 100.2, 101, 102]
    payloads = [object() for _ in times]
    for i, t in enumerate(times):
        buf.push(t, payloads[i])
    frames = buf.sample()
    assert frames[0] == (0, payloads[0])
    assert frames[-4:] == list(zip(times[-4:], payloads[-4:]))
    assert len(frames) == 16
    assert buf.sample(5, 2, 1)[-2:] == [(101, payloads[-2]), (102, payloads[-1])]
    with pytest.raises(ValueError):
        buf.push(101.9, object())
    assert buf.sample() == frames


@pytest.mark.parametrize("args", [
    (-1, 30), (10, 0), (10, float("nan")), (10, 30, 2, 2),
    (10, 30, 1, 0), (10, 30, 16, -1), (10, 30, True, 0), (10, 30, 16, False), (True, 30),
])
def test_invalid_sampler_inputs(args):
    with pytest.raises(ValueError):
        sample(*args)


def test_uniform_zero_recent_and_even_ablation_ratios():
    for recent_k in (0, 2, 4, 6, 8):
        offline = sample(600, 30.0, total_k=16, recent_k=recent_k, recent_window_sec=2.0)
        assert len(offline) == 16
        assert offline == sorted(set(offline))
        assert (offline[0], offline[-1]) == (0, 600)
        buf = StreamingFrameBuffer()
        for i in range(601):
            buf.push(i / 30.0, i)
        online = [idx for _, idx in buf.sample(total_k=16, recent_k=recent_k, recent_window_sec=2.0)]
        assert online == offline
    # 16+0 must spread evenly across the full prefix without crowding the final 2 seconds.
    uniform_16 = sample(600, 30.0, total_k=16, recent_k=0, recent_window_sec=2.0)
    assert uniform_16 == [0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600]
    assert sample(5, 30.0, total_k=16, recent_k=0) == [0, 1, 2, 3, 4, 5]


def test_custom_windows_across_gaps_and_float_boundaries():
    from bisect import bisect_left
    from math import ulp
    from random import Random

    rng = Random(31)
    times = [-0.0, 0.00001] + sorted(rng.sample(range(1, 1500), 180)) + [2000]
    buf = StreamingFrameBuffer()
    for i, t in enumerate(times):
        buf.push(t, i)
    end = len(times) - 1
    uniform_16 = sample(end, 30.0, total_k=16, recent_k=0)
    for t in times:
        for boundary in (t, max(0.0, t - 1e-5), t + 1e-5, t + 0.5):
            window = max(0, times[-1] - boundary)
            tol = max(1e-9, 8.0 * ulp(max(abs(times[-1]), abs(window), 1.0)))
            start = bisect_left(times, max(0.0, times[-1] - window - tol))
            sampled = buf.sample(recent_window_sec=window)
            got = [i for _, i in sampled]
            if start <= len(times) - 4:
                if start >= 12 and (start - 1) * 3 > (end - start) * 11:
                    assert sampled[-4][1] == start
                else:
                    assert got == uniform_16
            else:
                assert [i for i in got if i >= start] == list(range(start, len(times)))
                if start == end:
                    assert got == uniform_16


def test_short_prefix_12_plus_4_falls_back_to_uniform_without_density_inversion():
    fps = 30.0
    for end in (90, 150, 240, 281):  # 3s, 5s, 8s, and exact inflection boundary 9.37s
        got = sample(end, fps, total_k=16, recent_k=4, recent_window_sec=2.0)
        expected = sample(end, fps, total_k=16, recent_k=0, recent_window_sec=2.0)
        assert got == expected
        gaps = [b - a for a, b in zip(got, got[1:])]
        assert max(gaps) - min(gaps) <= 1
        buf = StreamingFrameBuffer()
        for i in range(end + 1):
            buf.push(i / fps, i)
        assert [idx for _, idx in buf.sample(16, 4, 2.0)] == expected


def test_long_prefix_12_plus_4_enters_split_with_strictly_denser_recent():
    fps = 30.0
    for end in (282, 300, 900):  # 9.4s (first split frame), 10s, 30s
        got = sample(end, fps, total_k=16, recent_k=4, recent_window_sec=2.0)
        recent_start = end - 60
        history, recent = got[:12], got[12:]
        assert (history[0], history[-1]) == (0, recent_start - 1)
        assert (recent[0], recent[-1]) == (recent_start, end)
        history_avg_step = (history[-1] - history[0]) / (len(history) - 1)
        recent_avg_step = (recent[-1] - recent[0]) / (len(recent) - 1)
        assert recent_avg_step < history_avg_step


@pytest.mark.parametrize("history_k,recent_k", [(14, 2), (12, 4), (10, 6), (8, 8)])
def test_ablation_ratios_monotonic_density_short_and_long_prefixes(history_k, recent_k):
    fps = 30.0
    window_frames = 60
    total_k = history_k + recent_k
    # Short prefix (3s): all ablation ratios fall back to global uniform.
    assert sample(90, fps, total_k, recent_k, 2.0) == sample(90, fps, total_k, 0, 2.0)
    # Exact natural inflection boundary: last uniform end vs first segmented end.
    last_uniform_start = (window_frames * (history_k - 1)) // (recent_k - 1) + 1
    last_uniform_end = last_uniform_start + window_frames
    assert sample(last_uniform_end, fps, total_k, recent_k, 2.0) == sample(last_uniform_end, fps, total_k, 0, 2.0)
    for end in (last_uniform_end + 1, 900):
        got = sample(end, fps, total_k, recent_k, 2.0)
        recent_start = end - window_frames
        history, recent = got[:history_k], got[history_k:]
        assert (history[0], history[-1]) == (0, recent_start - 1)
        assert (recent[0], recent[-1]) == (recent_start, end)
        history_avg_step = (history[-1] - history[0]) / (history_k - 1)
        recent_avg_step = (recent[-1] - recent[0]) / (recent_k - 1)
        assert recent_avg_step < history_avg_step


def test_boundary_single_history_or_single_recent_slot():
    # history_k == 1 (total_k=6, recent_k=5): falls back when recent_start * 4 <= 60 (end <= 75).
    assert sample(75, 30.0, 6, 5, 2.0) == sample(75, 30.0, 6, 0, 2.0)
    split = sample(76, 30.0, 6, 5, 2.0)
    assert split[0] == 0 and split[1] == 16 and split[-1] == 76
    assert (split[-1] - split[1]) / 4 < split[1] - split[0]
    # recent_k == 1 (explicit or collapsed via zero recent window) falls back to global uniform.
    assert sample(300, 30.0, 12, 1, 2.0) == sample(300, 30.0, 12, 0, 2.0)
    assert sample(300, 30.0, 16, 4, 0.0) == sample(300, 30.0, 16, 0, 0.0)


@pytest.mark.parametrize("fps", [24.0, 29.97, 30.0, 60.0])
def test_cfr_offline_and_online_sampler_match_every_prefix(fps):
    rel_buf = StreamingFrameBuffer()
    unix_buf = StreamingFrameBuffer()
    epoch_origin = 1760000000.0
    for end in range(320):
        rel_buf.push(end / fps, end)
        unix_buf.push(epoch_origin + end / fps, end)
        rel_indices = [idx for _, idx in rel_buf.sample(16, 4, 2.0)]
        unix_indices = [idx for _, idx in unix_buf.sample(16, 4, 2.0)]
        offline_indices = sample(end, fps, 16, 4, 2.0)
        assert rel_indices == offline_indices
        assert unix_indices == offline_indices
