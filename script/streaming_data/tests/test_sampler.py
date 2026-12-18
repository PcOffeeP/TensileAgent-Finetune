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
    for t in times:
        for boundary in (t, max(0.0, t - 1e-5), t + 1e-5, t + 0.5):
            window = max(0, times[-1] - boundary)
            tol = max(1e-9, 8.0 * ulp(max(abs(times[-1]), abs(window), 1.0)))
            start = bisect_left(times, max(0.0, times[-1] - window - tol))
            if 12 <= start <= len(times) - 4:
                assert buf.sample(recent_window_sec=window)[-4][1] == start
            elif start > len(times) - 4:
                assert [i for _, i in buf.sample(recent_window_sec=window) if i >= start] == list(range(start, len(times)))


@pytest.mark.parametrize("fps", [24.0, 29.97, 30.0, 60.0])
def test_cfr_offline_and_online_sampler_match_every_prefix(fps):
    rel_buf = StreamingFrameBuffer()
    unix_buf = StreamingFrameBuffer()
    epoch_origin = 1760000000.0
    for end in range(250):
        rel_buf.push(end / fps, end)
        unix_buf.push(epoch_origin + end / fps, end)
        rel_indices = [idx for _, idx in rel_buf.sample(16, 4, 2.0)]
        unix_indices = [idx for _, idx in unix_buf.sample(16, 4, 2.0)]
        offline_indices = sample(end, fps, 16, 4, 2.0)
        assert rel_indices == offline_indices
        assert unix_indices == offline_indices
