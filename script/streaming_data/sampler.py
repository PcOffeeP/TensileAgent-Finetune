"""Select original frame indices without decoding, padding or looking ahead."""

from math import floor, isfinite, ulp
from struct import pack, unpack

_WINDOW_EPS = 1e-9


def _check_budget(total_k, recent_k, recent_window_sec):
    if (isinstance(total_k, bool) or isinstance(recent_k, bool)
            or not isinstance(total_k, int) or not isinstance(recent_k, int)):
        raise ValueError("frame budgets must be integers")
    if total_k < 2 or not 0 <= recent_k < total_k:
        raise ValueError("require total_k >= 2 and 0 <= recent_k < total_k")
    if not isfinite(recent_window_sec) or recent_window_sec < 0:
        raise ValueError("recent_window_sec must be finite and nonnegative")


def _uniform(first, last, count):
    if count == 1:
        return [first]
    return [first + (i * (last - first) + (count - 1) // 2) // (count - 1)
            for i in range(count)]


def _select(end, recent_start, total_k, recent_k):
    if end + 1 <= total_k:
        return list(range(end + 1))
    if recent_k == 0:
        return _uniform(0, end, total_k)
    # A low frame rate may leave fewer real frames than recent slots.
    recent_k = min(recent_k, end - recent_start + 1)
    history_k = total_k - recent_k
    if recent_k <= 1 or recent_start < history_k:
        return _uniform(0, end, total_k)
    # Fall back to global uniform sampling whenever splitting would make history
    # at least as dense as the recent window (no front-dense / back-sparse inversion).
    recent_span = end - recent_start
    if history_k == 1:
        if recent_start * (recent_k - 1) <= recent_span:
            return _uniform(0, end, total_k)
    elif (recent_start - 1) * (recent_k - 1) <= recent_span * (history_k - 1):
        return _uniform(0, end, total_k)
    history = _uniform(0, recent_start - 1, history_k)
    recent = _uniform(recent_start, end, recent_k)
    return history + recent


def sample_streaming_frame_indices(end_frame: int, fps: float, total_k: int = 16,
                                   recent_k: int = 4, recent_window_sec: float = 2.0) -> list[int]:
    """Uniform history followed by recent evidence, both within the recorded prefix."""
    _check_budget(total_k, recent_k, recent_window_sec)
    if (isinstance(end_frame, bool) or not isinstance(end_frame, int)
            or end_frame < 0 or not isfinite(fps) or fps <= 0):
        raise ValueError("require a nonnegative end frame and finite positive fps")
    start = max(0, end_frame - floor(recent_window_sec * fps + _WINDOW_EPS))
    return _select(end_frame, start, total_k, recent_k)


def _time_key(timestamp):
    # For nonnegative binary64 seconds the unsigned bit pattern preserves time order.
    return unpack(">Q", pack(">d", max(0.0, timestamp)))[0]


def _split_key(low, high):
    """Boundary between the two prefixes at the highest bit on which they differ."""
    bit = (low ^ high).bit_length() - 1
    return (high >> bit) << bit


class StreamingFrameBuffer:
    """One recording per buffer. sample() returns ordered (timestamp_sec, payload) pairs."""

    def __init__(self):
        self._keys = []
        self._frames = []
        self._splits = {}

    def push(self, timestamp_sec, payload):
        if not isfinite(timestamp_sec) or timestamp_sec < 0:
            raise ValueError("timestamp must be finite and nonnegative")
        key = _time_key(timestamp_sec)
        if self._keys:
            if key <= self._keys[-1]:
                raise ValueError("timestamps must strictly increase")
            # A sorted append introduces exactly one new binary-prefix boundary.
            self._splits[_split_key(self._keys[-1], key)] = len(self._keys)
        self._keys.append(key)
        self._frames.append((timestamp_sec, payload))

    def _first_at_or_after(self, timestamp):
        key = _time_key(timestamp)
        low, high = 0, len(self._keys) - 1
        # Each step consumes at least one of the 64 timestamp bits, independent of n.
        while self._keys[low] < key <= self._keys[high]:
            boundary = _split_key(self._keys[low], self._keys[high])
            pivot = self._splits[boundary]
            if key < boundary:
                high = pivot - 1
            else:
                low = pivot
        return low if key <= self._keys[low] else high + 1

    def sample(self, total_k=16, recent_k=4, recent_window_sec=2.0):
        """O(k) indexed reads, including custom windows and irregular frame timing."""
        _check_budget(total_k, recent_k, recent_window_sec)
        if not self._frames:
            return []
        end_ts = self._frames[-1][0]
        tol = max(_WINDOW_EPS, 8.0 * ulp(max(abs(end_ts), abs(recent_window_sec), 1.0)))
        start = self._first_at_or_after(max(0.0, end_ts - recent_window_sec - tol))
        indices = _select(len(self._frames) - 1, start, total_k, recent_k)
        return [self._frames[i] for i in indices]
