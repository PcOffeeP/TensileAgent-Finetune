"""Shared video preprocessing for training, serving and the GPU probe."""
import numpy as np


def encode_video(processor, frames, device, timestamps=None, t_end=None):
    if not 1 <= len(frames) <= 16 or len({frame.size for frame in frames}) != 1:
        raise ValueError("expected 1–16 RGB frames of the same size")
    # Match the Qwen processor's 24 fps convention when only frame order is known.
    fps, indices = 24, list(range(len(frames)))
    if timestamps is not None:
        times = np.asarray(timestamps, dtype=float)
        if (times.shape != (len(frames),) or not np.isfinite(times).all()
                or times[0] < 0 or np.any(np.diff(times) <= 0)):
            raise ValueError("expected one increasing timestamp per frame")
        if t_end is not None:
            if not np.isfinite(t_end) or t_end < 0 or float(times[-1]) > float(t_end):
                raise ValueError(f"frame timestamp {float(times[-1])} exceeds prefix t_end {t_end}")
        fps, indices = 1000000, (times * 1000000).round().astype(int).tolist()
    if len(frames) == 1:
        # Qwen video patches span two frames; a single observation is an image.
        return processor(images=frames, text=["<|vision_start|><|image_pad|><|vision_end|>"],
                         return_tensors="pt").to(device)
    metadata = dict(fps=fps, frames_indices=indices, total_num_frames=indices[-1] + 1)
    return processor(videos=[np.stack([np.asarray(f) for f in frames])],
                     text=["<|vision_start|><|video_pad|><|vision_end|>"],
                     video_metadata=[metadata], do_sample_frames=False, return_tensors="pt").to(device)
