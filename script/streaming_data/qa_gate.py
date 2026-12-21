"""Route streaming samples for review and evaluate the green-bin acceptance sample."""

from math import isfinite
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .timeline import fields_of


def classify_sample_bin(sample, timeline_entry, boundary_margin_sec=1.5, model_conflict=False) -> str:
    entry = fields_of(timeline_entry)
    split = sample["split"]
    if split not in ("train", "val"):
        raise ValueError(f"{split!r} is outside training and validation review")
    assignments = entry.get("fold_assignment")
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError("timeline entry must specify non-empty fold_assignment")
    fold = sample.get("fold")
    if not fold or fold not in assignments:
        raise ValueError("sample must specify a valid fold present in fold_assignment")
    expected_role = assignments[fold]
    if expected_role != split:
        raise ValueError(f"sample split {split!r} inconsistent with {fold} role {expected_role!r}")
    if split == "val":
        return "val_all_review"
    if not isfinite(boundary_margin_sec) or boundary_margin_sec < 0:
        raise ValueError("boundary margin must be finite and nonnegative")
    end = sample["t_end"]
    if not isfinite(end) or end < 0:
        raise ValueError("invalid end time")
    if (model_conflict or entry.get("audit_flags")
            or entry.get("source_video_anomaly_unknown")
            or entry.get("source_video_anomaly_unlocalized")):
        return "train_yellow_bin"
    if entry.get("is_composite") and entry.get("delamination_start_sec") is None and entry.get("has_delamination") is not False:
        return "train_yellow_bin"
    if entry.get("has_unclamped", False) is not False and entry.get("unclamped_start_sec") is None:
        return "train_yellow_bin"
    low = entry.get("t_frac_pre") if entry.get("t_frac_pre") is not None else entry.get("fracture_range_lower_sec")
    high = entry.get("t_frac_post") if entry.get("t_frac_post") is not None else entry.get("fracture_range_upper_sec")
    for anchor in (low, high, entry.get("t_necking_start"), entry.get("delamination_start_sec"),
                   entry.get("unclamped_start_sec")):
        if anchor is not None and abs(end - anchor) <= boundary_margin_sec:
            return "train_yellow_bin"
    if low is not None and high is not None and low <= end <= high:
        return "train_yellow_bin"
    times = (end, *sample.get("frame_timestamps", ()))
    for start, stop in (*entry.get("video_anomaly_spans", ()), *entry.get("video_anomaly_unknown_spans", ())):
        if any(start - boundary_margin_sec <= t <= stop + boundary_margin_sec for t in times):
            return "train_yellow_bin"
    return "train_green_bin"


def evaluate_green_bin_audit(sampled_n: int, error_count: int) -> dict:
    if not isinstance(sampled_n, int) or not isinstance(error_count, int) or not 0 <= error_count <= sampled_n:
        raise ValueError("counts must be integers with 0 <= error_count <= sampled_n")
    if error_count >= 2:
        status = "FUSE_TRIPPED_FIX_TIMELINE"
    elif sampled_n >= 118:
        status = "PASS_EXPANDED"
    elif error_count == 1:
        status = "EXPAND_TO_118"
    elif sampled_n >= 59:
        status = "PASS"
    else:
        status = "CONTINUE_TO_59"
    return {"sampled_n": sampled_n, "error_count": error_count, "status": status}


def render_4x4_contact_sheet(images, output_path, header_text=""):
    """Save 1–16 PIL images in chronological row order; unused cells stay empty."""
    frames = list(images)
    if not 1 <= len(frames) <= 16:
        raise ValueError("a contact sheet expects 1 to 16 frames")
    width, height = 240, 180
    header = 36 if header_text else 0
    sheet = Image.new("RGB", (4 * width, 4 * height + header), "#202020")
    if header_text:
        for path in ("/System/Library/Fonts/PingFang.ttc",
                     "/System/Library/Fonts/Hiragino Sans GB.ttc",
                     "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
            if Path(path).is_file():
                font = ImageFont.truetype(path, 18)
                break
        else:
            font = ImageFont.load_default()
        ImageDraw.Draw(sheet).text((8, 4), header_text, font=font, fill="white")
    for i, frame in enumerate(frames):
        thumb = ImageOps.contain(frame.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
        x = i % 4 * width + (width - thumb.width) // 2
        y = header + i // 4 * height + (height - thumb.height) // 2
        sheet.paste(thumb, (x, y))
    sheet.save(output_path)
