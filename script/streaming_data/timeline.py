"""One editable source record. All frame and anomaly spans are half-open [start, stop)."""

from dataclasses import dataclass, field
from typing import TypeVar

T = TypeVar("T", int, float)


@dataclass
class SourceTimeline:
    source_id: str
    fold_assignment: dict[str, str]
    material_type: str
    fps: float
    total_frames: int
    duration_sec: float
    source_state: str
    fracture_frame_pre: int | None
    fracture_frame_post: int | None
    t_frac_pre: float | None
    t_frac_post: float | None
    authoritative_mode: str | None
    authoritative_site: str | None
    is_composite: bool
    fracture_range_lower_sec: float | None = None
    fracture_range_upper_sec: float | None = None
    has_delamination: bool | None = None
    t_necking_start: float | None = None
    delamination_start_sec: float | None = None
    has_unclamped: bool | None = False
    unclamped_start_sec: float | None = None
    has_explosive_fracture: bool | None = False
    necking_status: str = "pending"
    necking_site: str | None = None
    boundary_reviewed: bool = False
    delamination_reviewed: bool = False
    anomaly_reviewed: bool = False
    state_unjudgeable_spans: list[tuple[float, float]] = field(default_factory=list)
    fracture_window_unjudgeable: bool = False
    video_anomaly_spans: list[tuple[float, float]] = field(default_factory=list)
    video_anomaly_unknown_spans: list[tuple[float, float]] = field(default_factory=list)
    source_video_anomaly_unknown: bool = False
    source_video_anomaly_unlocalized: bool = False
    audit_flags: list[str] = field(default_factory=list)
    unreviewed_jump_spans: list[tuple[int, int]] = field(default_factory=list)


def fields_of(entry):
    """Support the in-memory draft and its JSON representation."""
    return vars(entry) if isinstance(entry, SourceTimeline) else entry


def merge_spans(spans: list[tuple[T, T]]) -> list[tuple[T, T]]:
    merged = []
    for start, stop in sorted(spans):
        if not 0 <= start < stop:
            raise ValueError(f"invalid half-open span [{start}, {stop})")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def bounds(entry):
    if entry.get("t_frac_pre") is not None:
        return entry["t_frac_pre"], entry.get("t_frac_post")
    return entry.get("fracture_range_lower_sec"), entry.get("fracture_range_upper_sec")
