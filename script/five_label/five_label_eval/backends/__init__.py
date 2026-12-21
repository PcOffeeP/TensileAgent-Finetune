"""Shared inference backend protocol, request/result dataclasses, and helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from ..errors import InputError

VALID_BACKEND_STATUSES = ("success", "request_failed", "timeout")
MODALITY_VISION_TEXT = "vision_text"
MODALITY_VIDEO_TEXT = "video_text"
MODALITY_TEXT_ONLY = "text_only"

INPUT_MODALITY_IMAGES = "images"
INPUT_MODALITY_VIDEO = "video"
SUPPORTED_INPUT_MODALITIES = (INPUT_MODALITY_IMAGES, INPUT_MODALITY_VIDEO)
SUPPORTED_INFER_NUM_FRAMES = (8, 16)

PAYLOAD_FORMAT_IMAGES_DATA_URL = "openai_image_url_png_list"
PAYLOAD_FORMAT_VIDEO_DATA_URL = "vllm_video_url_jpeg_seq_png_bytes"
PAYLOAD_FORMAT_TEXT_ONLY = "openai_text_only"


def validate_modality_and_num_frames(modality: str, num_frames: int) -> tuple[str, int]:
    """Validate requested input modality and L3 frame count fail-closed."""
    if not isinstance(modality, str) or modality not in SUPPORTED_INPUT_MODALITIES:
        raise InputError(
            f"unsupported modality {modality!r}; supported: {list(SUPPORTED_INPUT_MODALITIES)}"
        )
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames <= 0:
        raise InputError(f"num_frames must be a positive integer, got {num_frames!r}")
    if modality == INPUT_MODALITY_VIDEO and num_frames % 2 != 0:
        raise InputError(
            f"video modality requires an even num_frames (temporal_patch_size=2); got {num_frames!r}"
        )
    if num_frames not in SUPPORTED_INFER_NUM_FRAMES:
        raise InputError(
            f"unsupported num_frames {num_frames!r} for modality {modality!r}; "
            f"supported: {list(SUPPORTED_INFER_NUM_FRAMES)}"
        )
    return modality, num_frames


def channel_input_id(base_id: str, *, modality: str, num_frames: int, no_image: bool = False) -> str:
    """Bind the frozen L3 frame identity to the model's actual input channel."""
    if no_image:
        return f"no_image:{base_id}"
    if modality == INPUT_MODALITY_VIDEO:
        return f"video:{num_frames}f:{base_id}"
    return base_id


def modality_for_no_image(no_image: bool) -> str:
    """Return canonical modality string for Run A (vision_text) vs Run B (text_only)."""
    return MODALITY_TEXT_ONLY if no_image else MODALITY_VISION_TEXT


def modality_for_channel(input_modality: str, *, no_image: bool = False) -> str:
    """Return canonical run-level modality string distinguishing images, video, and text_only."""
    if no_image:
        return MODALITY_TEXT_ONLY
    if input_modality == INPUT_MODALITY_VIDEO:
        return MODALITY_VIDEO_TEXT
    if input_modality == INPUT_MODALITY_IMAGES:
        return MODALITY_VISION_TEXT
    raise InputError(
        f"unsupported modality {input_modality!r}; supported: {list(SUPPORTED_INPUT_MODALITIES)}"
    )


def payload_format_for_channel(input_modality: str, *, no_image: bool = False) -> str:
    """Return canonical wire payload format identifier for OpenAI-compatible HTTP requests."""
    if no_image:
        return PAYLOAD_FORMAT_TEXT_ONLY
    if input_modality == INPUT_MODALITY_VIDEO:
        return PAYLOAD_FORMAT_VIDEO_DATA_URL
    if input_modality == INPUT_MODALITY_IMAGES:
        return PAYLOAD_FORMAT_IMAGES_DATA_URL
    raise InputError(
        f"unsupported modality {input_modality!r}; supported: {list(SUPPORTED_INPUT_MODALITIES)}"
    )


@dataclass(frozen=True)
class InferenceRequest:
    """One candidate's model-input payload handed to a backend."""

    candidate_id: str
    record: dict[str, Any]
    frame_paths: tuple[Path, ...]
    frame_pts_seconds: tuple[float, ...]
    prompt_text: str
    timeout_seconds: float = 600.0
    decode_config: dict[str, Any] = field(default_factory=dict)
    frame_bytes: tuple[bytes, ...] | None = None
    no_image: bool = False
    modality: str | None = None


@dataclass(frozen=True)
class InferenceResult:
    """Normalized backend outcome aligned with ``docs/eval/output-contract.md``."""

    status: str
    raw_output: str | None
    latency_seconds: float
    error_detail: str | None = None
    reasoning_content: str | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)


class InferenceBackend(Protocol):
    """Minimal pluggable backend interface shared by fake, http, and transformers."""

    backend_name: str

    def run_identity(self) -> dict[str, Any]:
        """Return JSON-serializable run identity metadata for this backend."""

    def infer_one(self, request: InferenceRequest) -> InferenceResult:
        """Run one inference call and return a normalized ``InferenceResult``."""

    def close(self) -> None:
        """Release any held resources (HTTP pools, etc.)."""


def sanitize_base_url(url: str) -> str:
    """Strip credentials, query string, and fragment from a URL for safe metadata logging."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<invalid-url>"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _sanitize_utf8_text(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_utf8_obj(value: Any, *, _depth: int = 0, _max_depth: int = 16) -> Any:
    if isinstance(value, str):
        return _sanitize_utf8_text(value)
    if _depth >= _max_depth:
        return "<max-depth-exceeded>"
    if isinstance(value, dict):
        return {
            (_sanitize_utf8_text(k) if isinstance(k, str) else k): _sanitize_utf8_obj(
                v, _depth=_depth + 1, _max_depth=_max_depth
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_utf8_obj(v, _depth=_depth + 1, _max_depth=_max_depth) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_utf8_obj(v, _depth=_depth + 1, _max_depth=_max_depth) for v in value]
    return value


def normalize_result(result: InferenceResult) -> InferenceResult:
    """Enforce the strict single-JSON output contract: no unwrapping, null on non-success."""
    status = result.status
    safe_error = _sanitize_utf8_text(result.error_detail)
    safe_reasoning = _sanitize_utf8_text(result.reasoning_content)
    safe_extra = _sanitize_utf8_obj(dict(result.extra_meta))

    if status not in VALID_BACKEND_STATUSES:
        return InferenceResult(
            status="request_failed",
            raw_output=None,
            latency_seconds=result.latency_seconds,
            error_detail=_sanitize_utf8_text(f"backend returned invalid status {status!r}"),
            reasoning_content=safe_reasoning,
            extra_meta=safe_extra,
        )
    if status != "success":
        return InferenceResult(
            status=status,
            raw_output=None,
            latency_seconds=result.latency_seconds,
            error_detail=safe_error,
            reasoning_content=safe_reasoning,
            extra_meta=safe_extra,
        )
    if not isinstance(result.raw_output, str) or result.raw_output == "":
        return InferenceResult(
            status="request_failed",
            raw_output=None,
            latency_seconds=result.latency_seconds,
            error_detail=safe_error or "model returned empty or non-string content",
            reasoning_content=safe_reasoning,
            extra_meta=safe_extra,
        )
    try:
        result.raw_output.encode("utf-8")
    except UnicodeEncodeError:
        return InferenceResult(
            status="request_failed",
            raw_output=None,
            latency_seconds=result.latency_seconds,
            error_detail="model returned invalid UTF-8 string (unpaired surrogate)",
            reasoning_content=None,
            extra_meta=safe_extra,
        )
    return InferenceResult(
        status=result.status,
        raw_output=result.raw_output,
        latency_seconds=result.latency_seconds,
        error_detail=safe_error,
        reasoning_content=safe_reasoning,
        extra_meta=safe_extra,
    )
