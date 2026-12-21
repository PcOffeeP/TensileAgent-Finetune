"""Deterministic pure-refusal targets, clip plans and synthetic RGB frames."""
from io import BytesIO
from typing import Any, Iterator

import numpy as np
from PIL import Image

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.score import MULTIS, SINGLES
from .constants import SAMPLE_KIND_SYNTHETIC_NO_IMAGE_REFUSAL, SAMPLE_KIND_SYNTHETIC_VISUAL_REFUSAL
from .data_guards import FoldIsolationContext, canonicalize_and_verify_target_json

VISUAL_REFUSAL_ARCHETYPES = (
    "pure_black", "pure_white", "solid_color", "dynamic_noise", "color_bars_corrupt", "black_flash_flicker",
)
VISUAL_REFUSAL_SIZES = ((192, 352), (288, 384), (512, 672))


def _refusal_labels(video_anomaly: str) -> tuple[dict[str, Any], str]:
    labels: dict[str, Any] = dict.fromkeys(SINGLES, "无法判断")
    labels.update({group: dict.fromkeys(items, "无法判断") for group, items in MULTIS.items()})
    labels["异常情况"]["视频异常"] = video_anomaly
    return canonicalize_and_verify_target_json(labels)


def build_no_image_refusal_labels() -> tuple[dict[str, Any], str]:
    return _refusal_labels("无法判断")


def build_visual_refusal_labels() -> tuple[dict[str, Any], str]:
    return _refusal_labels("是")


def plan_refusals(ctx: FoldIsolationContext, visual: int, no_image: int, num_frames: int) -> list[dict[str, Any]]:
    if visual == no_image == 0:
        return []
    rows = []
    for idx in range(visual):
        archetype = VISUAL_REFUSAL_ARCHETYPES[idx % len(VISUAL_REFUSAL_ARCHETYPES)]
        w, h = VISUAL_REFUSAL_SIZES[(idx // len(VISUAL_REFUSAL_ARCHETYPES) + idx) % len(VISUAL_REFUSAL_SIZES)]
        rows.append(dict(candidate_id=f"__syn_visual_refusal_{idx:03d}_{archetype}", source_id="__syn_visual_refusal",
                         sample_kind=SAMPLE_KIND_SYNTHETIC_VISUAL_REFUSAL, archetype=archetype,
                         width=w, height=h, total_frames=num_frames))
    for idx in range(no_image):
        rows.append(dict(candidate_id=f"__syn_no_image_refusal_{idx:03d}", source_id="__syn_no_image_refusal",
                         sample_kind=SAMPLE_KIND_SYNTHETIC_NO_IMAGE_REFUSAL, width=None, height=None, total_frames=0))
    reserved = set(ctx.manifest_by_id).union(
        (row["source_id"] for row in ctx.review_candidates.values()),
        ctx.fold_train_sources, ctx.fold_val_sources, ctx.test_sources, ctx.eval_test_sources,
        ctx.eval_dev_cids, ctx.eval_test_cids, ctx.exclusions.excluded_candidate_ids,
        ctx.exclusions.excluded_source_ids, ctx.exclusions.isolated_virtual_ids,
    )
    for row in rows:
        if row["candidate_id"] in reserved or row["source_id"] in reserved:
            raise InputError(f"synthetic refusal ID overlaps real or reserved data: {row['candidate_id']}, {row['source_id']}")
    return rows


def visual_pngs(row: dict[str, Any], seed: int) -> Iterator[bytes]:
    """Draw each clip with its own reproducible RNG, independent of export order or channel."""
    rng = np.random.default_rng(int.from_bytes(f"{seed}/{row['candidate_id']}".encode(), "big"))
    w, h = row["width"], row["height"]
    archetype = row["archetype"]
    colors = np.array([(230, 230, 230), (220, 200, 0), (0, 190, 190), (0, 180, 0),
                       (210, 0, 180), (210, 0, 0), (0, 0, 190)], dtype=np.uint8)
    solid_palette = ((128, 128, 128), (70, 130, 180), (34, 139, 34), (96, 96, 110))
    solid_rgb = solid_palette[int(rng.integers(0, len(solid_palette)))]
    use_sensor_noise = bool(rng.integers(0, 2))
    for order in range(row["total_frames"]):
        if archetype == "dynamic_noise":
            im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        elif archetype == "color_bars_corrupt":
            bands = colors[(np.arange(w) * len(colors) // w + order) % len(colors)]
            im = Image.fromarray(np.broadcast_to(bands, (h, w, 3)))
        elif archetype == "pure_black" and use_sensor_noise:
            im = Image.fromarray(rng.integers(0, 7, (h, w, 3), dtype=np.uint8))
        elif archetype == "pure_white" and use_sensor_noise:
            im = Image.fromarray(rng.integers(249, 256, (h, w, 3), dtype=np.uint8))
        elif archetype == "solid_color":
            im = Image.new("RGB", (w, h), solid_rgb)
        else:
            color = {"pure_black": "black", "pure_white": "white",
                     "black_flash_flicker": "white" if order == row["total_frames"] // 2 else "black"}[archetype]
            im = Image.new("RGB", (w, h), color)
        buf = BytesIO()
        im.save(buf, format="PNG")
        yield buf.getvalue()
