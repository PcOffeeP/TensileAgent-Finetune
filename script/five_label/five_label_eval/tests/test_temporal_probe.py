"""Offline unit and end-to-end tests for ``script.five_label.five_label_eval.temporal_probe``.

All tests run 100% offline with zero GPU, zero model weights, and zero network access:
- Perturbation math (all 7 modes, K=8 and K=16, derangement guarantees, fail-closed checks).
- Security & contract guards (DEC-007 exclusions, sealed ``eval-test-v1`` refusal,
  symlink/path-escape guards, PNG magic & SHA-256 verification, read-only guarantee).
- End-to-end ``plan -> run (HttpBackend MockTransport & FakeBackend) -> compare``
  verifying actual base64 PNG frame ordering in HTTP payloads, distinct ``input_id``
  anti-contamination, strict width-band separation (``w_le_200`` / ``w_200_400`` /
  ``w_gt_400``), and exact flip-rate / directional-flip / collapse arithmetic.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from script.five_label.five_label_eval import infer, score, temporal_probe as tp
from script.five_label.five_label_eval.backends.fake_backend import FakeBackend
from script.five_label.five_label_eval.backends.http_backend import HttpBackend
from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.frames import (
    RECORD_SCHEMA,
    compute_record_input_id,
    sample_frame_indices,
    size_bucket,
)

# Minimal valid 1x1 PNG bytes; trailing bytes after IEND keep PNG header valid and unique per frame.
PNG_HEADER = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01"
    b"\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_labels(
    *,
    state: str = "发生断裂",
    mode: str = "韧性断裂",
    pos: str = "标距内",
    elongation: str = "是",
    necking: str = "是",
    cracking: str = "否",
) -> dict[str, Any]:
    return {
        "断裂状态": state,
        "断裂模式": mode,
        "断裂位置": pos,
        "异常情况": {"未夹紧": "否", "视频异常": "否", "爆炸性断裂": "否"},
        "断裂现象": {
            "伸长": elongation,
            "颈缩": necking,
            "开裂": cracking,
            "界面分离": "否",
            "断后脱夹": "否",
        },
    }


def _build_fixture(
    tmp_path: Path,
    specs: list[dict[str, Any]],
    *,
    num_frames: int = 8,
    total_frames: int = 240,
    manifest_eval_subset_id: str | None = None,
) -> dict[str, Any]:
    """Create valid L3 PNGs, records.jsonl, manifest.json, reviews.jsonl, and prompt.txt."""
    frames_dir = tmp_path / f"frames_{num_frames}f"
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = hashlib.sha256(f"manifest:{num_frames}:{len(specs)}".encode()).hexdigest()

    records: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    frame_tokens_by_cid: dict[str, list[bytes]] = {}

    indices = sample_frame_indices(total_frames, num_frames)

    for idx, spec in enumerate(specs):
        cid = spec["candidate_id"]
        sid = spec["source_id"]
        stype = spec.get("source_type", "real")
        width = spec["width"]
        height = spec.get("height", 240)
        labels = spec.get("labels", _make_labels())
        review_status = spec.get("review_status", "confirmed")
        review_id = spec.get("review_id", f"rev_{idx + 1:03d}")

        clip_sha = hashlib.sha256(f"clip:{cid}:{num_frames}".encode()).hexdigest()
        clip_dir = frames_dir / cid
        clip_dir.mkdir(parents=True, exist_ok=True)

        frame_entries: list[dict[str, Any]] = []
        raw_payloads: list[bytes] = []
        for order, clip_idx in enumerate(indices):
            name = f"frame_{order + 1:03d}.png"
            payload = PNG_HEADER + f"CID={cid}|ORDER={order}|CLIP_IDX={clip_idx}".encode("ascii")
            (clip_dir / name).write_bytes(payload)
            raw_payloads.append(payload)
            frame_entries.append(
                {
                    "display_order": order,
                    "decode_order": order,
                    "clip_frame_index": clip_idx,
                    "roi_frame_index": 500 + clip_idx,
                    "original_source_frame_index": 500 + clip_idx,
                    "is_anchor": False,
                    "anchor_ref": None,
                    "media_role": "clip",
                    "image": name,
                    "pts_seconds": round(clip_idx / 30.0, 4),
                    "width": width,
                    "height": height,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "frame_index_mapping": {
                        "clip_to_roi": {"kind": "manifest_replay", "offset": 500, "reason": None},
                        "clip_to_model_input": {
                            "kind": "ffmpeg_select_nth_decoded_frame",
                            "offset": None,
                            "reason": "test",
                            "sampling_rule": "evenly_spaced_inclusive",
                            "target_frame_count": num_frames,
                            "short_clip_policy": "fail_closed",
                            "resize": None,
                        },
                        "roi_to_original": {
                            "kind": "explicit_pairs",
                            "offset": 0,
                            "method": "manifest_anchors",
                            "reason": None,
                        },
                    },
                }
            )
        frame_tokens_by_cid[cid] = raw_payloads

        record: dict[str, Any] = {
            "record_schema": RECORD_SCHEMA,
            "candidate_id": cid,
            "clip_sha256": clip_sha,
            "manifest_sha256": manifest_sha,
            "input_id": "",
            "frame_count_convention": "decoded",
            "sampling": {
                "sampling_rule": "evenly_spaced_inclusive",
                "target_frame_count": num_frames,
                "short_clip_policy": "fail_closed",
                "resize": None,
            },
            "media": {
                "width": width,
                "height": height,
                "size_bucket": size_bucket(width),
                "fps": 30.0,
                "total_frames": total_frames,
                "sha256": clip_sha,
            },
            "verification": {
                "method": "manifest_anchors",
                "verdict_id": "replay@test",
                "evidence_sha256": "e" * 64,
                "conditions": {"explicit_pairs": [True, True, True]},
            },
            "lineage_media": {
                "l0": {"total_frames": 2000, "total_frames_source": "decoded", "sha256": "0" * 64, "declared_sha256": "0" * 64},
                "l1": {"total_frames": 2000, "total_frames_source": "decoded", "sha256": "1" * 64, "declared_sha256": "1" * 64},
                "l2": {"total_frames": total_frames, "total_frames_source": "decoded", "sha256": clip_sha, "declared_sha256": clip_sha},
            },
            "frames": frame_entries,
        }
        record["input_id"] = compute_record_input_id(record)
        records.append(record)

        samples.append(
            {
                "manifest_sha256": manifest_sha,
                "candidate_id": cid,
                "clip_sha256": clip_sha,
                "source_id": sid,
                "source_type": stype,
                "review_id": review_id,
            }
        )
        reviews.append(
            {
                "manifest_sha256": manifest_sha,
                "candidate_id": cid,
                "clip_sha256": clip_sha,
                "source_id": sid,
                "source_type": stype,
                "review_id": review_id,
                "review_status": review_status,
                "labels": labels,
            }
        )

    manifest: dict[str, Any] = {
        "manifest_version": f"probe-test-{num_frames}f/1",
        "samples": samples,
    }
    if manifest_eval_subset_id is not None:
        manifest["eval_subset_id"] = manifest_eval_subset_id

    records_path = frames_dir / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / f"manifest_{num_frames}f.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reviews_path = tmp_path / f"reviews_{num_frames}f.jsonl"
    reviews_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in reviews) + "\n",
        encoding="utf-8",
    )
    prompt_path = tmp_path / "prompt.txt"
    prompt_text = "  Judge tensile video carefully and output single JSON.\n"
    prompt_path.write_text(prompt_text, encoding="utf-8")

    return {
        "frames_dir": frames_dir,
        "records_path": records_path,
        "manifest_path": manifest_path,
        "reviews_path": reviews_path,
        "prompt_path": prompt_path,
        "prompt_text": prompt_text,
        "records": records,
        "manifest": manifest,
        "reviews": reviews,
        "frame_tokens_by_cid": frame_tokens_by_cid,
    }


def _decode_http_frame_orders(payload: dict[str, Any]) -> tuple[str | None, list[int]]:
    """Decode ``CID=...`` and ``ORDER=...`` markers embedded in mock PNG data URLs."""
    content = payload["messages"][0]["content"]
    cid_seen: str | None = None
    orders: list[int] = []
    for item in content:
        if item.get("type") != "image_url":
            continue
        url = item["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        raw = base64.b64decode(url.split(",", 1)[1])
        assert raw.startswith(PNG_HEADER)
        marker = raw[len(PNG_HEADER) :].decode("ascii")
        parts = dict(kv.split("=", 1) for kv in marker.split("|"))
        if cid_seen is None:
            cid_seen = parts["CID"]
        else:
            assert cid_seen == parts["CID"]
        orders.append(int(parts["ORDER"]))
    return cid_seen, orders


# --------------------------------------------------------------------------------------
# 1. Permutation modes, determinism, derangement, K=8 & K=16, fail-closed invalid inputs
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("num_frames", [8, 16])
def test_all_permutation_modes_for_k8_and_k16(num_frames: int):
    expected_orig = tuple(range(num_frames))
    expected_rev = tuple(range(num_frames - 1, -1, -1))
    mid = num_frames // 2

    assert tp.compute_permutation(num_frames, "original") == expected_orig
    assert tp.compute_permutation(num_frames, "reverse") == expected_rev
    assert tp.compute_permutation(num_frames, "repeat_first") == (0,) * num_frames
    assert tp.compute_permutation(num_frames, "repeat_mid") == (mid,) * num_frames
    assert tp.compute_permutation(num_frames, "repeat_last") == (num_frames - 1,) * num_frames
    assert tp.compute_permutation(num_frames, "single_mid") == (mid,)
    assert len(tp.compute_permutation(num_frames, "single_mid")) == 1

    # Shuffle: deterministic, full permutation, true derangement, != original and != reverse.
    p1 = tp.compute_permutation(num_frames, "shuffle", seed=123, salt="clip_a")
    p2 = tp.compute_permutation(num_frames, "shuffle", seed=123, salt="clip_a")
    p3 = tp.compute_permutation(num_frames, "shuffle", seed=124, salt="clip_a")
    p4 = tp.compute_permutation(num_frames, "shuffle", seed=123, salt="clip_b")
    assert p1 == p2
    assert len(p1) == num_frames
    assert sorted(p1) == list(range(num_frames))
    assert all(p1[i] != i for i in range(num_frames))
    assert p1 != expected_orig and p1 != expected_rev
    assert len({p1, p3, p4}) >= 2


@pytest.mark.parametrize("num_frames", [3, 4, 8, 16])
def test_shuffle_derangement_guarantee_across_many_seeds(num_frames: int):
    orig = tuple(range(num_frames))
    rev = tuple(range(num_frames - 1, -1, -1))
    for seed in range(50):
        perm = tp.compute_permutation(num_frames, "shuffle", seed=seed, salt=f"s{seed}")
        assert sorted(perm) == list(range(num_frames))
        assert all(perm[i] != i for i in range(num_frames)), f"fixed point in {perm}"
        assert perm != orig
        assert perm != rev


def test_permutation_fail_closed_on_invalid_k_mode_and_seed():
    for bad_k in (0, -1, -8, True, False, "8", 8.0):
        with pytest.raises(InputError):
            tp.compute_permutation(bad_k, "original")  # type: ignore[arg-type]

    for mode in ("reverse", "repeat_first", "repeat_mid", "repeat_last"):
        with pytest.raises(InputError):
            tp.compute_permutation(1, mode)

    for small_k in (1, 2):
        with pytest.raises(InputError):
            tp.compute_permutation(small_k, "shuffle", seed=42)

    with pytest.raises(InputError):
        tp.compute_permutation(8, "unknown_mode")

    with pytest.raises(InputError):
        tp.compute_permutation(8, "reverse", seed=42)

    with pytest.raises(InputError):
        tp.compute_permutation(8, "shuffle", seed=True)  # type: ignore[arg-type]

    with pytest.raises(InputError):
        tp.compute_permutation(8, "shuffle", seed="42")  # type: ignore[arg-type]


def test_probe_input_id_roundtrip_and_anti_contamination():
    base = "input@sha256:" + "a" * 64
    orig_id = tp.probe_input_id(base, mode="original")
    rev_id = tp.probe_input_id(base, mode="reverse")
    shuf_default_id = tp.probe_input_id(base, mode="shuffle")
    shuf_custom_id = tp.probe_input_id(base, mode="shuffle", seed=99)

    assert orig_id == f"temporal_probe:original:none:{base}"
    assert rev_id == f"temporal_probe:reverse:none:{base}"
    assert shuf_default_id == f"temporal_probe:shuffle:{tp.DEFAULT_SHUFFLE_SEED}:{base}"
    assert shuf_custom_id == f"temporal_probe:shuffle:99:{base}"
    assert orig_id != base

    assert tp.parse_probe_input_id(orig_id) == ("original", None, base)
    assert tp.parse_probe_input_id(shuf_custom_id) == ("shuffle", 99, base)
    assert tp.parse_probe_input_id(base) is None

    # Refuse double-prefixing or Run B prefixing.
    with pytest.raises(InputError):
        tp.probe_input_id(orig_id, mode="reverse")
    with pytest.raises(InputError):
        tp.probe_input_id(f"no_image:{base}", mode="reverse")
    with pytest.raises(InputError):
        tp.parse_probe_input_id(f"temporal_probe:shuffle:none:{base}")
    with pytest.raises(InputError):
        tp.parse_probe_input_id(f"temporal_probe:reverse:42:{base}")
    with pytest.raises(InputError):
        tp.parse_probe_input_id(f"temporal_probe:bogus:none:{base}")


# --------------------------------------------------------------------------------------
# 2. DEC-007 exclusions, sealed eval-test-v1 refusal, symlink/path-escape/SHA-256 guards
# --------------------------------------------------------------------------------------
def test_dec007_exclusions_enforced_in_plan_run_and_compare(tmp_path: Path):
    fx = _build_fixture(
        tmp_path,
        [{"candidate_id": "video_0006_pre_06", "source_id": "video_0006", "width": 320}],
    )
    with pytest.raises(InputError, match="DEC-007"):
        tp.build_probe_plan(fx["records"], fx["manifest"], modes=["reverse"])

    with pytest.raises(InputError, match="DEC-007"):
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_excl",
            prompt_id="p1",
            prompt_text=fx["prompt_text"],
            model_id="fake",
            frames_dir=fx["frames_dir"],
        )

    # CLI also exits non-zero (2).
    rc = tp.main(
        [
            "plan",
            "--manifest",
            str(fx["manifest_path"]),
            "--input-config",
            str(fx["records_path"]),
            "--mode",
            "reverse",
        ]
    )
    assert rc == 2


def test_sealed_eval_test_v1_fail_closed_refusal_all_entry_points(tmp_path: Path, capsys):
    # (a) Direct --candidate-ids pointing to official data/eval-subsets/eval-test-v1.json
    clean_fx = _build_fixture(
        tmp_path / "clean",
        [{"candidate_id": "video_9001_fracture_01", "source_id": "video_9001", "width": 480}],
    )
    rc = tp.main(
        [
            "plan",
            "--manifest",
            str(clean_fx["manifest_path"]),
            "--input-config",
            str(clean_fx["records_path"]),
            "--candidate-ids",
            str(tp.DEFAULT_SEALED_TEST_PATH),
            "--mode",
            "reverse",
        ]
    )
    assert rc == 2
    assert "eval-test-v1" in capsys.readouterr().err

    # (b) Stripped plain JSON array containing one eval-test-v1 candidate (video_0005_coverage_01)
    sealed_fx = _build_fixture(
        tmp_path / "sealed_cid",
        [{"candidate_id": "video_0005_coverage_01", "source_id": "video_0005", "width": 480}],
    )
    stripped_ids = tmp_path / "stripped_ids.json"
    stripped_ids.write_text(json.dumps(["video_0005_coverage_01"]), encoding="utf-8")
    rc = tp.main(
        [
            "plan",
            "--manifest",
            str(sealed_fx["manifest_path"]),
            "--input-config",
            str(sealed_fx["records_path"]),
            "--candidate-ids",
            str(stripped_ids),
            "--mode",
            "reverse",
        ]
    )
    assert rc == 2
    assert "eval-test-v1" in capsys.readouterr().err

    # (c) Synthetic candidate sharing a sealed test source_id (video_0005) without eval_subset_id tag
    sealed_src_fx = _build_fixture(
        tmp_path / "sealed_src",
        [{"candidate_id": "video_0005_custom_99", "source_id": "video_0005", "width": 320}],
    )
    with pytest.raises(InputError, match="eval-test-v1"):
        tp.build_probe_plan(sealed_src_fx["records"], sealed_src_fx["manifest"], modes=["original"])
    with pytest.raises(InputError, match="eval-test-v1"):
        tp.run_probe_inference(
            sealed_src_fx["records"],
            sealed_src_fx["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_sealed",
            prompt_id="p1",
            prompt_text=sealed_src_fx["prompt_text"],
            model_id="fake",
            frames_dir=sealed_src_fx["frames_dir"],
        )

    # (d) Manifest declaring eval_subset_id="eval-test-v1" or split="test_B1"
    tagged_manifest = dict(clean_fx["manifest"], eval_subset_id="eval-test-v1")
    with pytest.raises(InputError, match="eval-test-v1"):
        tp.build_probe_plan(clean_fx["records"], tagged_manifest, modes=["reverse"])

    split_manifest = dict(clean_fx["manifest"], split="test_B1")
    with pytest.raises(InputError, match="test_B1"):
        tp.build_probe_plan(clean_fx["records"], split_manifest, modes=["reverse"])

    # (e) compare refuses sealed eval-test-v1 scored results or predictions
    sealed_scored = score._score_impl(
        sealed_fx["manifest"],
        sealed_fx["reviews"],
        [
            {
                "candidate_id": "video_0005_coverage_01",
                "clip_sha256": sealed_fx["records"][0]["clip_sha256"],
                "run_id": "r_orig",
                "model_id": "fake",
                "prompt_id": "p1",
                "input_id": tp.probe_input_id(sealed_fx["records"][0]["input_id"], mode="original"),
                "request_id": "r_orig/video_0005_coverage_01",
                "raw_output": json.dumps(_make_labels(), ensure_ascii=False),
                "status": "success",
                "input_review_id": None,
            }
        ],
    )
    with pytest.raises(InputError, match="eval-test-v1"):
        tp.compare_scored_results(sealed_scored, [("reverse", sealed_scored)], records=sealed_fx["records"])

    # (f) Tampered/missing sealed test subset file fails closed
    with pytest.raises(InputError):
        tp.load_sealed_test_guard(tmp_path / "does_not_exist.json")


def test_symlink_path_escape_png_magic_and_sha256_guards(tmp_path: Path):
    base_spec = [{"candidate_id": "video_9001_fracture_01", "source_id": "video_9001", "width": 320}]

    # (a) Symlinked frame PNG refused
    fx_sym_png = _build_fixture(tmp_path / "sym_png", base_spec)
    target_png = fx_sym_png["frames_dir"] / "video_9001_fracture_01" / "frame_001.png"
    real_copy = tmp_path / "sym_png" / "real_frame_001.png"
    real_copy.write_bytes(target_png.read_bytes())
    target_png.unlink()
    target_png.symlink_to(real_copy)
    with pytest.raises(InputError, match="symlink"):
        tp.run_probe_inference(
            fx_sym_png["records"],
            fx_sym_png["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_sym1",
            prompt_id="p1",
            prompt_text=fx_sym_png["prompt_text"],
            model_id="fake",
            frames_dir=fx_sym_png["frames_dir"],
        )

    # (b) Symlinked candidate directory refused
    fx_sym_dir = _build_fixture(tmp_path / "sym_dir", base_spec)
    clip_dir = fx_sym_dir["frames_dir"] / "video_9001_fracture_01"
    moved_dir = tmp_path / "sym_dir" / "external_clip"
    clip_dir.rename(moved_dir)
    clip_dir.symlink_to(moved_dir)
    with pytest.raises(InputError, match="symlink"):
        tp.run_probe_inference(
            fx_sym_dir["records"],
            fx_sym_dir["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_sym2",
            prompt_id="p1",
            prompt_text=fx_sym_dir["prompt_text"],
            model_id="fake",
            frames_dir=fx_sym_dir["frames_dir"],
        )

    # (c) Path escape in frame image name refused
    fx_escape = _build_fixture(tmp_path / "escape", base_spec)
    bad_record = json.loads(json.dumps(fx_escape["records"][0]))
    bad_record["frames"][0]["image"] = "../evil.png"
    bad_record["input_id"] = compute_record_input_id(bad_record)
    with pytest.raises(InputError, match="safe path component"):
        tp.run_probe_inference(
            [bad_record],
            fx_escape["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_esc",
            prompt_id="p1",
            prompt_text=fx_escape["prompt_text"],
            model_id="fake",
            frames_dir=fx_escape["frames_dir"],
        )

    # (d) SHA-256 mismatch refused
    fx_sha = _build_fixture(tmp_path / "sha_mismatch", base_spec)
    p = fx_sha["frames_dir"] / "video_9001_fracture_01" / "frame_003.png"
    p.write_bytes(p.read_bytes() + b"TAMPERED")
    with pytest.raises(InputError, match="sha256 mismatch"):
        tp.run_probe_inference(
            fx_sha["records"],
            fx_sha["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_sha",
            prompt_id="p1",
            prompt_text=fx_sha["prompt_text"],
            model_id="fake",
            frames_dir=fx_sha["frames_dir"],
        )

    # (e) Non-PNG bytes refused even when record sha256 matches
    fx_magic = _build_fixture(tmp_path / "bad_magic", base_spec)
    p = fx_magic["frames_dir"] / "video_9001_fracture_01" / "frame_001.png"
    junk = b"NOT_A_PNG_FILE_AT_ALL"
    p.write_bytes(junk)
    rec = json.loads(json.dumps(fx_magic["records"][0]))
    rec["frames"][0]["sha256"] = hashlib.sha256(junk).hexdigest()
    rec["input_id"] = compute_record_input_id(rec)
    with pytest.raises(InputError, match="valid PNG"):
        tp.run_probe_inference(
            [rec],
            fx_magic["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r_magic",
            prompt_id="p1",
            prompt_text=fx_magic["prompt_text"],
            model_id="fake",
            frames_dir=fx_magic["frames_dir"],
        )


def test_unsupported_frame_count_and_mixed_k_refused(tmp_path: Path):
    fx_4 = _build_fixture(
        tmp_path / "k4",
        [{"candidate_id": "video_9001_fracture_01", "source_id": "video_9001", "width": 320}],
        num_frames=4,
    )
    with pytest.raises(InputError, match="target_frame_count"):
        tp.build_probe_plan(fx_4["records"], fx_4["manifest"], modes=["reverse"])

    # Mixed K=8 and K=16 in one batch refused
    fx_8 = _build_fixture(
        tmp_path / "k8",
        [{"candidate_id": "video_9001_fracture_01", "source_id": "video_9001", "width": 320}],
        num_frames=8,
    )
    fx_16 = _build_fixture(
        tmp_path / "k16",
        [{"candidate_id": "video_9002_fracture_01", "source_id": "video_9002", "width": 320}],
        num_frames=16,
    )
    merged_manifest = {
        "manifest_version": "mixed/1",
        "samples": fx_8["manifest"]["samples"] + fx_16["manifest"]["samples"],
    }
    with pytest.raises(InputError, match="mixed sampling policies"):
        tp.build_probe_plan(fx_8["records"] + fx_16["records"], merged_manifest, modes=["reverse"])


def test_fake_guard_and_exclusive_non_overwriting_outputs(tmp_path: Path):
    fx = _build_fixture(
        tmp_path,
        [{"candidate_id": "video_9001_fracture_01", "source_id": "video_9001", "width": 320}],
    )
    # Fake backend refuses non-fake model_id
    with pytest.raises(InputError, match="fake"):
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r1",
            prompt_id="p1",
            prompt_text=fx["prompt_text"],
            model_id="qwen3-vl",
            frames_dir=fx["frames_dir"],
        )
    # HttpBackend refuses model_id="fake"
    with pytest.raises(InputError, match="fake"):
        HttpBackend(endpoint="http://127.0.0.1:8000", model_id="fake")

    # Non-overwriting output check
    out_path = tmp_path / "preds.jsonl"
    out_path.write_text("existing\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=FakeBackend(),
            mode="reverse",
            run_id="r2",
            prompt_id="p1",
            prompt_text=fx["prompt_text"],
            model_id="fake",
            frames_dir=fx["frames_dir"],
            output_path=out_path,
            meta_output_path=tmp_path / "preds.jsonl.meta.json",
        )
    assert out_path.read_text(encoding="utf-8") == "existing\n"


# --------------------------------------------------------------------------------------
# 3. End-to-end plan -> run (MockTransport HTTP & FakeBackend) -> compare
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("num_frames", [8, 16])
def test_http_mock_transport_payload_order_all_modes_and_readonly_disk(tmp_path: Path, num_frames: int):
    specs = [
        {"candidate_id": "video_9001_fracture_01", "source_id": "video_9001", "width": 180},
        {"candidate_id": "video_9002_fracture_01", "source_id": "video_9002", "width": 480},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=num_frames)

    # Snapshot all PNG digests on disk before running any probe mode.
    before_digests = {
        str(p.relative_to(fx["frames_dir"])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(fx["frames_dir"].rglob("*.png"))
    }

    plan = tp.build_probe_plan(
        fx["records"],
        fx["manifest"],
        modes=tp.PERTURBATION_MODES,
        probe_seed=77,
        frames_dir=fx["frames_dir"],
    )
    assert plan["source_num_frames"] == num_frames
    assert set(plan["plans"]) == set(tp.PERTURBATION_MODES)

    for mode in tp.PERTURBATION_MODES:
        observed_orders: dict[str, list[int]] = {}
        observed_prompts: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            cid, orders = _decode_http_frame_orders(body)
            assert cid is not None
            observed_orders[cid] = orders
            text_items = [c["text"] for c in body["messages"][0]["content"] if c.get("type") == "text"]
            assert len(text_items) == 1
            observed_prompts.append(text_items[0])
            # Zero metadata leakage check
            assert cid not in text_items[0]
            assert str(fx["frames_dir"]) not in json.dumps(body)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(_make_labels(), ensure_ascii=False)}}]},
            )

        backend = HttpBackend(
            endpoint="http://127.0.0.1:8000",
            model_id="qwen3-vl-8b-test",
            transport=httpx.MockTransport(_handler),
        )
        out_jsonl = tmp_path / f"preds_{num_frames}f_{mode}.jsonl"
        out_meta = tmp_path / f"preds_{num_frames}f_{mode}.jsonl.meta.json"
        seed = 77 if mode == "shuffle" else None
        preds, meta = tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=backend,
            mode=mode,
            probe_seed=seed,
            run_id=f"run_{num_frames}f_{mode}",
            prompt_id="prompt@sha256:" + "1" * 64,
            prompt_text=fx["prompt_text"],
            model_id="qwen3-vl-8b-test",
            frames_dir=fx["frames_dir"],
            output_path=out_jsonl,
            meta_output_path=out_meta,
        )
        backend.close()

        # Exact verbatim prompt sent
        assert observed_prompts == [fx["prompt_text"], fx["prompt_text"]]
        assert meta["schema"] == tp.PROBE_SCHEMA
        assert meta["probe_mode"] == mode
        assert meta["probe_seed"] == seed
        assert meta["source_num_frames"] == num_frames
        assert meta["num_frames"] == (1 if mode == "single_mid" else num_frames)
        assert meta["run_status"] == "completed"

        # Every candidate received the exact planned permutation in HTTP payload and distinct input_id.
        plan_by_cid = {row["candidate_id"]: row for row in plan["plans"][mode]}
        meta_req_by_cid = {row["candidate_id"]: row for row in meta["requests"]}
        for row in preds:
            cid = row["candidate_id"]
            expected_perm = plan_by_cid[cid]["frame_permutation"]
            assert observed_orders[cid] == expected_perm
            assert meta_req_by_cid[cid]["frame_permutation"] == expected_perm
            assert row["input_id"] == plan_by_cid[cid]["probe_input_id"]
            assert row["input_id"].startswith(f"temporal_probe:{mode}:")
            assert row["num_frames"] == len(expected_perm)
            if mode == "single_mid":
                assert len(observed_orders[cid]) == 1
                assert row["num_frames"] == 1

    # Original PNGs on disk were NEVER mutated.
    after_digests = {
        str(p.relative_to(fx["frames_dir"])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(fx["frames_dir"].rglob("*.png"))
    }
    assert after_digests == before_digests


def test_end_to_end_compare_exact_per_band_math_and_directional_diagnostics(tmp_path: Path):
    """End-to-end plan -> HttpBackend(MockTransport) -> score -> compare with exact math assertions.

    Creates 12 clips across 12 distinct clean sources (4 per width band, including boundary
    widths 200 -> w_le_200 and 400 -> w_gt_400 per docs/eval/eval-subset.md §1):
    - w_le_200 (widths 120, 160, 180, 200): 3 true 发生断裂 + 1 true 未断裂
    - w_200_400 (widths 201, 256, 320, 399): 3 true 发生断裂 + 1 true 已断裂
    - w_gt_400 (widths 400, 480, 640, 800): 4 true 发生断裂
    """
    specs = [
        # w_le_200 (4 clips, 4 sources)
        {"candidate_id": "video_9101_f01", "source_id": "video_9101", "width": 120, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9102_f01", "source_id": "video_9102", "width": 160, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9103_f01", "source_id": "video_9103", "width": 180, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9104_p01", "source_id": "video_9104", "width": 200, "labels": _make_labels(state="未断裂", mode="无法判断", pos="无法判断", elongation="否", necking="否")},
        # w_200_400 (4 clips, 4 sources)
        {"candidate_id": "video_9201_f01", "source_id": "video_9201", "width": 201, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9202_f01", "source_id": "video_9202", "width": 256, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9203_f01", "source_id": "video_9203", "width": 320, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9204_q01", "source_id": "video_9204", "width": 399, "labels": _make_labels(state="已断裂", elongation="否", necking="否")},
        # w_gt_400 (4 clips, 4 sources)
        {"candidate_id": "video_9301_f01", "source_id": "video_9301", "width": 400, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9302_f01", "source_id": "video_9302", "width": 480, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9303_f01", "source_id": "video_9303", "width": 640, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9304_f01", "source_id": "video_9304", "width": 800, "labels": _make_labels(state="发生断裂")},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    truth_by_cid = {s["candidate_id"]: s["labels"] for s in specs}

    # Simulated VLM behavior keyed by (cid, detected_order_kind)
    def _mock_response_for(cid: str, orders: list[int]) -> dict[str, Any]:
        # Original order [0..7]: 100% accurate across all bands.
        if orders == list(range(8)):
            return truth_by_cid[cid]
        # Reverse order [7..0]:
        if orders == list(range(7, -1, -1)):
            # w_gt_400 (4 true 发生断裂): 1 stays 发生断裂, 1 -> 未断裂, 1 -> 已断裂, 1 -> 无法判断
            if cid == "video_9301_f01":
                return _make_labels(state="发生断裂", elongation="是", necking="是")
            if cid == "video_9302_f01":
                return _make_labels(state="未断裂", elongation="否", necking="否")
            if cid == "video_9303_f01":
                return _make_labels(state="已断裂", elongation="否", necking="无法判断")
            if cid == "video_9304_f01":
                return _make_labels(state="无法判断", elongation="无法判断", necking="无法判断")
            # w_200_400: 2 of 3 true 发生断裂 flip to 未断裂, 1 stays; 已断裂 stays 已断裂
            if cid in ("video_9201_f01", "video_9202_f01"):
                return _make_labels(state="未断裂", elongation="否", necking="否")
            return truth_by_cid[cid]
        # repeat_first [0]*8: collapses ALL true 发生断裂 clips in every band to 未断裂 & elongation=否
        if orders == [0] * 8:
            if truth_by_cid[cid]["断裂状态"] == "发生断裂":
                return _make_labels(state="未断裂", elongation="否", necking="否")
            return truth_by_cid[cid]
        # repeat_last [7]*8: collapses ALL true 发生断裂 clips to 已断裂
        if orders == [7] * 8:
            if truth_by_cid[cid]["断裂状态"] == "发生断裂":
                return _make_labels(state="已断裂", elongation="否", necking="否")
            return truth_by_cid[cid]
        # repeat_mid [4]*8: collapses true 发生断裂 clips to 无法判断
        if orders == [4] * 8:
            if truth_by_cid[cid]["断裂状态"] == "发生断裂":
                return _make_labels(state="无法判断", mode="无法判断", pos="无法判断", elongation="无法判断", necking="无法判断")
            return truth_by_cid[cid]
        # single_mid [4]: collapses to 无法判断
        if orders == [4]:
            return _make_labels(state="无法判断", mode="无法判断", pos="无法判断", elongation="无法判断", necking="无法判断")
        # shuffle (derangement): flips half of w_gt_400 true 发生断裂 clips to 未断裂
        if sorted(orders) == list(range(8)):
            if cid in ("video_9301_f01", "video_9302_f01"):
                return _make_labels(state="未断裂", elongation="否", necking="否")
            return truth_by_cid[cid]
        raise AssertionError(f"unexpected frame order {orders}")

    prompt_id = "prompt@sha256:" + "9" * 64
    model_id = "qwen3-vl-sim"
    pred_paths: dict[str, Path] = {}
    scored_paths: dict[str, Path] = {}

    for mode in ("original", "reverse", "shuffle", "repeat_first", "repeat_mid", "repeat_last", "single_mid"):
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            cid, orders = _decode_http_frame_orders(body)
            assert cid is not None
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(_mock_response_for(cid, orders), ensure_ascii=False)}}]},
            )

        backend = HttpBackend(
            endpoint="http://127.0.0.1:8000",
            model_id=model_id,
            max_pixels=65536,
            transport=httpx.MockTransport(_handler),
        )
        p_out = tmp_path / f"preds_{mode}.jsonl"
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=backend,
            mode=mode,
            probe_seed=55 if mode == "shuffle" else None,
            run_id=f"run_{mode}",
            prompt_id=prompt_id,
            prompt_text=fx["prompt_text"],
            model_id=model_id,
            frames_dir=fx["frames_dir"],
            output_path=p_out,
            meta_output_path=tmp_path / f"preds_{mode}.jsonl.meta.json",
        )
        backend.close()
        pred_paths[mode] = p_out

        # Score via official score CLI!
        s_dir = tmp_path / f"score_{mode}"
        assert (
            score.main(
                [
                    "--manifest",
                    str(fx["manifest_path"]),
                    "--reviews",
                    str(fx["reviews_path"]),
                    "--predictions",
                    str(p_out),
                    "--output",
                    str(s_dir),
                ]
            )
            == 0
        )
        scored_paths[mode] = s_dir / "results.json"

    # Run compare via CLI (results.json path)
    cmp_dir_results = tmp_path / "compare_from_results"
    rc = tp.main(
        [
            "compare",
            "--baseline-results",
            str(scored_paths["original"]),
            "--perturbed-results",
            str(scored_paths["reverse"]),
            str(scored_paths["shuffle"]),
            str(scored_paths["repeat_first"]),
            str(scored_paths["repeat_mid"]),
            str(scored_paths["repeat_last"]),
            str(scored_paths["single_mid"]),
            "--records",
            str(fx["records_path"]),
            "--output",
            str(cmp_dir_results),
        ]
    )
    assert rc == 0
    cmp_json = json.loads((cmp_dir_results / "comparison.json").read_text(encoding="utf-8"))
    report_md = (cmp_dir_results / "report.md").read_text(encoding="utf-8")

    # Run compare via CLI (direct predictions + manifest + reviews path) and verify identical JSON!
    cmp_dir_preds = tmp_path / "compare_from_preds"
    rc2 = tp.main(
        [
            "compare",
            "--manifest",
            str(fx["manifest_path"]),
            "--reviews",
            str(fx["reviews_path"]),
            "--baseline-predictions",
            str(pred_paths["original"]),
            "--perturbed-predictions",
            str(pred_paths["reverse"]),
            str(pred_paths["shuffle"]),
            str(pred_paths["repeat_first"]),
            str(pred_paths["repeat_mid"]),
            str(pred_paths["repeat_last"]),
            str(pred_paths["single_mid"]),
            "--records",
            str(fx["records_path"]),
            "--output",
            str(cmp_dir_preds),
        ]
    )
    assert rc2 == 0
    cmp_json_preds = json.loads((cmp_dir_preds / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_json == cmp_json_preds

    # Verify strict width-band separation (NO pooled cross-band keys)
    assert cmp_json["pooling_policy"] == "strict_per_width_band_no_cross_band_pooling"
    assert "overall" not in cmp_json
    assert "pooled" not in cmp_json
    by_mode = {c["probe_mode"]: c for c in cmp_json["comparisons"]}
    assert set(by_mode) == {"reverse", "shuffle", "repeat_first", "repeat_mid", "repeat_last", "single_mid"}
    assert by_mode["shuffle"]["probe_seed"] == 55
    assert by_mode["single_mid"]["num_frames"] == 1

    # Check w_gt_400 on reverse (4 true 发生断裂 clips, 4 sources):
    # original acc = 4/4 = 1.0, reverse acc = 1/4 = 0.25 -> delta = -0.75
    # uncertain_rate: original = 0/4 = 0.0, reverse = 1/4 = 0.25 -> delta = +0.25
    # flip_rate = 3/4 = 0.75
    rev_gt = by_mode["reverse"]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert rev_gt["clips"] == 4 and rev_gt["sources"] == 4
    assert rev_gt["ratio_reportable"] is True and rev_gt["low_source_count_warning"] is False
    fs_gt = rev_gt["fields"]["断裂状态"]
    assert fs_gt["accuracy"]["original"]["value"] == pytest.approx(1.0)
    assert fs_gt["accuracy"]["perturbed"]["value"] == pytest.approx(0.25)
    assert fs_gt["accuracy"]["delta"] == pytest.approx(-0.75)
    assert fs_gt["uncertain_rate"]["original"]["value"] == pytest.approx(0.0)
    assert fs_gt["uncertain_rate"]["perturbed"]["value"] == pytest.approx(0.25)
    assert fs_gt["uncertain_rate"]["delta"] == pytest.approx(0.25)
    assert fs_gt["flip_rate"]["numerator"] == 3 and fs_gt["flip_rate"]["denominator"] == 4
    assert fs_gt["flip_rate"]["value"] == pytest.approx(0.75)

    # Check temporal directional diagnostic on w_gt_400 reverse:
    diag_rev_gt = rev_gt["temporal_directional_diagnostic"]
    fb = diag_rev_gt["true_fracturing"]["from_baseline_fracturing"]
    assert fb["stayed_fracturing"]["numerator"] == 1
    assert fb["to_unfractured"]["numerator"] == 1
    assert fb["to_fractured"]["numerator"] == 1
    assert fb["to_uncertain"]["numerator"] == 1
    assert fb["flipped_away_from_fracturing"]["value"] == pytest.approx(0.75)

    # Dynamic phenomena collapse on w_gt_400 reverse:
    # 伸长: 4 baseline yes -> 1 stayed yes, 2 yes->no, 1 yes->uncertain
    elong_diag = diag_rev_gt["dynamic_phenomena_collapse"]["断裂现象.伸长"]
    assert elong_diag["baseline_yes_clips"] == 4
    assert elong_diag["stayed_yes"]["numerator"] == 1
    assert elong_diag["yes_to_no"]["numerator"] == 2
    assert elong_diag["yes_to_uncertain"]["numerator"] == 1
    assert elong_diag["collapsed_away_from_yes"]["value"] == pytest.approx(0.75)

    # Check w_le_200 on reverse: 0 flips (completely unaffected -> confirms bands are NOT pooled!)
    rev_le = by_mode["reverse"]["by_source_type"]["real"]["by_band"]["w_le_200"]
    assert rev_le["clips"] == 4 and rev_le["sources"] == 4
    assert rev_le["fields"]["断裂状态"]["accuracy"]["delta"] == pytest.approx(0.0)
    assert rev_le["fields"]["断裂状态"]["flip_rate"]["value"] == pytest.approx(0.0)

    # Check w_200_400 on reverse: 2 of 4 flipped (both true 发生断裂 -> 未断裂)
    rev_mid = by_mode["reverse"]["by_source_type"]["real"]["by_band"]["w_200_400"]
    assert rev_mid["fields"]["断裂状态"]["flip_rate"]["value"] == pytest.approx(0.5)
    assert rev_mid["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_unfractured"]["numerator"] == 2
    assert rev_mid["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_unfractured"]["denominator"] == 3

    # Check repeat_first collapse on w_gt_400: 100% of true 发生断裂 collapse to 未断裂
    rf_gt = by_mode["repeat_first"]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    rf_tf = rf_gt["temporal_directional_diagnostic"]["true_fracturing"]
    assert rf_tf["from_baseline_fracturing"]["to_unfractured"]["value"] == pytest.approx(1.0)
    assert rf_tf["all_true_fracturing_perturbed_collapse"]["not_fracturing"]["value"] == pytest.approx(1.0)
    assert rf_gt["temporal_directional_diagnostic"]["band_prediction_collapse"]["perturbed_majority_class"]["label"] == "未断裂"
    assert rf_gt["temporal_directional_diagnostic"]["band_prediction_collapse"]["perturbed_majority_class"]["share"]["value"] == pytest.approx(1.0)

    # Check repeat_last collapse on w_gt_400: 100% of true 发生断裂 collapse to 已断裂
    rl_gt = by_mode["repeat_last"]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert rl_gt["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_fractured"]["value"] == pytest.approx(1.0)

    # Check repeat_mid collapse on w_gt_400: 100% of true 发生断裂 collapse to 无法判断
    rm_gt = by_mode["repeat_mid"]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert rm_gt["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_uncertain"]["value"] == pytest.approx(1.0)

    # Check shuffle on w_gt_400: 2 of 4 flipped to 未断裂
    sh_gt = by_mode["shuffle"]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert sh_gt["fields"]["断裂状态"]["flip_rate"]["value"] == pytest.approx(0.5)
    assert sh_gt["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_unfractured"]["value"] == pytest.approx(0.5)

    # Check single_mid collapse on w_gt_400: 100% collapse to 无法判断
    sm_gt = by_mode["single_mid"]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert sm_gt["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_uncertain"]["value"] == pytest.approx(1.0)
    assert sm_gt["fields"]["断裂状态"]["uncertain_rate"]["delta"] == pytest.approx(1.0)

    # Markdown report contains all three width bands separately and dynamic phenomena collapse
    for band in tp.WIDTH_BANDS:
        assert f"#### 画幅档：`{band}`" in report_md
    assert "严禁跨档合并" in report_md
    assert "**动态现象坍缩" in report_md
    for dyn_field in tp.DYNAMIC_PHENOMENA_FIELDS:
        assert f"`{dyn_field}`" in report_md


def test_fake_backend_cli_end_to_end_and_low_source_count_suppression(tmp_path: Path):
    """CLI plan -> run (FakeBackend) -> compare with <3 sources per band triggers eval-subset.md §3 guard."""
    specs = [
        {"candidate_id": "video_9401_f01", "source_id": "video_9401", "width": 150},
        {"candidate_id": "video_9402_f01", "source_id": "video_9402", "width": 180},
        {"candidate_id": "video_9403_f01", "source_id": "video_9403", "width": 500},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)

    plan_path = tmp_path / "plan.json"
    assert (
        tp.main(
            [
                "plan",
                "--manifest",
                str(fx["manifest_path"]),
                "--input-config",
                str(fx["records_path"]),
                "--mode",
                "original",
                "reverse",
                "--verify-frames",
                "--output",
                str(plan_path),
            ]
        )
        == 0
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["band_counts"]["w_le_200"] == {"clips": 2, "sources": 2}
    assert plan["band_counts"]["w_200_400"] == {"clips": 0, "sources": 0}
    assert plan["band_counts"]["w_gt_400"] == {"clips": 1, "sources": 1}

    orig_preds = tmp_path / "fake_orig.jsonl"
    rev_preds = tmp_path / "fake_rev.jsonl"
    assert (
        tp.main(
            [
                "run",
                "--manifest",
                str(fx["manifest_path"]),
                "--input-config",
                str(fx["records_path"]),
                "--mode",
                "original",
                "--run-id",
                "fake_orig",
                "--model-id",
                "fake",
                "--prompt-file",
                str(fx["prompt_path"]),
                "--backend",
                "fake",
                "--output",
                str(orig_preds),
            ]
        )
        == 0
    )
    assert (
        tp.main(
            [
                "run",
                "--manifest",
                str(fx["manifest_path"]),
                "--input-config",
                str(fx["records_path"]),
                "--mode",
                "reverse",
                "--run-id",
                "fake_rev",
                "--model-id",
                "fake",
                "--prompt-file",
                str(fx["prompt_path"]),
                "--backend",
                "fake",
                "--output",
                str(rev_preds),
            ]
        )
        == 0
    )
    assert (tmp_path / "fake_rev.jsonl.meta.json").is_file()

    cmp_dir = tmp_path / "fake_cmp"
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(orig_preds),
                "--perturbed-predictions",
                str(rev_preds),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(cmp_dir),
            ]
        )
        == 0
    )
    cmp_data = json.loads((cmp_dir / "comparison.json").read_text(encoding="utf-8"))
    report_md = (cmp_dir / "report.md").read_text(encoding="utf-8")
    assert cmp_data["baseline"]["max_pixels"] is None
    assert cmp_data["baseline"]["max_pixels_scope"] == tp.FAKE_MAX_PIXELS_SCOPE
    assert cmp_data["baseline"]["max_pixels_verified"] is True
    assert cmp_data["comparisons"][0]["max_pixels"] is None
    assert cmp_data["comparisons"][0]["max_pixels_scope"] == tp.FAKE_MAX_PIXELS_SCOPE

    b_le = cmp_data["comparisons"][0]["by_source_type"]["real"]["by_band"]["w_le_200"]
    assert b_le["sources"] == 2
    assert b_le["low_source_count_warning"] is True
    assert b_le["ratio_reportable"] is False
    assert len(b_le["cases"]) == 2
    assert b_le["strict_format_valid"]["original"]["value"] is None
    assert b_le["strict_format_valid"]["original"]["denominator"] == 2
    assert b_le["strict_format_valid"]["delta"] is None
    assert b_le["fields"]["断裂状态"]["accuracy"]["original"]["value"] is None
    assert b_le["fields"]["断裂状态"]["flip_rate"]["value"] is None
    assert "仅报计数与个案" in report_md
    assert "低来源数个案明细" in report_md
    assert "**动态现象坍缩" in report_md
    assert "`断裂现象.伸长`" in report_md
    assert "来源数 < 3，仅报计数" in report_md


def test_compare_accepts_official_run_a_baseline_and_refuses_non_original_baseline(tmp_path: Path):
    specs = [
        {"candidate_id": "video_9501_f01", "source_id": "video_9501", "width": 500},
        {"candidate_id": "video_9502_f01", "source_id": "video_9502", "width": 500},
        {"candidate_id": "video_9503_f01", "source_id": "video_9503", "width": 500},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)
    raw_flip = json.dumps(_make_labels(state="未断裂"), ensure_ascii=False)

    # Unprefixed official Run A predictions as baseline
    official_base = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "run_official_a",
            "model_id": "qwen3-vl",
            "prompt_id": "p1",
            "input_id": r["input_id"],  # unprefixed official Run A input_id
            "request_id": f"run_official_a/{r['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
        }
        for r in fx["records"]
    ]
    rev_preds = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "run_probe_rev",
            "model_id": "qwen3-vl",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(r["input_id"], mode="reverse"),
            "request_id": f"run_probe_rev/{r['candidate_id']}",
            "raw_output": raw_flip,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "reverse",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        }
        for r in fx["records"]
    ]
    official_base_meta = {
        "run_id": "run_official_a",
        "model_id": "qwen3-vl",
        "prompt_id": "p1",
        "run_status": "completed",
        "decode_config": {"temperature": 0, "max_tokens": 512, "top_p": None, "seed": None},
        "backend_identity": {
            "backend": "http",
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
        },
    }

    cmp_ok = tp.compare_predictions(
        fx["manifest"],
        fx["reviews"],
        official_base,
        [(None, rev_preds)],
        records=fx["records"],
        baseline_meta=official_base_meta,
    )
    assert cmp_ok["baseline"]["input_id_style"] == "official_or_unprefixed"
    assert cmp_ok["baseline"]["probe_mode"] == "original"
    assert cmp_ok["baseline"]["max_pixels"] == 65536
    assert cmp_ok["baseline"]["max_pixels_verified"] is True
    assert cmp_ok["comparisons"][0]["max_pixels"] == 65536
    gt = cmp_ok["comparisons"][0]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert gt["fields"]["断裂状态"]["flip_rate"]["value"] == pytest.approx(1.0)

    # Passing reverse predictions as baseline must fail closed!
    with pytest.raises(InputError, match="baseline result must be 'original'"):
        tp.compare_predictions(
            fx["manifest"],
            fx["reviews"],
            rev_preds,
            [(None, rev_preds)],
            records=fx["records"],
        )


def test_compare_handles_non_valid_requests_and_cross_model_and_mode_mismatch_guards(tmp_path: Path):
    specs = [
        {"candidate_id": "video_9601_f01", "source_id": "video_9601", "width": 500},
        {"candidate_id": "video_9602_f01", "source_id": "video_9602", "width": 500},
        {"candidate_id": "video_9603_f01", "source_id": "video_9603", "width": 500},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)
    raw_flip = json.dumps(_make_labels(state="未断裂"), ensure_ascii=False)

    base_preds = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "r_orig",
            "model_id": "model-a",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(r["input_id"], mode="original"),
            "request_id": f"r_orig/{r['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "original",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        }
        for r in fx["records"]
    ]
    pert_preds = [
        {
            "candidate_id": fx["records"][0]["candidate_id"],
            "clip_sha256": fx["records"][0]["clip_sha256"],
            "run_id": "r_rev",
            "model_id": "model-a",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(fx["records"][0]["input_id"], mode="reverse"),
            "request_id": f"r_rev/{fx['records'][0]['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "reverse",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        },
        {
            "candidate_id": fx["records"][1]["candidate_id"],
            "clip_sha256": fx["records"][1]["clip_sha256"],
            "run_id": "r_rev",
            "model_id": "model-a",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(fx["records"][1]["input_id"], mode="reverse"),
            "request_id": f"r_rev/{fx['records'][1]['candidate_id']}",
            "raw_output": raw_flip,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "reverse",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        },
        {
            "candidate_id": fx["records"][2]["candidate_id"],
            "clip_sha256": fx["records"][2]["clip_sha256"],
            "run_id": "r_rev",
            "model_id": "model-a",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(fx["records"][2]["input_id"], mode="reverse"),
            "request_id": f"r_rev/{fx['records'][2]['candidate_id']}",
            "raw_output": None,
            "status": "timeout",
            "input_review_id": None,
            "probe_mode": "reverse",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        },
    ]

    res = tp.compare_predictions(
        fx["manifest"],
        fx["reviews"],
        base_preds,
        [(None, pert_preds)],
        records=fx["records"],
    )
    gt = res["comparisons"][0]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert gt["perturbed_request_status_counts"]["timeout"] == 1
    fs = gt["fields"]["断裂状态"]
    assert fs["valid_both_clips"] == 2
    assert fs["non_valid_pair_clips"] == 1
    assert fs["flip_rate"]["numerator"] == 1 and fs["flip_rate"]["denominator"] == 2
    assert fs["flip_rate_including_non_valid"]["numerator"] == 2 and fs["flip_rate_including_non_valid"]["denominator"] == 3
    fb = gt["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]
    assert fb["to_non_valid"]["numerator"] == 1 and fb["to_non_valid"]["denominator"] == 3

    # Markdown directional diagnostic renders to_non_valid alongside valid destinations so sums reconcile.
    md = tp.render_comparison_markdown(res)
    assert "非合法输出 1/3 (0.3333)；脱离 `发生断裂` 合计 2/3 (0.6667)" in md
    assert "/ 非合法输出 1/3 (0.3333)）" in md
    assert "max_pixels=65536" in md

    # Explicit mode contradicting tagged predictions fails closed.
    with pytest.raises(InputError, match="contradicts"):
        tp.compare_predictions(
            fx["manifest"],
            fx["reviews"],
            base_preds,
            [("shuffle", pert_preds)],
            records=fx["records"],
        )

    # Cross-model comparison fails closed by default.
    other_model_preds = [dict(p, model_id="model-b") for p in pert_preds]
    with pytest.raises(InputError, match="model_id"):
        tp.compare_predictions(
            fx["manifest"],
            fx["reviews"],
            base_preds,
            [(None, other_model_preds)],
            records=fx["records"],
        )
    # Allowed when allow_cross_model=True.
    res_cross = tp.compare_predictions(
        fx["manifest"],
        fx["reviews"],
        base_preds,
        [(None, other_model_preds)],
        records=fx["records"],
        allow_cross_model=True,
    )
    assert res_cross["comparisons"][0]["model_id"] == "model-b"


def test_compare_refuses_run_b_no_image_duplicate_cids_and_truth_mismatch(tmp_path: Path):
    specs = [
        {"candidate_id": "video_9701_f01", "source_id": "video_9701", "width": 500},
        {"candidate_id": "video_9702_f01", "source_id": "video_9702", "width": 500},
        {"candidate_id": "video_9703_f01", "source_id": "video_9703", "width": 500},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)

    orig_preds = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "r_orig",
            "model_id": "qwen3-vl",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(r["input_id"], mode="original"),
            "request_id": f"r_orig/{r['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "original",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        }
        for r in fx["records"]
    ]
    rev_preds = [
        {
            **p,
            "run_id": "r_rev",
            "input_id": tp.probe_input_id(r["input_id"], mode="reverse"),
            "request_id": f"r_rev/{r['candidate_id']}",
            "probe_mode": "reverse",
        }
        for p, r in zip(orig_preds, fx["records"])
    ]
    run_b_preds = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "r_runb",
            "model_id": "qwen3-vl",
            "prompt_id": "p1",
            "input_id": f"no_image:{r['input_id']}",
            "request_id": f"r_runb/{r['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
        }
        for r in fx["records"]
    ]

    orig_scored = score._score_impl(fx["manifest"], fx["reviews"], orig_preds)
    rev_scored = score._score_impl(fx["manifest"], fx["reviews"], rev_preds)
    run_b_scored = score._score_impl(fx["manifest"], fx["reviews"], run_b_preds)

    # (1) Run B (no_image:) refused as baseline and as explicitly labeled perturbed result.
    with pytest.raises(InputError, match="no_image"):
        tp.compare_scored_results(run_b_scored, [(None, rev_scored)], records=fx["records"])
    with pytest.raises(InputError, match="no_image"):
        tp.compare_scored_results(orig_scored, [("reverse", run_b_scored)], records=fx["records"])
    with pytest.raises(InputError, match="no_image"):
        tp.compare_predictions(fx["manifest"], fx["reviews"], run_b_preds, [(None, rev_preds)], records=fx["records"])

    # Also refused when prediction carries no_image=True flag even without prefix.
    flag_scored = json.loads(json.dumps(orig_scored))
    flag_scored["samples"][0]["prediction"]["no_image"] = True
    with pytest.raises(InputError, match="no_image"):
        tp.compare_scored_results(flag_scored, [(None, rev_scored)], records=fx["records"])

    # (2) Duplicate candidate_id rows in results.json refused (baseline and perturbed).
    dup_base = json.loads(json.dumps(orig_scored))
    dup_base["samples"].append(json.loads(json.dumps(dup_base["samples"][0])))
    with pytest.raises(InputError, match="duplicate candidate_id"):
        tp.compare_scored_results(dup_base, [(None, rev_scored)], records=fx["records"])

    dup_pert = json.loads(json.dumps(rev_scored))
    dup_pert["samples"].append(json.loads(json.dumps(dup_pert["samples"][0])))
    with pytest.raises(InputError, match="duplicate candidate_id"):
        tp.compare_scored_results(orig_scored, [(None, dup_pert)], records=fx["records"])

    # (3) Mismatched review_id / review_status / truth between baseline and perturbed refused.
    diff_rev_id = json.loads(json.dumps(rev_scored))
    diff_rev_id["samples"][0]["sample"]["review_id"] = "rev_other_999"
    with pytest.raises(InputError, match="review_id/review_status/truth disagrees"):
        tp.compare_scored_results(orig_scored, [(None, diff_rev_id)], records=fx["records"])

    diff_truth = json.loads(json.dumps(rev_scored))
    diff_truth["samples"][0]["truth"]["断裂状态"]["value"] = "未断裂"
    with pytest.raises(InputError, match="review_id/review_status/truth disagrees"):
        tp.compare_scored_results(orig_scored, [(None, diff_truth)], records=fx["records"])

    diff_status = json.loads(json.dumps(rev_scored))
    diff_status["samples"][0]["review_status"] = "draft"
    with pytest.raises(InputError, match="review_id/review_status/truth disagrees"):
        tp.compare_scored_results(orig_scored, [(None, diff_status)], records=fx["records"])


def test_malformed_manifest_rows_fail_closed(tmp_path: Path):
    fx = _build_fixture(
        tmp_path,
        [{"candidate_id": "video_9801_f01", "source_id": "video_9801", "width": 320}],
    )
    bad_non_dict = {"manifest_version": "bad/1", "samples": ["not-a-dict", fx["manifest"]["samples"][0]]}
    with pytest.raises(InputError, match="must be object"):
        tp.build_probe_plan(fx["records"], bad_non_dict, modes=["reverse"])

    bad_missing_cid = {"manifest_version": "bad/1", "samples": [{"source_id": "video_9801"}, fx["manifest"]["samples"][0]]}
    with pytest.raises(InputError, match="missing candidate_id"):
        tp.build_probe_plan(fx["records"], bad_missing_cid, modes=["reverse"])


def _assert_band_ratios_and_deltas_suppressed(band_obj: dict[str, Any]) -> None:
    """Recursively verify zero numeric ratios/deltas exist anywhere in a non-reportable band."""
    ratio_nodes = 0
    delta_keys = 0

    def _walk(node: Any, path: str) -> None:
        nonlocal ratio_nodes, delta_keys
        if isinstance(node, float):
            raise AssertionError(f"unexpected float {node!r} at {path} when ratio_reportable=False")
        if isinstance(node, dict):
            if "numerator" in node and "denominator" in node:
                ratio_nodes += 1
                assert isinstance(node["numerator"], int) and not isinstance(node["numerator"], bool), path
                assert isinstance(node["denominator"], int) and not isinstance(node["denominator"], bool), path
                assert node["value"] is None, f"{path}.value should be None, got {node['value']!r}"
                assert isinstance(node.get("reason"), str) and node["reason"].strip(), f"{path}.reason missing"
            for key, val in node.items():
                child_path = f"{path}.{key}"
                if key == "delta" or key.endswith("_delta"):
                    delta_keys += 1
                    assert val is None, f"{child_path} should be None, got {val!r}"
                _walk(val, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(band_obj, "band")
    assert ratio_nodes >= 100
    assert delta_keys >= 30


def test_compare_refuses_mismatched_base_input_ids_between_runs_and_records(tmp_path: Path):
    """Regression test for PRRT_kwDOV_Kcts692-nD: fail closed on mismatched unwrapped base input_id."""
    specs = [
        {"candidate_id": "video_9901_f01", "source_id": "video_9901", "width": 500},
        {"candidate_id": "video_9902_f01", "source_id": "video_9902", "width": 500},
        {"candidate_id": "video_9903_f01", "source_id": "video_9903", "width": 500},
    ]
    fx_8 = _build_fixture(tmp_path / "run_8f", specs, num_frames=8)
    # Build matching 16-frame records sharing the exact same manifest_sha256 and clip_sha256
    # (same clips, different frame sampling -> different base input_id).
    records_16: list[dict[str, Any]] = []
    for rec8 in fx_8["records"]:
        cid = rec8["candidate_id"]
        indices_16 = sample_frame_indices(240, 16)
        frames_16 = []
        for order, clip_idx in enumerate(indices_16):
            payload = PNG_HEADER + f"CID={cid}|16F|ORDER={order}|CLIP_IDX={clip_idx}".encode("ascii")
            frames_16.append(
                {
                    **rec8["frames"][0],
                    "display_order": order,
                    "decode_order": order,
                    "clip_frame_index": clip_idx,
                    "roi_frame_index": 500 + clip_idx,
                    "original_source_frame_index": 500 + clip_idx,
                    "image": f"frame_{order + 1:03d}.png",
                    "pts_seconds": round(clip_idx / 30.0, 4),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "frame_index_mapping": {
                        **rec8["frames"][0]["frame_index_mapping"],
                        "clip_to_model_input": {
                            **rec8["frames"][0]["frame_index_mapping"]["clip_to_model_input"],
                            "target_frame_count": 16,
                        },
                    },
                }
            )
        rec16 = {
            **rec8,
            "sampling": {**rec8["sampling"], "target_frame_count": 16},
            "frames": frames_16,
        }
        rec16["input_id"] = compute_record_input_id(rec16)
        assert rec16["input_id"] != rec8["input_id"]
        records_16.append(rec16)

    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)
    raw_flip = json.dumps(_make_labels(state="未断裂"), ensure_ascii=False)

    def _make_preds(records_list: list[dict[str, Any]], *, mode: str | None, run_id: str, raw: str) -> list[dict[str, Any]]:
        out = []
        for r in records_list:
            iid = r["input_id"] if mode is None else tp.probe_input_id(r["input_id"], mode=mode)
            row: dict[str, Any] = {
                "candidate_id": r["candidate_id"],
                "clip_sha256": r["clip_sha256"],
                "run_id": run_id,
                "model_id": "qwen3-vl",
                "prompt_id": "p1",
                "input_id": iid,
                "request_id": f"{run_id}/{r['candidate_id']}",
                "raw_output": raw,
                "status": "success",
                "input_review_id": None,
                "max_pixels": 65536,
                "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
                "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
            }
            if mode is not None:
                row["probe_mode"] = mode
                row["probe_seed"] = None
                row["num_frames"] = 1 if mode == "single_mid" else r["sampling"]["target_frame_count"]
            out.append(row)
        return out

    base_8f_official = _make_preds(fx_8["records"], mode=None, run_id="r_base_8f", raw=raw_ok)
    base_8f_probe = _make_preds(fx_8["records"], mode="original", run_id="r_orig_8f", raw=raw_ok)
    rev_8f = _make_preds(fx_8["records"], mode="reverse", run_id="r_rev_8f", raw=raw_flip)
    single_mid_8f = _make_preds(fx_8["records"], mode="single_mid", run_id="r_sm_8f", raw=raw_flip)
    base_16f_probe = _make_preds(records_16, mode="original", run_id="r_orig_16f", raw=raw_ok)
    rev_16f = _make_preds(records_16, mode="reverse", run_id="r_rev_16f", raw=raw_flip)

    width_map = {r["candidate_id"]: (500, "w_gt_400") for r in fx_8["records"]}

    # Positive control: matching 8f official Run A + 8f reverse + 8f single_mid (num_frames=1) succeeds.
    ok_cmp = tp.compare_predictions(
        fx_8["manifest"],
        fx_8["reviews"],
        base_8f_official,
        [(None, rev_8f), (None, single_mid_8f)],
        records=fx_8["records"],
    )
    assert len(ok_cmp["comparisons"]) == 2

    # (1) 8f baseline vs 16f reverse fails closed WITH and WITHOUT --records (compare_predictions & compare_scored_results).
    with pytest.raises(InputError, match="base input_id disagrees with baseline"):
        tp.compare_predictions(
            fx_8["manifest"],
            fx_8["reviews"],
            base_8f_probe,
            [(None, rev_16f)],
            width_map=width_map,
        )
    with pytest.raises(InputError, match="base input_id disagrees with baseline"):
        tp.compare_predictions(
            fx_8["manifest"],
            fx_8["reviews"],
            base_8f_official,
            [(None, rev_16f)],
            records=fx_8["records"],
        )

    scored_base_8f = score._score_impl(fx_8["manifest"], fx_8["reviews"], base_8f_probe)
    scored_rev_16f = score._score_impl(fx_8["manifest"], fx_8["reviews"], rev_16f)
    with pytest.raises(InputError, match="base input_id disagrees with baseline"):
        tp.compare_scored_results(scored_base_8f, [(None, scored_rev_16f)], width_map=width_map)

    # (2) Both baseline and perturbed are 16f (matching each other), but --records is 8f -> fails closed!
    with pytest.raises(InputError, match="base input_id disagrees with supplied records"):
        tp.compare_predictions(
            fx_8["manifest"],
            fx_8["reviews"],
            base_16f_probe,
            [(None, rev_16f)],
            records=fx_8["records"],
        )

    # (3) Baseline has one unprocessed clip while perturbed has mismatched 16f input_id -> caught by --records!
    partial_base_8f = base_8f_probe[:-1]
    partial_rev_mixed = rev_8f[:-1] + [{**rev_16f[-1], "run_id": "r_rev_8f", "request_id": f"r_rev_8f/{rev_16f[-1]['candidate_id']}"}]
    with pytest.raises(InputError, match="base input_id disagrees with supplied records"):
        tp.compare_predictions(
            fx_8["manifest"],
            fx_8["reviews"],
            partial_base_8f,
            [(None, partial_rev_mixed)],
            records=fx_8["records"],
        )

    # (4) Modality/prefix mismatch (e.g. video:8f:... vs input@sha256:...) fails closed.
    video_8f_base = [
        {**p, "input_id": f"video:8f:{p['candidate_id']}"} for p in base_8f_official
    ]
    with pytest.raises(InputError, match="base input_id disagrees with baseline"):
        tp.compare_predictions(
            fx_8["manifest"],
            fx_8["reviews"],
            video_8f_base,
            [(None, rev_8f)],
            width_map=width_map,
        )

    # (5) Smuggled / malformed temporal_probe input_ids fail closed.
    with pytest.raises(InputError, match="malformed temporal_probe input_id"):
        tp.parse_probe_input_id("temporal_probe:broken")
    with pytest.raises(InputError, match="wraps forbidden base_input_id"):
        tp.parse_probe_input_id("temporal_probe:reverse:none:no_image:abc")
    with pytest.raises(InputError, match="wraps forbidden base_input_id"):
        tp.parse_probe_input_id("temporal_probe:reverse:none:temporal_probe:original:none:abc")


def test_compare_json_suppresses_ratios_and_deltas_below_min_sources_and_keeps_above(tmp_path: Path):
    """Regression test for PRRT_kwDOV_Kcts692-nI: JSON suppresses all ratios/deltas when sources < 3."""
    specs = [
        # w_le_200: 1 clip, 1 source (< 3) -> MUST suppress ratios & deltas in JSON!
        {"candidate_id": "video_9951_f01", "source_id": "video_9951", "width": 160, "labels": _make_labels(state="发生断裂")},
        # w_200_400: 0 clips, 0 sources -> MUST suppress ratios & deltas in JSON!
        # w_gt_400: 3 clips, 3 sources (>= 3) -> MUST report numeric ratios & deltas in JSON!
        {"candidate_id": "video_9961_f01", "source_id": "video_9961", "width": 480, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9962_f01", "source_id": "video_9962", "width": 520, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9963_f01", "source_id": "video_9963", "width": 640, "labels": _make_labels(state="发生断裂")},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂", elongation="是", necking="是"), ensure_ascii=False)
    raw_flip = json.dumps(_make_labels(state="未断裂", elongation="否", necking="无法判断"), ensure_ascii=False)

    orig_preds = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "r_orig",
            "model_id": "qwen3-vl",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(r["input_id"], mode="original"),
            "request_id": f"r_orig/{r['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "original",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        }
        for r in fx["records"]
    ]
    rev_preds = [
        {
            **p,
            "run_id": "r_rev",
            "input_id": tp.probe_input_id(r["input_id"], mode="reverse"),
            "request_id": f"r_rev/{r['candidate_id']}",
            "raw_output": raw_ok if idx == 0 else raw_flip,
            "probe_mode": "reverse",
        }
        for idx, (p, r) in enumerate(zip(orig_preds, fx["records"]))
    ]

    orig_path = tmp_path / "orig.jsonl"
    rev_path = tmp_path / "rev.jsonl"
    orig_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in orig_preds) + "\n", encoding="utf-8")
    rev_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rev_preds) + "\n", encoding="utf-8")

    cmp_dir = tmp_path / "cmp_out"
    rc = tp.main(
        [
            "compare",
            "--manifest",
            str(fx["manifest_path"]),
            "--reviews",
            str(fx["reviews_path"]),
            "--baseline-predictions",
            str(orig_path),
            "--perturbed-predictions",
            str(rev_path),
            "--records",
            str(fx["records_path"]),
            "--output",
            str(cmp_dir),
        ]
    )
    assert rc == 0
    cmp_json = json.loads((cmp_dir / "comparison.json").read_text(encoding="utf-8"))
    by_band = cmp_json["comparisons"][0]["by_source_type"]["real"]["by_band"]

    # (1) 1-source band (w_le_200): ZERO numeric ratios or deltas in JSON; all counts & cases preserved!
    b_low = by_band["w_le_200"]
    assert b_low["clips"] == 1
    assert b_low["sources"] == 1
    assert b_low["low_source_count_warning"] is True
    assert b_low["ratio_reportable"] is False
    _assert_band_ratios_and_deltas_suppressed(b_low)

    # Counts & cases are intact for the 1-source band
    assert b_low["strict_format_valid"]["original"]["numerator"] == 1
    assert b_low["strict_format_valid"]["original"]["denominator"] == 1
    assert b_low["fields"]["断裂状态"]["accuracy"]["original"]["numerator"] == 1
    assert b_low["fields"]["断裂状态"]["accuracy"]["original"]["denominator"] == 1
    assert b_low["fields"]["断裂状态"]["flip_rate"]["numerator"] == 0
    assert b_low["fields"]["断裂状态"]["flip_rate"]["denominator"] == 1
    assert b_low["fields"]["断裂状态"]["transition_counts"] == {"发生断裂 -> 发生断裂": 1}
    assert b_low["temporal_directional_diagnostic"]["true_fracturing"]["total_clips"] == 1
    assert b_low["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["stayed_fracturing"]["numerator"] == 1
    assert b_low["temporal_directional_diagnostic"]["band_prediction_collapse"]["original_majority_class"]["label"] == "发生断裂"
    assert b_low["temporal_directional_diagnostic"]["band_prediction_collapse"]["original_majority_class"]["share"]["numerator"] == 1
    assert b_low["temporal_directional_diagnostic"]["dynamic_phenomena_collapse"]["断裂现象.伸长"]["baseline_yes_clips"] == 1
    assert b_low["temporal_directional_diagnostic"]["dynamic_phenomena_collapse"]["断裂现象.伸长"]["stayed_yes"]["numerator"] == 1
    assert len(b_low["cases"]) == 1
    assert b_low["cases"][0]["candidate_id"] == "video_9951_f01"

    # (2) 0-clip band (w_200_400): ZERO numeric ratios or deltas in JSON.
    b_zero = by_band["w_200_400"]
    assert b_zero["clips"] == 0
    assert b_zero["sources"] == 0
    assert b_zero["ratio_reportable"] is False
    _assert_band_ratios_and_deltas_suppressed(b_zero)

    # (3) 3-source band (w_gt_400): numeric ratios & deltas ARE present in JSON!
    b_ok = by_band["w_gt_400"]
    assert b_ok["clips"] == 3
    assert b_ok["sources"] == 3
    assert b_ok["low_source_count_warning"] is False
    assert b_ok["ratio_reportable"] is True
    assert b_ok["cases"] == []
    assert b_ok["strict_format_valid"]["original"]["value"] == pytest.approx(1.0)
    assert b_ok["strict_format_valid"]["delta"] == pytest.approx(0.0)
    assert b_ok["fields"]["断裂状态"]["accuracy"]["original"]["value"] == pytest.approx(1.0)
    assert b_ok["fields"]["断裂状态"]["accuracy"]["perturbed"]["value"] == pytest.approx(0.0)
    assert b_ok["fields"]["断裂状态"]["accuracy"]["delta"] == pytest.approx(-1.0)
    assert b_ok["fields"]["断裂状态"]["flip_rate"]["value"] == pytest.approx(1.0)
    assert b_ok["temporal_directional_diagnostic"]["true_fracturing"]["from_baseline_fracturing"]["to_unfractured"]["value"] == pytest.approx(1.0)
    assert b_ok["temporal_directional_diagnostic"]["band_prediction_collapse"]["predicted_fracturing_delta"] == pytest.approx(-1.0)
    assert b_ok["temporal_directional_diagnostic"]["band_prediction_collapse"]["perturbed_majority_class"]["share"]["value"] == pytest.approx(1.0)
    assert b_ok["temporal_directional_diagnostic"]["dynamic_phenomena_collapse"]["断裂现象.伸长"]["yes_to_no"]["value"] == pytest.approx(1.0)


def test_compare_verifies_max_pixels_binding_and_refuses_mismatch_or_unverified(tmp_path: Path):
    """Verify max_pixels binding across both compare paths per docs/eval/eval-subset.md §4."""
    specs = [
        {"candidate_id": "video_9971_f01", "source_id": "video_9971", "width": 480},
        {"candidate_id": "video_9972_f01", "source_id": "video_9972", "width": 520},
        {"candidate_id": "video_9973_f01", "source_id": "video_9973", "width": 640},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)
    raw_flip = json.dumps(_make_labels(state="未断裂"), ensure_ascii=False)
    prompt_id = "prompt@sha256:" + "5" * 64

    def _run_http_probe(mode: str, *, max_pixels: int | None, run_id: str, raw: str) -> tuple[Path, Path, Path]:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if max_pixels is not None:
                assert body["mm_processor_kwargs"] == {"max_pixels": max_pixels}
            else:
                assert "mm_processor_kwargs" not in body
            return httpx.Response(200, json={"choices": [{"message": {"content": raw}}]})

        backend = HttpBackend(
            endpoint="http://127.0.0.1:8000",
            model_id="qwen3-vl-8b-test",
            max_pixels=max_pixels,
            transport=httpx.MockTransport(_handler),
        )
        preds_path = tmp_path / f"{run_id}.jsonl"
        meta_path = tmp_path / f"{run_id}.jsonl.meta.json"
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=backend,
            mode=mode,
            run_id=run_id,
            prompt_id=prompt_id,
            prompt_text=fx["prompt_text"],
            model_id="qwen3-vl-8b-test",
            frames_dir=fx["frames_dir"],
            output_path=preds_path,
            meta_output_path=meta_path,
        )
        backend.close()
        score_dir = tmp_path / f"score_{run_id}"
        assert (
            score.main(
                [
                    "--manifest",
                    str(fx["manifest_path"]),
                    "--reviews",
                    str(fx["reviews_path"]),
                    "--predictions",
                    str(preds_path),
                    "--output",
                    str(score_dir),
                ]
            )
            == 0
        )
        return preds_path, meta_path, score_dir / "results.json"

    orig_65k_p, orig_65k_m, orig_65k_r = _run_http_probe("original", max_pixels=65536, run_id="orig_65k", raw=raw_ok)
    rev_65k_p, rev_65k_m, rev_65k_r = _run_http_probe("reverse", max_pixels=65536, run_id="rev_65k", raw=raw_flip)
    rev_262k_p, rev_262k_m, rev_262k_r = _run_http_probe("reverse", max_pixels=262144, run_id="rev_262k", raw=raw_flip)
    rev_unset_p, _rev_unset_m, rev_unset_r = _run_http_probe("reverse", max_pixels=None, run_id="rev_unset", raw=raw_flip)

    # (1) Matching max_pixels=65536 passes via BOTH results.json and predictions.jsonl CLI paths!
    out_ok_res = tmp_path / "cmp_65k_res"
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(orig_65k_r),
                "--perturbed-results",
                str(rev_65k_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(out_ok_res),
            ]
        )
        == 0
    )
    out_ok_preds = tmp_path / "cmp_65k_preds"
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(orig_65k_p),
                "--perturbed-predictions",
                str(rev_65k_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(out_ok_preds),
            ]
        )
        == 0
    )
    cmp_res = json.loads((out_ok_res / "comparison.json").read_text(encoding="utf-8"))
    cmp_preds = json.loads((out_ok_preds / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_res == cmp_preds
    assert cmp_res["baseline"]["max_pixels"] == 65536
    assert cmp_res["baseline"]["max_pixels_verified"] is True
    assert cmp_res["comparisons"][0]["max_pixels"] == 65536
    assert "max_pixels=65536" in (out_ok_res / "report.md").read_text(encoding="utf-8")

    # (2) Mismatched max_pixels (65536 vs 262144, and 65536 vs None) FAILS CLOSED on both CLI paths, even with --allow-cross-model!
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(orig_65k_r),
                "--perturbed-results",
                str(rev_262k_r),
                "--records",
                str(fx["records_path"]),
                "--allow-cross-model",
                "--output",
                str(tmp_path / "cmp_mismatch_res"),
            ]
        )
        == 2
    )
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(orig_65k_p),
                "--perturbed-predictions",
                str(rev_262k_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_mismatch_preds"),
            ]
        )
        == 2
    )
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(orig_65k_r),
                "--perturbed-results",
                str(rev_unset_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_mismatch_unset"),
            ]
        )
        == 2
    )

    # (3) Official Run A predictions without per-prediction max_pixels rely on sidecar .meta.json:
    official_preds_path = tmp_path / "official_run_a.jsonl"
    official_rows = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "official_run_a",
            "model_id": "qwen3-vl-8b-test",
            "prompt_id": prompt_id,
            "input_id": r["input_id"],
            "request_id": f"official_run_a/{r['candidate_id']}",
            "raw_output": raw_ok,
            "status": "success",
            "input_review_id": None,
        }
        for r in fx["records"]
    ]
    official_preds_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in official_rows) + "\n",
        encoding="utf-8",
    )
    official_score_dir = tmp_path / "score_official_run_a"
    assert (
        score.main(
            [
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--predictions",
                str(official_preds_path),
                "--output",
                str(official_score_dir),
            ]
        )
        == 0
    )
    official_res_path = official_score_dir / "results.json"

    # Without sidecar .meta.json -> unverifiable max_pixels -> FAILS CLOSED!
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(official_res_path),
                "--perturbed-results",
                str(rev_65k_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_unverified"),
            ]
        )
        == 2
    )

    # Legacy HTTP sidecar WITHOUT explicit max_pixels_scope (e.g. from infer.run_inference()) MUST fail closed!
    official_meta_path = tmp_path / "official_run_a.jsonl.meta.json"
    official_meta_path.write_text(
        json.dumps(
            {
                "run_id": "official_run_a",
                "model_id": "qwen3-vl-8b-test",
                "prompt_id": prompt_id,
                "run_status": "completed",
                "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
                "backend_identity": {"backend": "http", "max_pixels": 65536},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    legacy_scope_out = tmp_path / "cmp_legacy_http_no_scope"
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(official_res_path),
                "--baseline-meta",
                str(official_meta_path),
                "--perturbed-results",
                str(rev_65k_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(legacy_scope_out),
            ]
        )
        == 2
    )
    assert not legacy_scope_out.exists()

    # Write attested sidecar official_run_a.jsonl.meta.json carrying explicit max_pixels_scope & decode_config
    official_meta_path.write_text(
        json.dumps(
            {
                "run_id": "official_run_a",
                "model_id": "qwen3-vl-8b-test",
                "prompt_id": prompt_id,
                "run_status": "completed",
                "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
                "backend_identity": {
                    "backend": "http",
                    "max_pixels": 65536,
                    "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # Auto-discovered sidecar on --baseline-predictions succeeds!
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(official_preds_path),
                "--perturbed-predictions",
                str(rev_65k_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_official_auto_ok"),
            ]
        )
        == 0
    )
    # Explicit --baseline-meta on --baseline-results succeeds!
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(official_res_path),
                "--baseline-meta",
                str(official_meta_path),
                "--perturbed-results",
                str(rev_65k_r),
                "--perturbed-meta",
                str(rev_65k_m),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_official_explicit_ok"),
            ]
        )
        == 0
    )
    # Explicit --baseline-meta from a DIFFERENT run (wrong run_id) is rejected!
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(official_res_path),
                "--baseline-meta",
                str(orig_65k_m),
                "--perturbed-results",
                str(rev_65k_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_forged_meta"),
            ]
        )
        == 2
    )
    # Official Run A (65536) vs perturbed (262144) via explicit meta is rejected!
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(official_res_path),
                "--baseline-meta",
                str(official_meta_path),
                "--perturbed-results",
                str(rev_262k_r),
                "--perturbed-meta",
                str(rev_262k_m),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(tmp_path / "cmp_official_mismatch"),
            ]
        )
        == 2
    )
    # Sidecar with run_status="interrupted" fails closed!
    interrupted_meta = {
        "run_id": "official_run_a",
        "model_id": "qwen3-vl-8b-test",
        "prompt_id": prompt_id,
        "run_status": "interrupted",
        "backend_identity": {"backend": "http", "max_pixels": 65536},
    }
    with pytest.raises(InputError, match="run_status"):
        tp.compare_scored_results(
            json.loads(official_res_path.read_text(encoding="utf-8")),
            [(None, json.loads(rev_65k_r.read_text(encoding="utf-8")))],
            records=fx["records"],
            baseline_meta=interrupted_meta,
        )

    # (4) PRRT_kwDOV_Kcts6952hj: TWO HTTP runs both omitting --max-pixels (max_pixels: null) MUST fail closed
    # on BOTH results.json and predictions.jsonl paths and must NOT create output directories!
    orig_unset_p, _orig_unset_m, orig_unset_r = _run_http_probe("original", max_pixels=None, run_id="orig_unset", raw=raw_ok)
    unset_res_out = tmp_path / "cmp_both_http_null_res"
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(orig_unset_r),
                "--perturbed-results",
                str(rev_unset_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(unset_res_out),
            ]
        )
        == 2
    )
    assert not unset_res_out.exists()

    unset_preds_out = tmp_path / "cmp_both_http_null_preds"
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(orig_unset_p),
                "--perturbed-predictions",
                str(rev_unset_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(unset_preds_out),
            ]
        )
        == 2
    )
    assert not unset_preds_out.exists()

    with pytest.raises(InputError, match="unverified"):
        tp.compare_scored_results(
            json.loads(orig_unset_r.read_text(encoding="utf-8")),
            [(None, json.loads(rev_unset_r.read_text(encoding="utf-8")))],
            records=fx["records"],
        )

    # (5) Same integer max_pixels=65536 with DIFFERENT max_pixels_scope (Transformers pre_processor_source_resize
    # vs HTTP http_mm_processor_kwargs) MUST fail closed!
    tf_run_a_meta = {
        "run_id": "official_run_a",
        "model_id": "qwen3-vl-8b-test",
        "prompt_id": prompt_id,
        "run_status": "completed",
        "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        "backend_identity": {
            "backend": "transformers",
            "max_pixels": 65536,
            "max_pixels_scope": "pre_processor_source_resize",
        },
    }
    with pytest.raises(InputError, match="cross-max_pixels or cross-scope"):
        tp.compare_scored_results(
            json.loads(official_res_path.read_text(encoding="utf-8")),
            [(None, json.loads(rev_65k_r.read_text(encoding="utf-8")))],
            records=fx["records"],
            baseline_meta=tf_run_a_meta,
        )

    # Same max_pixels=65536 AND same scope="pre_processor_source_resize" succeeds!
    tf_rev_scored = json.loads(rev_65k_r.read_text(encoding="utf-8"))
    for row in tf_rev_scored["samples"]:
        row["prediction"].pop("max_pixels", None)
        row["prediction"].pop("max_pixels_scope", None)
    tf_rev_meta = {
        "run_id": "rev_65k",
        "model_id": "qwen3-vl-8b-test",
        "prompt_id": prompt_id,
        "probe_mode": "reverse",
        "run_status": "completed",
        "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        "backend_identity": {
            "backend": "transformers",
            "max_pixels": 65536,
            "max_pixels_scope": "pre_processor_source_resize",
        },
    }
    tf_ok = tp.compare_scored_results(
        json.loads(official_res_path.read_text(encoding="utf-8")),
        [(None, tf_rev_scored)],
        records=fx["records"],
        baseline_meta=tf_run_a_meta,
        perturbed_metas=[tf_rev_meta],
    )
    assert tf_ok["baseline"]["max_pixels"] == 65536
    assert tf_ok["baseline"]["max_pixels_scope"] == "pre_processor_source_resize"
    assert tf_ok["comparisons"][0]["max_pixels_scope"] == "pre_processor_source_resize"

    # (6) Forged fake_backend scope on non-fake model fails closed!
    forged_fake_base = json.loads(orig_unset_r.read_text(encoding="utf-8"))
    for row in forged_fake_base["samples"]:
        row["prediction"]["max_pixels"] = None
        row["prediction"]["max_pixels_scope"] = tp.FAKE_MAX_PIXELS_SCOPE
    with pytest.raises(InputError, match="fake_backend"):
        tp.compare_scored_results(
            forged_fake_base,
            [(None, forged_fake_base)],
            records=fx["records"],
        )

    # (7) Advisory: HttpBackend with extra_body overriding mm_processor_kwargs is refused in run_probe_inference!
    called = False

    def _never_called(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"choices": [{"message": {"content": raw_ok}}]})

    bad_extra_backend = HttpBackend(
        endpoint="http://127.0.0.1:8000",
        model_id="qwen3-vl-8b-test",
        max_pixels=65536,
        extra_body={"mm_processor_kwargs": {"max_pixels": 262144}},
        transport=httpx.MockTransport(_never_called),
    )
    try:
        with pytest.raises(InputError, match="mm_processor_kwargs"):
            tp.run_probe_inference(
                fx["records"],
                fx["manifest"],
                backend=bad_extra_backend,
                mode="original",
                run_id="bad_extra",
                prompt_id=prompt_id,
                prompt_text=fx["prompt_text"],
                model_id="qwen3-vl-8b-test",
                frames_dir=fx["frames_dir"],
            )
    finally:
        bad_extra_backend.close()
    assert called is False

    # (8) Real infer.run_inference() Run A with HttpBackend extra_body overriding mm_processor_kwargs:
    # its sidecar lacks explicit max_pixels_scope, so compare MUST refuse it and NOT create a report!
    observed_infer_max_pixels: list[int] = []

    def _infer_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        observed_infer_max_pixels.append(body["mm_processor_kwargs"]["max_pixels"])
        return httpx.Response(200, json={"choices": [{"message": {"content": raw_ok}}]})

    overridden_run_a_backend = HttpBackend(
        endpoint="http://127.0.0.1:8000",
        model_id="qwen3-vl-8b-test",
        max_pixels=65536,
        extra_body={"mm_processor_kwargs": {"max_pixels": 262144}},
        transport=httpx.MockTransport(_infer_handler),
    )
    run_a_override_preds = tmp_path / "run_a_override.jsonl"
    run_a_override_meta = tmp_path / "run_a_override.jsonl.meta.json"
    try:
        infer.run_inference(
            fx["records"],
            fx["manifest"],
            backend=overridden_run_a_backend,
            run_id="run_a_override",
            prompt_id=prompt_id,
            prompt_text=fx["prompt_text"],
            model_id="qwen3-vl-8b-test",
            frames_dir=fx["frames_dir"],
            output_path=run_a_override_preds,
            meta_output_path=run_a_override_meta,
        )
    finally:
        overridden_run_a_backend.close()
    assert observed_infer_max_pixels == [262144, 262144, 262144]
    override_cmp_out = tmp_path / "cmp_run_a_override"
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(run_a_override_preds),
                "--perturbed-predictions",
                str(rev_65k_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(override_cmp_out),
            ]
        )
        == 2
    )
    assert not override_cmp_out.exists()

    # (9) Unsupported custom backend passed to run_probe_inference fails closed!
    class _CustomBackend:
        backend_name = "custom"

        def run_identity(self) -> dict[str, Any]:
            return {"backend": "custom", "max_pixels": 65536}

        def infer_one(self, _request: Any) -> Any:
            raise AssertionError("should never be called")

        def close(self) -> None:
            return None

    with pytest.raises(InputError, match="only supports FakeBackend or HttpBackend"):
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=_CustomBackend(),  # type: ignore[arg-type]
            mode="original",
            run_id="bad_backend",
            prompt_id=prompt_id,
            prompt_text=fx["prompt_text"],
            model_id="qwen3-vl-8b-test",
            frames_dir=fx["frames_dir"],
        )


def test_compare_verifies_decode_config_and_refuses_mismatch(tmp_path: Path):
    """Regression test for PRRT_kwDOV_Kcts696Q8I: compare must verify normalized effective decode_config."""
    specs = [
        {"candidate_id": "video_9991_f01", "source_id": "video_9991", "width": 480},
        {"candidate_id": "video_9992_f01", "source_id": "video_9992", "width": 520},
        {"candidate_id": "video_9993_f01", "source_id": "video_9993", "width": 640},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)
    prompt_id = "prompt@sha256:" + "7" * 64

    def _run_http(mode: str, *, run_id: str, max_tokens: int, temperature: float = 0.0, top_p: float | None = None, seed: int | None = None) -> tuple[Path, Path]:
        def _handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": raw_ok}}]})

        backend = HttpBackend(
            endpoint="http://127.0.0.1:8000",
            model_id="qwen3-vl-8b-test",
            max_pixels=65536,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
            transport=httpx.MockTransport(_handler),
        )
        preds_path = tmp_path / f"{run_id}.jsonl"
        meta_path = tmp_path / f"{run_id}.jsonl.meta.json"
        tp.run_probe_inference(
            fx["records"],
            fx["manifest"],
            backend=backend,
            mode=mode,
            run_id=run_id,
            prompt_id=prompt_id,
            prompt_text=fx["prompt_text"],
            model_id="qwen3-vl-8b-test",
            frames_dir=fx["frames_dir"],
            decode_config={"temperature": temperature, "max_tokens": max_tokens, "top_p": top_p, "seed": seed},
            output_path=preds_path,
            meta_output_path=meta_path,
        )
        backend.close()
        score_dir = tmp_path / f"score_{run_id}"
        assert (
            score.main(
                [
                    "--manifest",
                    str(fx["manifest_path"]),
                    "--reviews",
                    str(fx["reviews_path"]),
                    "--predictions",
                    str(preds_path),
                    "--output",
                    str(score_dir),
                ]
            )
            == 0
        )
        return preds_path, score_dir / "results.json"

    orig_512_p, orig_512_r = _run_http("original", run_id="orig_512", max_tokens=512, temperature=0.0)
    rev_512_p, rev_512_r = _run_http("reverse", run_id="rev_512", max_tokens=512, temperature=0.0)
    rev_1tok_p, rev_1tok_r = _run_http("reverse", run_id="rev_1tok", max_tokens=1, temperature=0.0)
    rev_temp_p, rev_temp_r = _run_http("reverse", run_id="rev_temp", max_tokens=512, temperature=0.7)

    # (1) Matching decode_config passes on BOTH CLI paths and records normalized decode_config!
    ok_res_dir = tmp_path / "cmp_decode_ok_res"
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(orig_512_r),
                "--perturbed-results",
                str(rev_512_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(ok_res_dir),
            ]
        )
        == 0
    )
    ok_preds_dir = tmp_path / "cmp_decode_ok_preds"
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(orig_512_p),
                "--perturbed-predictions",
                str(rev_512_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(ok_preds_dir),
            ]
        )
        == 0
    )
    cmp_ok = json.loads((ok_res_dir / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_ok == json.loads((ok_preds_dir / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_ok["baseline"]["decode_config"] == {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None}
    assert cmp_ok["baseline"]["decode_config_verified"] is True
    assert cmp_ok["comparisons"][0]["decode_config"] == {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None}

    # (2) Mismatched max_tokens (512 vs 1) MUST fail closed on BOTH CLI paths without creating output dir!
    bad_res_dir = tmp_path / "cmp_decode_1tok_res"
    assert (
        tp.main(
            [
                "compare",
                "--baseline-results",
                str(orig_512_r),
                "--perturbed-results",
                str(rev_1tok_r),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(bad_res_dir),
            ]
        )
        == 2
    )
    assert not bad_res_dir.exists()

    bad_preds_dir = tmp_path / "cmp_decode_1tok_preds"
    assert (
        tp.main(
            [
                "compare",
                "--manifest",
                str(fx["manifest_path"]),
                "--reviews",
                str(fx["reviews_path"]),
                "--baseline-predictions",
                str(orig_512_p),
                "--perturbed-predictions",
                str(rev_1tok_p),
                "--records",
                str(fx["records_path"]),
                "--output",
                str(bad_preds_dir),
            ]
        )
        == 2
    )
    assert not bad_preds_dir.exists()

    # (3) Mismatched temperature (0.0 vs 0.7) also fails closed!
    with pytest.raises(InputError, match="decode_config"):
        tp.compare_scored_results(
            json.loads(orig_512_r.read_text(encoding="utf-8")),
            [(None, json.loads(rev_temp_r.read_text(encoding="utf-8")))],
            records=fx["records"],
        )

    # (4) Missing decode_config on non-fake run fails closed!
    stripped_rev = json.loads(rev_512_r.read_text(encoding="utf-8"))
    for row in stripped_rev["samples"]:
        row["prediction"].pop("decode_config", None)
    with pytest.raises(InputError, match="decode_config"):
        tp.compare_scored_results(
            json.loads(orig_512_r.read_text(encoding="utf-8")),
            [(None, stripped_rev)],
            records=fx["records"],
        )


def test_compare_refuses_attempted_unprocessed_coverage_skew(tmp_path: Path):
    """Reproduce 3/4 baseline vs 3/3 interrupted perturbed run: must fail closed instead of +25pp delta."""
    specs = [
        {"candidate_id": "video_9981_f01", "source_id": "video_9981", "width": 480, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9982_f01", "source_id": "video_9982", "width": 520, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9983_f01", "source_id": "video_9983", "width": 600, "labels": _make_labels(state="发生断裂")},
        {"candidate_id": "video_9984_f01", "source_id": "video_9984", "width": 640, "labels": _make_labels(state="发生断裂")},
    ]
    fx = _build_fixture(tmp_path, specs, num_frames=8)
    raw_ok = json.dumps(_make_labels(state="发生断裂"), ensure_ascii=False)
    raw_wrong = json.dumps(_make_labels(state="未断裂"), ensure_ascii=False)

    # Baseline: 3 right + 1 wrong (3/4 = 0.75)
    base_preds = [
        {
            "candidate_id": r["candidate_id"],
            "clip_sha256": r["clip_sha256"],
            "run_id": "r_orig",
            "model_id": "qwen3-vl",
            "prompt_id": "p1",
            "input_id": tp.probe_input_id(r["input_id"], mode="original"),
            "request_id": f"r_orig/{r['candidate_id']}",
            "raw_output": raw_ok if idx < 3 else raw_wrong,
            "status": "success",
            "input_review_id": None,
            "probe_mode": "original",
            "probe_seed": None,
            "num_frames": 8,
            "max_pixels": 65536,
            "max_pixels_scope": tp.HTTP_MAX_PIXELS_SCOPE,
            "decode_config": {"temperature": 0.0, "max_tokens": 512, "top_p": None, "seed": None},
        }
        for idx, r in enumerate(fx["records"])
    ]
    # Perturbed: interrupted before the 4th clip; first 3 predictions identical to baseline (3/3 = 1.00, 0 flips!)
    interrupted_pert_preds = [
        {
            **p,
            "run_id": "r_rev",
            "input_id": tp.probe_input_id(r["input_id"], mode="reverse"),
            "request_id": f"r_rev/{r['candidate_id']}",
            "probe_mode": "reverse",
        }
        for p, r in zip(base_preds[:3], fx["records"][:3])
    ]

    # Must fail closed on BOTH compare_predictions and compare_scored_results!
    with pytest.raises(InputError, match="attempted/unprocessed coverage does not match baseline"):
        tp.compare_predictions(
            fx["manifest"],
            fx["reviews"],
            base_preds,
            [(None, interrupted_pert_preds)],
            records=fx["records"],
        )

    scored_base = score._score_impl(fx["manifest"], fx["reviews"], base_preds)
    scored_pert_interrupted = score._score_impl(fx["manifest"], fx["reviews"], interrupted_pert_preds)
    with pytest.raises(InputError, match="attempted/unprocessed coverage does not match baseline"):
        tp.compare_scored_results(scored_base, [(None, scored_pert_interrupted)], records=fx["records"])

    # Reverse direction (unprocessed only in baseline, attempted in perturbed) also fails closed!
    full_pert_preds = [
        {
            **p,
            "run_id": "r_rev_full",
            "input_id": tp.probe_input_id(r["input_id"], mode="reverse"),
            "request_id": f"r_rev_full/{r['candidate_id']}",
            "probe_mode": "reverse",
        }
        for p, r in zip(base_preds, fx["records"])
    ]
    with pytest.raises(InputError, match="attempted/unprocessed coverage does not match baseline"):
        tp.compare_predictions(
            fx["manifest"],
            fx["reviews"],
            base_preds[:3],
            [(None, full_pert_preds)],
            records=fx["records"],
        )

    # Symmetric unprocessed (same 4th clip unprocessed on BOTH sides -> exact same 3 attempted clips) succeeds with delta=0.0!
    sym_cmp = tp.compare_predictions(
        fx["manifest"],
        fx["reviews"],
        base_preds[:3],
        [(None, interrupted_pert_preds)],
        records=fx["records"],
    )
    gt = sym_cmp["comparisons"][0]["by_source_type"]["real"]["by_band"]["w_gt_400"]
    assert gt["baseline_request_status_counts"]["unprocessed"] == 1
    assert gt["perturbed_request_status_counts"]["unprocessed"] == 1
    assert gt["fields"]["断裂状态"]["accuracy"]["original"]["denominator"] == 3
    assert gt["fields"]["断裂状态"]["accuracy"]["perturbed"]["denominator"] == 3
    assert gt["fields"]["断裂状态"]["accuracy"]["delta"] == pytest.approx(0.0)


def test_archived_temporal_probe_report_states_invalidation_conditions_and_matches_renderer():
    """Guard AGENTS.md invalidation-condition contract on both renderer output and archived temporal-probe report."""
    repo_root = Path(__file__).resolve().parents[4]
    compare_dir = repo_root / "docs/eval/runs/20261207-qwen3-vl-8b-vllm-temporal-probe-dev-v1/compare"
    comparison = json.loads((compare_dir / "comparison.json").read_text(encoding="utf-8"))
    archived_md = (compare_dir / "report.md").read_text(encoding="utf-8")
    rendered_md = tp.render_comparison_markdown(comparison)

    assert rendered_md == archived_md, "archived temporal-probe report.md drifted from render_comparison_markdown(comparison.json)"
    assert "**失效条件**" in rendered_md
    assert "width_rule_le200_lt400" in rendered_md
    assert comparison["schema"] in rendered_md


