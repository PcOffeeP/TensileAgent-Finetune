"""Offline unit & integration tests for video modality & 8f/16f inference support."""
from __future__ import annotations

import base64
from contextlib import redirect_stderr
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading

import httpx
from PIL import Image
import pytest

from script.five_label.five_label_eval import infer, score
from script.five_label.five_label_eval.backends import (
    INPUT_MODALITY_IMAGES,
    INPUT_MODALITY_VIDEO,
    InferenceRequest,
    MODALITY_TEXT_ONLY,
    MODALITY_VIDEO_TEXT,
    MODALITY_VISION_TEXT,
    PAYLOAD_FORMAT_IMAGES_DATA_URL,
    PAYLOAD_FORMAT_TEXT_ONLY,
    PAYLOAD_FORMAT_VIDEO_DATA_URL,
    validate_modality_and_num_frames,
)
from script.five_label.five_label_eval.backends.fake_backend import FakeBackend, LEGAL
from script.five_label.five_label_eval.backends.http_backend import HttpBackend
from script.five_label.five_label_eval.frames import (
    RECORD_SCHEMA,
    compute_record_input_id,
    sample_frame_indices,
)
from script.five_label.five_label_eval.score import InputError

LEGAL_JSON = json.dumps(LEGAL, ensure_ascii=False)


def _make_distinct_png_bytes(order: int) -> bytes:
    """Create a real lossless 4x4 RGB PNG whose pixel values depend on ``order``."""
    img = Image.new("RGB", (4, 4), color=((order * 17) % 256, (order * 41) % 256, (order * 73) % 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_k_frame_record(
    frames_dir: Path | None,
    cid: str = "video_0001_clip_01",
    *,
    num_frames: int = 16,
    total_frames: int = 240,
    write_pngs: bool = True,
    manifest_sha: str = "b" * 64,
) -> tuple[dict, dict, list[bytes]]:
    clip_sha = hashlib.sha256(f"{cid}-{num_frames}".encode("utf-8")).hexdigest()
    indices = sample_frame_indices(total_frames, num_frames)
    clip_dir = (frames_dir / cid) if (write_pngs and frames_dir is not None) else None
    if clip_dir is not None:
        clip_dir.mkdir(parents=True, exist_ok=True)

    raw_pngs: list[bytes] = []
    frame_entries: list[dict] = []
    for order, clip_idx in enumerate(indices):
        name = f"frame_{order + 1:03d}.png"
        payload = _make_distinct_png_bytes(order)
        raw_pngs.append(payload)
        if clip_dir is not None:
            (clip_dir / name).write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        frame_entries.append({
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
            "width": 320,
            "height": 240,
            "sha256": sha,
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
        })

    record = {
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
        "media": {"width": 320, "height": 240, "fps": 30.0, "total_frames": total_frames, "sha256": clip_sha},
        "verification": {
            "method": "manifest_anchors",
            "verdict_id": "v1",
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
    manifest = {
        "manifest_version": f"test-{num_frames}f/1",
        "samples": [{
            "manifest_sha256": manifest_sha,
            "candidate_id": cid,
            "clip_sha256": clip_sha,
            "source_id": "video_0001",
            "source_type": "real",
            "review_id": "rev-01",
        }],
    }
    return record, manifest, raw_pngs


def _start_loopback_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


@pytest.mark.parametrize("num_frames", [8, 16])
def test_http_backend_video_modality_wire_format_is_lossless_vllm_video_url(tmp_path, num_frames):
    frames_dir = tmp_path / f"frames_{num_frames}f"
    record, _, raw_pngs = _build_k_frame_record(frames_dir, num_frames=num_frames)
    frame_paths = tuple(frames_dir / record["candidate_id"] / f["image"] for f in record["frames"])
    frame_pts = tuple(f["pts_seconds"] for f in record["frames"])
    prompt_text = "  请输出五类标签严格单 JSON\n"

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": LEGAL_JSON}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2048, "completion_tokens": 93},
            },
        )

    backend = HttpBackend(
        endpoint="http://127.0.0.1:18080/v1",
        model_id=f"qwen3vl-fold0-video-{num_frames}f",
        modality=INPUT_MODALITY_VIDEO,
        num_frames=num_frames,
        sampling_policy=record["sampling"],
        transport=httpx.MockTransport(handler),
    )
    try:
        req = InferenceRequest(
            candidate_id=record["candidate_id"],
            record=record,
            frame_paths=frame_paths,
            frame_pts_seconds=frame_pts,
            prompt_text=prompt_text,
            frame_bytes=tuple(raw_pngs),
            modality=INPUT_MODALITY_VIDEO,
        )
        result = backend.infer_one(req)
        identity = backend.run_identity()
    finally:
        backend.close()

    assert result.status == "success"
    assert result.raw_output == LEGAL_JSON

    body = captured["body"]
    content = body["messages"][0]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "video_url"
    assert content[1] == {"type": "text", "text": prompt_text}
    assert "mm_processor_kwargs" not in body

    # Verify exact vLLM VideoMediaIO.load_base64("video/jpeg", ...) comma-separated lossless PNG bytes!
    url = content[0]["video_url"]["url"]
    prefix = "data:video/jpeg;base64,"
    assert url.startswith(prefix)
    b64_parts = url[len(prefix):].split(",")
    assert len(b64_parts) == num_frames

    for idx, (part, orig_png) in enumerate(zip(b64_parts, raw_pngs)):
        decoded = base64.b64decode(part, validate=True)
        assert decoded.startswith(b"\x89PNG\r\n\x1a\n")
        assert decoded == orig_png
        # Simulate vLLM ImageMediaIO.load_base64 -> Pillow open_image lossless RGB decode.
        with Image.open(io.BytesIO(decoded)) as pil_img:
            assert pil_img.format == "PNG"
            assert pil_img.size == (4, 4)
            assert pil_img.getpixel((0, 0)) == ((idx * 17) % 256, (idx * 41) % 256, (idx * 73) % 256)

    # Zero leakage of candidate_id or filesystem paths in payload.
    serialized = json.dumps(body, ensure_ascii=False)
    assert record["candidate_id"] not in serialized
    assert str(tmp_path) not in serialized

    # Run identity distinguishes video channel cleanly.
    assert identity["modality"] == MODALITY_VIDEO_TEXT
    assert identity["input_modality"] == INPUT_MODALITY_VIDEO
    assert identity["num_frames"] == num_frames
    assert identity["payload_format"] == PAYLOAD_FORMAT_VIDEO_DATA_URL
    assert identity["sampling_policy"]["target_frame_count"] == num_frames


def test_http_backend_video_with_explicit_max_pixels_uses_videos_kwargs(tmp_path):
    frames_dir = tmp_path / "frames_8f"
    record, _, raw_pngs = _build_k_frame_record(frames_dir, num_frames=8)
    backend = HttpBackend(
        endpoint="http://127.0.0.1:18080/v1",
        model_id="qwen3vl-video-8f",
        modality=INPUT_MODALITY_VIDEO,
        num_frames=8,
        max_pixels=1200000,
    )
    payload = backend.build_payload(
        InferenceRequest(
            candidate_id=record["candidate_id"],
            record=record,
            frame_paths=(),
            frame_pts_seconds=(),
            prompt_text="prompt",
            frame_bytes=tuple(raw_pngs),
        )
    )
    assert payload["mm_processor_kwargs"] == {"videos_kwargs": {"max_pixels": 1200000}}


def test_infer_cli_video16f_video8f_images8f_and_runb_end_to_end_with_scorer(tmp_path):
    frames_16_dir = tmp_path / "l3_16f"
    rec16, man16, pngs16 = _build_k_frame_record(frames_16_dir, num_frames=16)
    recs16_path = frames_16_dir / "records.jsonl"
    recs16_path.write_text(json.dumps(rec16, ensure_ascii=False) + "\n", encoding="utf-8")
    man16_path = tmp_path / "manifest16.json"
    man16_path.write_text(json.dumps(man16, ensure_ascii=False) + "\n", encoding="utf-8")

    frames_8_dir = tmp_path / "l3_8f"
    rec8, man8, _ = _build_k_frame_record(frames_8_dir, num_frames=8)
    recs8_path = frames_8_dir / "records.jsonl"
    recs8_path.write_text(json.dumps(rec8, ensure_ascii=False) + "\n", encoding="utf-8")
    man8_path = tmp_path / "manifest8.json"
    man8_path.write_text(json.dumps(man8, ensure_ascii=False) + "\n", encoding="utf-8")

    prompt_path = tmp_path / "prompt.txt"
    prompt_text = "严格输出五类标签单 JSON\n"
    prompt_path.write_text(prompt_text, encoding="utf-8")

    received: list[dict] = []

    class CaptureHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return None

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            body = json.dumps({"choices": [{"message": {"content": LEGAL_JSON}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, base_url = _start_loopback_server(CaptureHandler)
    try:
        # 1. video/16f Run A
        out_v16 = tmp_path / "v16" / "predictions.jsonl"
        out_v16.parent.mkdir()
        rc1 = infer.main([
            "--backend", "http",
            "--modality", "video",
            "--num-frames", "16",
            "--endpoint", base_url,
            "--model-id", "qwen3vl-fold0-video-16f",
            "--run-id", "run-v16",
            "--manifest", str(man16_path),
            "--input-config", str(recs16_path),
            "--frames-dir", str(frames_16_dir),
            "--prompt-file", str(prompt_path),
            "--output", str(out_v16),
        ])

        # 2. video/16f Run B (--no-image)
        out_v16_b = tmp_path / "v16_runb" / "predictions.jsonl"
        out_v16_b.parent.mkdir()
        rc2 = infer.main([
            "--backend", "http",
            "--modality", "video",
            "--num-frames", "16",
            "--no-image",
            "--endpoint", base_url,
            "--model-id", "qwen3vl-fold0-video-16f",
            "--run-id", "run-v16-b",
            "--manifest", str(man16_path),
            "--input-config", str(recs16_path),
            "--prompt-file", str(prompt_path),
            "--output", str(out_v16_b),
        ])

        # 3. Same 8f records run as video/8f vs images/8f
        out_v8 = tmp_path / "v8" / "predictions.jsonl"
        out_v8.parent.mkdir()
        rc3 = infer.main([
            "--backend", "http",
            "--modality", "video",
            "--num-frames", "8",
            "--endpoint", base_url,
            "--model-id", "qwen3vl-fold0-video-8f",
            "--run-id", "run-v8",
            "--manifest", str(man8_path),
            "--input-config", str(recs8_path),
            "--frames-dir", str(frames_8_dir),
            "--prompt-file", str(prompt_path),
            "--output", str(out_v8),
        ])

        out_i8 = tmp_path / "i8" / "predictions.jsonl"
        out_i8.parent.mkdir()
        rc4 = infer.main([
            "--backend", "http",
            "--endpoint", base_url,
            "--model-id", "qwen3vl-fold0-images-8f",
            "--run-id", "run-i8",
            "--manifest", str(man8_path),
            "--input-config", str(recs8_path),
            "--frames-dir", str(frames_8_dir),
            "--prompt-file", str(prompt_path),
            "--output", str(out_i8),
        ])
    finally:
        server.shutdown()
        server.server_close()

    assert (rc1, rc2, rc3, rc4) == (0, 0, 0, 0)
    assert len(received) == 4

    # Verify wire payloads across all 4 calls
    assert len(received[0]["messages"][0]["content"]) == 2
    assert received[0]["messages"][0]["content"][0]["type"] == "video_url"
    assert len(received[0]["messages"][0]["content"][0]["video_url"]["url"].split(",")) == 17  # prefix + 16 frames
    assert received[1]["messages"][0]["content"] == [{"type": "text", "text": prompt_text}]
    assert received[2]["messages"][0]["content"][0]["type"] == "video_url"
    assert len(received[2]["messages"][0]["content"][0]["video_url"]["url"].split(",")) == 9   # prefix + 8 frames
    assert sum(1 for c in received[3]["messages"][0]["content"] if c["type"] == "image_url") == 8

    # Verify input_id and metadata cleanly distinguish video/16f, video/8f, images/8f, and Run B
    row_v16 = score.read_jsonl(out_v16)[0]
    row_v16_b = score.read_jsonl(out_v16_b)[0]
    row_v8 = score.read_jsonl(out_v8)[0]
    row_i8 = score.read_jsonl(out_i8)[0]

    assert row_v16["input_id"] == f"video:16f:{rec16['input_id']}"
    assert row_v16_b["input_id"] == f"no_image:{rec16['input_id']}"
    assert row_v8["input_id"] == f"video:8f:{rec8['input_id']}"
    assert row_i8["input_id"] == rec8["input_id"]  # 100% backward compatible default!
    assert len({row_v16["input_id"], row_v16_b["input_id"], row_v8["input_id"], row_i8["input_id"]}) == 4

    meta_v16 = json.loads((out_v16.parent / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))
    meta_v16_b = json.loads((out_v16_b.parent / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))
    meta_v8 = json.loads((out_v8.parent / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))
    meta_i8 = json.loads((out_i8.parent / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))

    assert meta_v16["modality"] == MODALITY_VIDEO_TEXT
    assert meta_v16["input_modality"] == INPUT_MODALITY_VIDEO
    assert meta_v16["num_frames"] == 16
    assert meta_v16["payload_format"] == PAYLOAD_FORMAT_VIDEO_DATA_URL
    assert meta_v16["requests"][0]["paired_record_input_id"] == rec16["input_id"]

    assert meta_v16_b["modality"] == MODALITY_TEXT_ONLY
    assert meta_v16_b["no_image"] is True
    assert meta_v16_b["num_frames"] == 16
    assert meta_v16_b["payload_format"] == PAYLOAD_FORMAT_TEXT_ONLY
    assert meta_v16_b["backend_identity"]["payload_format"] == PAYLOAD_FORMAT_TEXT_ONLY

    assert meta_v8["modality"] == MODALITY_VIDEO_TEXT
    assert meta_v8["num_frames"] == 8
    assert meta_v8["payload_format"] == PAYLOAD_FORMAT_VIDEO_DATA_URL

    assert meta_i8["modality"] == MODALITY_VISION_TEXT
    assert meta_i8["input_modality"] == INPUT_MODALITY_IMAGES
    assert meta_i8["num_frames"] == 8
    assert meta_i8["payload_format"] == PAYLOAD_FORMAT_IMAGES_DATA_URL

    # Score video/16f predictions cleanly via score.score (zero scorer modifications needed!)
    review = {
        "manifest_sha256": rec16["manifest_sha256"],
        "candidate_id": rec16["candidate_id"],
        "clip_sha256": rec16["clip_sha256"],
        "source_id": "video_0001",
        "source_type": "real",
        "review_id": "rev-01",
        "review_status": "confirmed",
        "labels": LEGAL,
    }
    scored = score.score(man16, [review], [row_v16])
    assert scored["groups"]["real"]["full_clip"]["all_five_correct_supplement"]["value"] == 1.0


@pytest.mark.parametrize("bad_modality,bad_frames,match", [
    ("video", 7, "even"),
    ("video", 9, "even"),
    ("video", 15, "even"),
    ("video", 4, "supported"),
    ("video", 32, "supported"),
    ("images", 3, "supported"),
    ("images", 0, "positive integer"),
    ("images", True, "positive integer"),
    ("audio", 8, "unsupported modality"),
])
def test_validate_modality_and_num_frames_fails_closed(bad_modality, bad_frames, match):
    with pytest.raises(InputError, match=match):
        validate_modality_and_num_frames(bad_modality, bad_frames)


def test_video_and_16f_fail_closed_guards_mismatched_frames_symlinks_exclusions_and_backends(tmp_path):
    prompt_id = "prompt@sha256:" + "a" * 64
    frames_8 = tmp_path / "f8"
    rec8, man8, _ = _build_k_frame_record(frames_8, num_frames=8)
    frames_16 = tmp_path / "f16"
    rec16, man16, pngs16 = _build_k_frame_record(frames_16, num_frames=16)

    # 1. Mismatched records.jsonl target_frame_count (8f record with num_frames=16, and vice versa)
    backend16 = HttpBackend(endpoint="http://127.0.0.1:8000", model_id="m16", modality="video", num_frames=16)
    with pytest.raises(InputError, match="16-frame"):
        infer.run_inference(
            [rec8], man8, backend=backend16, run_id="r-mis1", prompt_id=prompt_id, prompt_text="p",
            model_id="m16", frames_dir=frames_8, modality="video", num_frames=16,
        )
    backend8 = HttpBackend(endpoint="http://127.0.0.1:8000", model_id="m8", modality="video", num_frames=8)
    with pytest.raises(InputError, match="8-frame"):
        infer.run_inference(
            [rec16], man16, backend=backend8, run_id="r-mis2", prompt_id=prompt_id, prompt_text="p",
            model_id="m8", frames_dir=frames_16, modality="video", num_frames=8,
        )

    # 2. Contradictory backend modality/num_frames vs run_inference arguments fails closed
    with pytest.raises(InputError, match="input_modality"):
        infer.run_inference(
            [rec16], man16, backend=backend16, run_id="r-mod-conflict", prompt_id=prompt_id, prompt_text="p",
            model_id="m16", frames_dir=frames_16, modality="images", num_frames=16,
        )
    with pytest.raises(InputError, match="num_frames"):
        infer.run_inference(
            [rec8], man8, backend=backend16, run_id="r-nf-conflict", prompt_id=prompt_id, prompt_text="p",
            model_id="m16", frames_dir=frames_8, modality="video", num_frames=8,
        )

    # 3. Direct HttpBackend.build_payload rejects wrong frame count in video mode
    with pytest.raises(InputError, match="16 even-count PNG frames"):
        backend16.build_payload(
            InferenceRequest(
                candidate_id=rec16["candidate_id"],
                record=rec16,
                frame_paths=(),
                frame_pts_seconds=(),
                prompt_text="p",
                frame_bytes=tuple(pngs16[:8]),
            )
        )

    # 4. Symlink L3 PNG in 16f mode rejected fail-closed
    sym_frames_dir = tmp_path / "f16_sym"
    rec_sym, man_sym, _ = _build_k_frame_record(sym_frames_dir, num_frames=16)
    target_png = sym_frames_dir / rec_sym["candidate_id"] / "frame_016.png"
    copied = tmp_path / "external_frame.png"
    copied.write_bytes(target_png.read_bytes())
    target_png.unlink()
    target_png.symlink_to(copied)
    with pytest.raises(InputError, match="symlink"):
        infer.run_inference(
            [rec_sym], man_sym, backend=backend16, run_id="r-sym", prompt_id=prompt_id, prompt_text="p",
            model_id="m16", frames_dir=sym_frames_dir, modality="video", num_frames=16,
        )

    # 5. SHA-256 mismatch on 16th frame rejected fail-closed
    bad_sha_dir = tmp_path / "f16_badsha"
    rec_sha, man_sha, _ = _build_k_frame_record(bad_sha_dir, num_frames=16)
    f16_path = bad_sha_dir / rec_sha["candidate_id"] / "frame_016.png"
    f16_path.write_bytes(f16_path.read_bytes() + b"tampered")
    with pytest.raises(InputError, match="sha256 mismatch"):
        infer.run_inference(
            [rec_sha], man_sha, backend=backend16, run_id="r-sha", prompt_id=prompt_id, prompt_text="p",
            model_id="m16", frames_dir=bad_sha_dir, modality="video", num_frames=16,
        )

    # 6. DEC-007 excluded candidate rejected in 16f video mode
    excl_dir = tmp_path / "f16_excl"
    rec_excl, man_excl, _ = _build_k_frame_record(excl_dir, cid="video_0006_pre_06", num_frames=16)
    man_excl["samples"][0]["source_id"] = "video_0006"
    with pytest.raises(InputError, match="DEC-007"):
        infer.run_inference(
            [rec_excl], man_excl, backend=backend16, run_id="r-excl", prompt_id=prompt_id, prompt_text="p",
            model_id="m16", frames_dir=excl_dir, modality="video", num_frames=16,
        )

    # 7. CLI rejects --backend transformers --modality video and odd --num-frames fail-closed without creating outputs
    recs16_path = frames_16 / "records.jsonl"
    recs16_path.write_text(json.dumps(rec16, ensure_ascii=False) + "\n", encoding="utf-8")
    man16_path = tmp_path / "man16.json"
    man16_path.write_text(json.dumps(man16, ensure_ascii=False) + "\n", encoding="utf-8")
    prompt_path = tmp_path / "p.txt"
    prompt_path.write_text("prompt\n", encoding="utf-8")

    out_tf = tmp_path / "tf_video_out.jsonl"
    err = io.StringIO()
    with redirect_stderr(err):
        rc_tf = infer.main([
            "--backend", "transformers",
            "--modality", "video",
            "--num-frames", "16",
            "--model-id", "Qwen3-VL-8B-Instruct@1",
            "--model-path", str(tmp_path),
            "--run-id", "r-tf-video",
            "--manifest", str(man16_path),
            "--input-config", str(recs16_path),
            "--frames-dir", str(frames_16),
            "--prompt-file", str(prompt_path),
            "--output", str(out_tf),
        ])
    assert rc_tf == 2
    assert "transformers" in err.getvalue()
    assert not out_tf.exists()

    out_odd = tmp_path / "odd_out.jsonl"
    err2 = io.StringIO()
    with redirect_stderr(err2):
        rc_odd = infer.main([
            "--backend", "fake",
            "--model-id", "fake",
            "--modality", "video",
            "--num-frames", "15",
            "--run-id", "r-odd",
            "--manifest", str(man16_path),
            "--input-config", str(recs16_path),
            "--prompt-file", str(prompt_path),
            "--output", str(out_odd),
        ])
    assert rc_odd == 2
    assert "even" in err2.getvalue()
    assert not out_odd.exists()


def test_http_backend_infers_num_frames_from_sampling_policy_and_rejects_explicit_mismatch():
    policy_16 = {
        "sampling_rule": "evenly_spaced_inclusive",
        "target_frame_count": 16,
        "short_clip_policy": "fail_closed",
        "resize": None,
    }
    # Legacy callers passing 16f sampling_policy without explicit num_frames (e.g. temporal_probe.py) succeed.
    inferred_backend = HttpBackend(
        endpoint="http://127.0.0.1:18080/v1",
        model_id="Qwen3-VL-8B-Instruct@1",
        sampling_policy=policy_16,
    )
    assert inferred_backend.num_frames == 16
    assert inferred_backend.run_identity()["num_frames"] == 16

    # Explicit num_frames mismatching sampling_policy still fails closed.
    with pytest.raises(InputError, match="target_frame_count"):
        HttpBackend(
            endpoint="http://127.0.0.1:18080/v1",
            model_id="Qwen3-VL-8B-Instruct@1",
            sampling_policy=policy_16,
            num_frames=8,
        )

    # Inferred invalid/odd frame count from sampling_policy fails closed.
    with pytest.raises(InputError, match="even"):
        HttpBackend(
            endpoint="http://127.0.0.1:18080/v1",
            model_id="Qwen3-VL-8B-Instruct@1",
            modality="video",
            sampling_policy={**policy_16, "target_frame_count": 15},
        )
