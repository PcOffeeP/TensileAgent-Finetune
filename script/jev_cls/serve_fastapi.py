"""Run uvicorn script.jev_cls.serve_fastapi:app with JEV_ARTIFACT_DIR (or JEV_STUB_MODE=1) set."""
import base64
import binascii
import inspect
from io import BytesIO
from math import isfinite
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from .eval_metrics import probabilities
from .schema import DISABLED_SLOTS, HEAD_SPECS, MATERIALS, SCHEMA_VERSION, decode_and_gate_predictions, schema_sha256


class PredictionRequest(BaseModel):
    frames: list[str] = Field(min_length=2, max_length=16, description="2-16 ordered base64 PNG images")
    frame_timestamps: list[float] = Field(
        min_length=2, max_length=16, description="Strictly increasing timestamps (seconds), one per frame"
    )
    t_end: float | None = Field(default=None, description="Optional observation prefix cutoff (seconds)")
    material_type: Literal[*MATERIALS] | None = None


def _parse_stub_env() -> bool:
    return os.environ.get("JEV_STUB_MODE", "").strip().lower() in ("1", "true")


def _stub_predictor(frames, timestamps, t_end=None):
    del frames, timestamps, t_end
    return {
        "state": [1.0, 0.0, 0.0],
        "mode": [0.0, 0.0, 0.0, 1.0],
        "site": [0.0, 0.0, 0.0, 1.0],
        "aux": [0.0, 0.0, 0.0, 0.0],
    }


def _call_predictor(predictor, frames, times, t_end):
    params = inspect.signature(predictor).parameters
    if "t_end" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return predictor(frames, times, t_end=t_end)
    return predictor(frames, times)


def load_predictor(path):
    import torch
    from transformers import AutoProcessor
    from .model import Qwen3VLMultiHeadJev
    from .runtime import encode_video

    config = torch.load(path / "jev_heads.pt", map_location="cpu", weights_only=True)["config"]["pretrained"]
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(**config)
    model.load_jev_heads(path)
    model.to("cuda").eval()
    processor = AutoProcessor.from_pretrained(config["model_path"])

    @torch.inference_mode()
    def predict(frames, timestamps, t_end=None):
        try:
            batch = encode_video(processor, frames, "cuda", timestamps, t_end=t_end)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        logits = model(**batch)
        return {h: probabilities(h, v[0].float().cpu().numpy(), model.temperatures[h]).tolist()
                for h, v in logits.items()}
    predict.aux_thresholds = model.aux_thresholds
    return predict


def create_app(predictor=None, model_identity=None, stub_mode=None):
    api, lock = FastAPI(), Lock()
    directory = os.environ.get("JEV_ARTIFACT_DIR")
    use_stub = _parse_stub_env() if stub_mode is None else bool(stub_mode)
    if predictor is None and use_stub and directory:
        raise ValueError("Cannot enable JEV_STUB_MODE while JEV_ARTIFACT_DIR is set")
    is_stub = False
    if predictor is None and use_stub:
        predictor = _stub_predictor
        is_stub = True
    identity = model_identity or ("stub-offline" if is_stub else (directory if predictor is None else "injected"))

    @api.get("/v1/tensile/contract")
    def contract():
        return dict(schema_version=SCHEMA_VERSION, schema_sha256=schema_sha256(), head_specs=HEAD_SPECS,
                    disabled_slots=DISABLED_SLOTS, model_identity=identity, stub_mode=is_stub)

    @api.post("/v1/jev/predict")
    def predict(request: PredictionRequest):
        nonlocal predictor
        start = perf_counter()
        frames = []
        for encoded in request.frames:
            try:
                with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=["PNG"]) as img:
                    frames.append(img.convert("RGB"))
            except (ValueError, OSError, binascii.Error, SyntaxError) as exc:
                raise HTTPException(422, "Each frame must be a valid base64-encoded PNG") from exc
        if len({f.size for f in frames}) != 1:
            raise HTTPException(422, "All frames must have the same size")
        times = request.frame_timestamps
        if (len(times) != len(frames) or not all(isfinite(t) and t >= 0 for t in times)
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise HTTPException(422, "Frame timestamps must match frames and be finite, nonnegative, strictly increasing")
        if request.t_end is not None:
            if not isfinite(request.t_end) or request.t_end < 0 or times[-1] > request.t_end:
                raise HTTPException(422, "t_end must be finite, nonnegative, and >= last frame timestamp")
        with lock:
            if predictor is None:
                if not directory:
                    raise HTTPException(503, "Configure JEV_ARTIFACT_DIR (or JEV_STUB_MODE=1) before predicting")
                predictor = load_predictor(Path(directory))
            raw = _call_predictor(predictor, frames, times, request.t_end)
            probs = {h: list(map(float, v)) for h, v in raw.items()}
        composite = None if request.material_type is None else request.material_type == "复材"
        thresholds = getattr(predictor, "aux_thresholds", {})
        return dict(decode_and_gate_predictions(probs, composite, thresholds=thresholds), probabilities=probs,
                    latency_ms=(perf_counter() - start) * 1000, model_identity=identity, stub_mode=is_stub)

    return api


app = create_app()
