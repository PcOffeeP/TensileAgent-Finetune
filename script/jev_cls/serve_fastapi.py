"""Run uvicorn script.jev_cls.serve_fastapi:app with JEV_ARTIFACT_DIR set."""
import base64
import binascii
from io import BytesIO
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
    frames: list[str] = Field(min_length=16, max_length=16, description="16 ordered base64 PNG images")
    frame_timestamps: list[float] | None = Field(default=None, min_length=16, max_length=16)
    material_type: Literal[*MATERIALS] | None = None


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
    def predict(frames, timestamps=None):
        try:
            batch = encode_video(processor, frames, "cuda", timestamps)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        logits = model(**batch)
        return {h: probabilities(h, v[0].float().cpu().numpy(), model.temperatures[h]).tolist()
                for h, v in logits.items()}
    return predict


def create_app(predictor=None, model_identity=None):
    api, lock = FastAPI(), Lock()
    directory = os.environ.get("JEV_ARTIFACT_DIR")
    identity = model_identity or (directory if predictor is None else "injected")

    @api.get("/v1/tensile/contract")
    def contract():
        return dict(schema_version=SCHEMA_VERSION, schema_sha256=schema_sha256(), head_specs=HEAD_SPECS,
                    disabled_slots=DISABLED_SLOTS, model_identity=identity)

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
        if times is not None and (not all(0 <= t < float("inf") for t in times)
                                  or any(a >= b for a, b in zip(times, times[1:]))):
            raise HTTPException(422, "Frame timestamps must be finite, nonnegative and increasing")
        with lock:
            if predictor is None:
                if not directory:
                    raise HTTPException(503, "Configure JEV_ARTIFACT_DIR before predicting")
                predictor = load_predictor(Path(directory))
            raw = predictor(frames) if times is None else predictor(frames, times)
            probs = {h: list(map(float, v)) for h, v in raw.items()}
        composite = None if request.material_type is None else request.material_type == "复材"
        return dict(decode_and_gate_predictions(probs, composite), probabilities=probs,
                    latency_ms=(perf_counter() - start) * 1000, model_identity=identity)

    return api


app = create_app()
