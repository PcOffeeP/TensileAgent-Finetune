"""CUDA_VISIBLE_DEVICES=0 python -m script.jev_cls.probe_cub20 --model-path /path/to/Qwen3-VL-8B-Instruct"""
import argparse
import json
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    if not Path(args.model_path).is_dir():
        parser.error("--model-path must be a local model directory")
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from .model import Qwen3VLMultiHeadJev
    from .runtime import encode_video
    from .schema import HEAD_SPECS

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("a CUDA GPU with bf16 support is required")
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(args.model_path).cuda()
    if model.config["hidden_size"] != 4096:
        raise ValueError(f"unexpected hidden_size {model.config['hidden_size']}")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    results = []
    for width, height in ((160, 320), (320, 480), (924, 1232)):
        frames = [Image.new("RGB", (width, height), (i * 13, 64, 128)) for i in range(16)]
        inputs = encode_video(processor, frames, "cuda")
        model.eval()
        with torch.inference_mode():
            model(**inputs)
            torch.cuda.synchronize()
            start = perf_counter()
            model(**inputs)
            torch.cuda.synchronize()
            ms = (perf_counter() - start) * 1000
        model.train()
        torch.cuda.reset_peak_memory_stats()
        logits = model(**inputs)
        targets = {h: torch.zeros(1, dtype=torch.long, device="cuda") for h in ("state", "mode", "site")}
        n_aux = len(HEAD_SPECS["aux"]["labels"])
        targets.update(aux=torch.zeros(1, n_aux, device="cuda"), aux_mask=torch.ones(1, n_aux, device="cuda"))
        model.compute_loss(logits, targets).backward()
        torch.cuda.synchronize()
        results.append(dict(width=width, height=height, video_grid_thw=inputs["video_grid_thw"].tolist(),
                            latency_ms=ms, train_peak_mib=torch.cuda.max_memory_allocated() / 2**20))
        model.zero_grad(set_to_none=True)
        del logits, inputs
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), hidden_size=model.config["hidden_size"],
                          dtype="bfloat16", init_audit=model.init_audit, measurements=results), ensure_ascii=False))


if __name__ == "__main__":
    main()
