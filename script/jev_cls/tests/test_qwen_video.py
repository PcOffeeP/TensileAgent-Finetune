"""Small CPU integration using the same Qwen, processor and PEFT APIs as cub20."""
import json

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from transformers import (Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen3VLConfig,
                          Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLVideoProcessor)
from script.jev_cls.model import Qwen3VLMultiHeadJev
from script.jev_cls.runtime import encode_video
from script.jev_cls.train import optimizer_for


def test_native_video_lora_and_merger_round_trip(tmp_path):
    base = tmp_path / "tiny"
    base.mkdir()
    special = ["<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|video_pad|>", "<|image_pad|>"]
    vocab = {token: n for n, token in enumerate(special)}
    # Qwen tokenizes UTF-8 bytes through this alphabet; use a complete toy vocabulary.
    from tokenizers.pre_tokenizers import ByteLevel
    for char in sorted(ByteLevel.alphabet()):
        if char not in vocab:
            vocab[char] = max(vocab.values()) + 1
    (base / "vocab.json").write_text(json.dumps(vocab))
    (base / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = Qwen2TokenizerFast(vocab_file=str(base / "vocab.json"), merges_file=str(base / "merges.txt"),
                                   additional_special_tokens=special[1:])
    tokenizer.save_pretrained(base)
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=max(vocab.values())+1, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=32,
                           num_position_embeddings=16, deepstack_visual_indexes=[0]),
        image_token_id=4, video_token_id=3, vision_start_token_id=1, vision_end_token_id=2)
    Qwen3VLForConditionalGeneration(cfg).save_pretrained(base)
    processor = Qwen3VLProcessor(Qwen2VLImageProcessor(patch_size=16), tokenizer, Qwen3VLVideoProcessor())
    frames = [Image.new("RGB", (32, 64), (i, 125, 0)) for i in range(16)]
    inputs = encode_video(processor, frames, "cpu", [i * 0.1 for i in range(16)])
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(base, dtype="float32", freeze_merger=False)
    assert model.init_audit["initialized"] == 13
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    with torch.inference_mode():
        single = model.eval()(**encode_video(processor, frames[:1], "cpu", [0.0]))
    assert single["state"].shape == (1, 3)
    model.train()
    opt = optimizer_for(model, 1e-3, 5e-3)
    logits = model(**inputs)
    sum(v.square().mean() for v in logits.values()).backward()
    params = dict(model.named_parameters())
    for name in ("lora_B", "visual.merger", "task_queries"):
        assert any(p.grad is not None and p.grad.abs().sum() for n, p in params.items() if name in n)
    opt.step()
    artifact = tmp_path / "jev"
    model.save_jev_artifact(artifact)
    with torch.inference_mode():
        expected = model.eval()(**inputs)
    restored = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(base, dtype="float32", freeze_merger=False)
    restored.load_jev_heads(artifact)
    with torch.inference_mode():
        actual = restored.eval()(**inputs)
    for h in expected:
        torch.testing.assert_close(expected[h], actual[h], rtol=0, atol=0)
    weights = artifact / "adapter/adapter_model.safetensors"
    with weights.open("ab") as file:
        file.write(b"incomplete replacement")
    with pytest.raises(ValueError, match="checksum"):
        restored.load_jev_heads(artifact)
    # float16 + unfrozen merger is explicitly rejected; bfloat16 + unfrozen merger updates finitely.
    with pytest.raises(ValueError, match="float16"):
        Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(base, dtype="float16", freeze_merger=False)
    bf16_model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(base, dtype="bfloat16", freeze_merger=False)
    bf16_model.train()
    bf16_opt = optimizer_for(bf16_model, 1e-3, 5e-3)
    bf16_out = bf16_model(**inputs)
    sum(v.float().square().mean() for v in bf16_out.values()).backward()
    bf16_opt.step()
    for name, p in bf16_model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all(), f"non-finite param after step: {name}"
    with torch.inference_mode():
        next_out = bf16_model.eval()(**inputs)
    for h, v in next_out.items():
        assert torch.isfinite(v).all(), f"non-finite next forward logits: {h}"
