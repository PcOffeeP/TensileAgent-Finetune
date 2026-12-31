"""Four causal readout tokens on a Qwen3-VL backbone (no vocabulary logits)."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise ImportError("Jev model execution requires PyTorch in the training environment") from exc

from .schema import HEAD_SPECS, schema_sha256


class Qwen3VLMultiHeadJev(nn.Module):
    def __init__(self, backbone, hidden_size, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.task_queries = nn.Parameter(torch.randn(4, hidden_size) * 0.02)
        self.head_norm = nn.LayerNorm(hidden_size)
        self.head_dropout = nn.Dropout(dropout)
        for head, spec in HEAD_SPECS.items():
            setattr(self, f"head_{head}", nn.Linear(hidden_size, len(spec["labels"])))
        self.temperatures = {h: 1.0 for h in HEAD_SPECS}
        self.aux_thresholds = {label: 0.5 for label in HEAD_SPECS["aux"]["labels"]}
        self.config = {"hidden_size": hidden_size, "dropout": dropout}

    def forward(self, input_ids, attention_mask=None, **vision):
        embeds = self.backbone.get_input_embeddings()(input_ids)
        queries = self.task_queries.to(embeds).expand(embeds.size(0), -1, -1)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mask = torch.cat((attention_mask, attention_mask.new_ones((len(embeds), 4))), dim=1)
        if hasattr(self.backbone, "get_rope_index"):
            # Preserve Qwen's visual M-RoPE grid when supplying inputs_embeds.
            # Four ordinary token IDs stand in for the readouts only for position calculation.
            ids = F.pad(input_ids, (0, 4), value=0)
            vision["position_ids"], _ = self.backbone.get_rope_index(
                ids, vision.get("image_grid_thw"), vision.get("video_grid_thw"), mask)
            vision["use_cache"] = False
        output = self.backbone(inputs_embeds=torch.cat((embeds, queries), dim=1),
                               attention_mask=mask, **vision)
        hidden = self.head_dropout(self.head_norm(output.last_hidden_state[:, -4:].to(self.task_queries)))
        return {h: getattr(self, f"head_{h}")(hidden[:, i]) for i, h in enumerate(HEAD_SPECS)}

    @torch.no_grad()
    def semantic_init_from_lm_head(self, lm_head_weight, tokenizer):
        audit = {"empty_tokens": [], "nonfinite": [], "has_nan": False, "initialized": 0}
        for h, spec in HEAD_SPECS.items():
            layer = getattr(self, f"head_{h}")
            layer.bias.zero_()
            for i, label in enumerate(spec["labels"]):
                ids = tokenizer.encode(label, add_special_tokens=False)
                if not ids:
                    audit["empty_tokens"].append(label)
                    continue
                mean = lm_head_weight[ids].float().mean(0)
                if not torch.isfinite(mean).all() or mean.norm() == 0:
                    audit["nonfinite"].append(label)
                    audit["has_nan"] |= bool(torch.isnan(mean).any())
                    continue
                layer.weight[i].copy_(F.normalize(mean, dim=0) * 0.02)
                audit["initialized"] += 1
        return audit

    @classmethod
    def from_pretrained_qwen3_vl(cls, model_path, dtype="bfloat16", freeze_visual=True,
                                 freeze_merger=True, lora_r=16, lora_alpha=32, lora_dropout=0.05):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        if dtype == "float16" and (not freeze_visual or not freeze_merger):
            raise ValueError(
                "float16 training with unfrozen visual/merger parameters is unstable under AdamW without GradScaler; "
                "use bfloat16 or float32"
            )
        full = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=getattr(torch, dtype))
        base = full.model
        model = cls(base, full.config.text_config.hidden_size)
        model.init_audit = model.semantic_init_from_lm_head(
            full.lm_head.weight, AutoTokenizer.from_pretrained(model_path))
        del full.lm_head
        if model.init_audit["empty_tokens"] or model.init_audit["nonfinite"]:
            raise ValueError(f"invalid semantic initialization: {model.init_audit}")
        for name, param in base.visual.named_parameters():
            param.requires_grad_(not (freeze_merger if "merger" in name else freeze_visual))
        base.language_model = get_peft_model(base.language_model, LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.config["pretrained"] = dict(model_path=str(model_path), dtype=dtype,
                                          freeze_visual=freeze_visual, freeze_merger=freeze_merger,
                                          lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        return model

    @staticmethod
    def compute_loss(logits, targets, aux_mask=None, class_weights=None, label_smoothing=0.0,
                     aux_pos_weight=None, aux_sample_weight=None):
        loss = logits["state"].new_zeros((), dtype=torch.float32)
        for h in ("state", "mode", "site"):
            scores, y = logits[h].float(), targets[h]
            weight = (class_weights or {}).get(h)
            if weight is not None:
                weight = torch.as_tensor(weight, device=scores.device, dtype=scores.dtype)
            values = F.cross_entropy(scores, y, weight=weight, label_smoothing=label_smoothing,
                                     ignore_index=-100, reduction="sum")
            valid = y != -100
            denom = valid.sum() if weight is None else weight[y[valid]].sum()
            loss = loss + values / denom.clamp_min(torch.finfo(scores.dtype).eps)
        mask = targets["aux_mask"] if aux_mask is None else aux_mask
        scores = logits["aux"].float()
        if aux_pos_weight is not None:
            aux_pos_weight = torch.as_tensor(aux_pos_weight, device=scores.device, dtype=scores.dtype)
            if aux_pos_weight.shape != scores.shape[1:]:
                raise ValueError("aux_pos_weight must have shape (4,)")
        aux = F.binary_cross_entropy_with_logits(scores, targets["aux"].float(), reduction="none",
                                                pos_weight=aux_pos_weight) * mask
        if aux_sample_weight is not None:
            weights = torch.as_tensor(aux_sample_weight, device=scores.device, dtype=scores.dtype)
            if weights.shape not in (scores.shape, scores.shape[1:]):
                raise ValueError("aux_sample_weight must have shape (4,) or (B, 4)")
            aux = aux * weights
        return loss + 0.5 * (aux.sum(0) / mask.sum(0).clamp_min(1)).sum()

    def _jev_parameters(self):
        return {n: p for n, p in self.named_parameters() if not n.startswith("backbone.")
                or (n.startswith("backbone.visual.") and p.requires_grad)}

    def _adapter(self):
        for module in (self.backbone, getattr(self.backbone, "language_model", None)):
            if hasattr(module, "peft_config"):
                return module
        return None

    def save_jev_artifact(self, output_dir):
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        adapter = self._adapter()
        # Publish weights before the matching heads. A partial replacement is
        # detected on reload, and saving again repairs it.
        with TemporaryDirectory(dir=path) as staging:
            stage = Path(staging)
            digest = None
            if adapter is not None:
                adapter.save_pretrained(stage / "adapter", save_embedding_layers=False)
                with (stage / "adapter/adapter_model.safetensors").open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
            torch.save(dict(parameters=self._jev_parameters(), config=self.config,
                            temperatures=self.temperatures, aux_thresholds=self.aux_thresholds,
                            schema_sha256=schema_sha256(),
                            adapter_sha256=digest), stage / "jev_heads.pt")
            if adapter is not None:
                (path / "adapter").mkdir(exist_ok=True)
                for file in (stage / "adapter").iterdir():
                    file.replace(path / "adapter" / file.name)
            (stage / "jev_heads.pt").replace(path / "jev_heads.pt")

    def load_jev_heads(self, output_dir):
        path = Path(output_dir)
        saved = torch.load(path / "jev_heads.pt", map_location="cpu", weights_only=True)
        if saved["schema_sha256"] != schema_sha256() or saved["config"] != self.config:
            raise ValueError("Jev schema or model configuration mismatch")
        params = self._jev_parameters()
        if saved["parameters"].keys() != params.keys():
            raise ValueError("Jev parameter set mismatch")
        adapter = self._adapter()
        if (saved["adapter_sha256"] is not None) != (adapter is not None):
            raise ValueError("Jev adapter configuration mismatch")
        if adapter is not None:
            from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
            with (path / "adapter/adapter_model.safetensors").open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != saved["adapter_sha256"]:
                    raise ValueError("adapter checksum mismatch")
            weights = load_peft_weights(str(path / "adapter"), device="cpu")
            set_peft_model_state_dict(adapter, weights)
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(saved["parameters"][n])
        self.temperatures = saved["temperatures"]
        self.aux_thresholds = saved.get("aux_thresholds", dict.fromkeys(HEAD_SPECS["aux"]["labels"], 0.5))
