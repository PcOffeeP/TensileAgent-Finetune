from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from script.jev_cls.model import Qwen3VLMultiHeadJev
from script.jev_cls.schema import HEAD_SPECS


class DummyBackbone(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.embed = nn.Embedding(30, hidden_size)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, attention_mask):
        hidden = (inputs_embeds * attention_mask.unsqueeze(-1)).cumsum(1)
        return SimpleNamespace(last_hidden_state=hidden)


def test_semantic_init_and_exact_reload(tmp_path):
    base = DummyBackbone()
    model = Qwen3VLMultiHeadJev(base, 64).eval()
    weight = torch.randn(26, 64)
    def encode(label, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) % 26 for c in label]
    tokenizer = SimpleNamespace(encode=encode)
    audit = model.semantic_init_from_lm_head(weight, tokenizer)
    assert audit == dict(empty_tokens=[], nonfinite=[], has_nan=False, initialized=15)
    for h, spec in HEAD_SPECS.items():
        for i, label in enumerate(spec["labels"]):
            expected = nn.functional.normalize(weight[encode(label, False)].mean(0), dim=0) * 0.02
            torch.testing.assert_close(getattr(model, f"head_{h}").weight[i], expected)
    ids = torch.tensor([[2, 3], [3, 0]])
    logits = model(ids, ids.ne(0))
    assert {h: tuple(v.shape) for h, v in logits.items()} == dict(state=(2, 3), mode=(2, 4), site=(2, 4), aux=(2, 4))
    model.temperatures["aux"] = 1.7
    model.aux_thresholds["界面分离"] = 0.79
    model.save_jev_artifact(tmp_path)
    restored = Qwen3VLMultiHeadJev(base, 64).eval()
    restored.load_jev_heads(tmp_path)
    assert restored.temperatures == model.temperatures
    assert restored.aux_thresholds == model.aux_thresholds
    for h, value in restored(ids, ids.ne(0)).items():
        assert torch.equal(value, logits[h])
    saved = torch.load(tmp_path / "jev_heads.pt", weights_only=True)
    del saved["aux_thresholds"]
    torch.save(saved, tmp_path / "jev_heads.pt")
    restored.load_jev_heads(tmp_path)
    assert restored.aux_thresholds == dict.fromkeys(HEAD_SPECS["aux"]["labels"], 0.5)
    saved["schema_sha256"] = "wrong"
    torch.save(saved, tmp_path / "jev_heads.pt")
    with pytest.raises(ValueError, match="schema"):
        restored.load_jev_heads(tmp_path)


@pytest.mark.parametrize("mixed", [False, True])
def test_gradient_masks(mixed):
    model = Qwen3VLMultiHeadJev(DummyBackbone(), 64)
    logits = model(torch.tensor([[1], [2]]))
    logits["aux"].retain_grad()
    targets = dict(state=torch.tensor([-100, -100]), mode=torch.tensor([3, 3]),
                   site=torch.tensor([3, 3]), aux=torch.ones(2, 4),
                   aux_mask=torch.tensor([[1, 0, 1, 0], [1, int(mixed), 0, 1]]))
    loss = model.compute_loss(logits, targets, label_smoothing=0.1)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits["aux"].grad[0, 1] == 0
    assert logits["aux"].grad[0, 3] == 0
    assert logits["aux"].grad[1, 2] == 0
    assert bool(logits["aux"].grad[1, 1]) == mixed
    assert bool(model.head_aux.weight.grad[1].abs().sum()) == mixed
    assert model.head_aux.weight.grad[2].abs().sum() and model.head_aux.weight.grad[3].abs().sum()
    assert model.head_mode.weight.grad.abs().sum() and model.task_queries.grad.abs().sum()
    assert model.head_state.weight.grad.abs().sum() == 0


def test_semantic_init_invalid_rows():
    model = Qwen3VLMultiHeadJev(DummyBackbone(), 64)
    tokenizer = SimpleNamespace(encode=lambda label, **kw: [] if label == "未断裂" else [0])
    audit = model.semantic_init_from_lm_head(torch.full((1, 64), torch.nan), tokenizer)
    assert audit["empty_tokens"] == ["未断裂"] and audit["has_nan"] and audit["initialized"] == 0


@pytest.mark.parametrize("bits,weights", [
    ([0], [1, .25, 1, 1]),
    ([1], [[1, .5, 1, 1]]),
    ([0, 1], [1, .25, 1, 1]),
    ([0, 1], [[1, .25, 1, 1], [1, .5, 1, 1]]),
])
def test_weighted_aux_loss_and_gradient(bits, weights):
    n = len(bits)
    logits = {h: torch.zeros(n, len(spec["labels"]), requires_grad=True) for h, spec in HEAD_SPECS.items()}
    targets = {h: torch.full((n,), -100) for h in ("state", "mode", "site")}
    targets.update(aux=torch.tensor([[1, bit, 0, 1] for bit in bits]),
                   aux_mask=torch.tensor([[1, 1, 0, 1]] * n))
    compute = Qwen3VLMultiHeadJev.compute_loss
    base = torch.autograd.grad(compute(logits, targets), logits["aux"])[0]
    loss = compute(logits, targets, aux_pos_weight=[1, 3, 1, 1], aux_sample_weight=weights)
    factors = torch.tensor(weights).expand(n, 4)[:, 1] * torch.tensor([3 if b else 1 for b in bits])
    torch.testing.assert_close(loss, .5 * torch.log(torch.tensor(2.)) * (2 + factors.mean()))
    loss.backward()
    grad = logits["aux"].grad
    torch.testing.assert_close(grad[:, 1], base[:, 1] * factors)
    assert torch.equal(grad[:, [0, 2, 3]], base[:, [0, 2, 3]])
    assert torch.count_nonzero(grad[:, 2]) == 0
    targets["aux_mask"][0, 1] = 0
    masked = compute(logits, targets, aux_pos_weight=[1, 3, 1, 1], aux_sample_weight=weights)
    masked_grad = torch.autograd.grad(masked, logits["aux"])[0]
    assert masked_grad[0, 1] == 0
    if n == 2:
        torch.testing.assert_close(masked_grad[1, 1], grad[1, 1] * 2)
