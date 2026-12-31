from contextlib import nullcontext
import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from script.jev_cls import train
from script.jev_cls.train import load_rows


def test_streaming_target_and_split_guard(tmp_path):
    path = tmp_path / "有 空格.jsonl"
    row = dict(material_type="金属", frames=["帧 1.png"], t_end=0.0, frame_timestamps=[0.0], targets=dict(
        head_state="未断裂", head_mode="无法判断", head_site="无法判断", head_aux=[0, 0, 0, 0], aux_mask=[1, 0, 1, 1]))
    def load(sid, split, **kw):
        path.write_text(json.dumps(dict(row, source_id=sid, **kw)), encoding="utf-8-sig")
        return load_rows(path, 0, split)
    good = load("video_0001", "val")[0]
    assert good["targets"]["site"] == 3 and good["frames"] == [tmp_path / "帧 1.png"]
    for sid, split in [("video_0001", "train"), ("video_0006", "val"), ("video_0010", "train")]:
        with pytest.raises(ValueError, match="forbidden"):
            load(sid, split)
    with pytest.raises(ValueError):
        load("video_0001", "val", source_video_id="video_0010")
    row["targets"]["aux_mask"] = [1, 1, 1, 1]
    assert load("video_0001", "val")[0]["targets"]["aux_mask"][1] == 1
    row["targets"]["head_aux"][1] = 1
    for mask in (0, 1):
        row["targets"]["aux_mask"][1] = mask
        with pytest.raises(ValueError, match="supervision"):
            load("video_0001", "val")
    # Wrong aux vector length (legacy 2-dim) must be rejected.
    row["targets"]["aux_mask"] = [1, 0]
    row["targets"]["head_aux"] = [0, 0]
    with pytest.raises(ValueError, match="supervision"):
        load("video_0001", "val")
    # Candidate belonging to sealed test source video_0010 must be rejected even if source_id claims train source.
    row["targets"]["aux_mask"] = [1, 0, 1, 1]
    row["targets"]["head_aux"] = [0, 0, 0, 0]
    matched = load("video_0002", "train", candidate_id="video_0002_unclamped_01")[0]
    assert matched["candidate_id"] == "video_0002_unclamped_01"
    with pytest.raises(ValueError, match="video_0010"):
        load("video_0002", "train", candidate_id="video_0010_pre_01")
    with pytest.raises(ValueError, match="unknown candidate_id"):
        load("video_0002", "train", candidate_id="video_0002_unclamped_01 ")
    # Missing required frame_timestamps or t_end must be rejected (no silent 24 fps fallback).
    no_ts = {k: v for k, v in row.items() if k != "frame_timestamps"}
    path.write_text(json.dumps(dict(no_ts, source_id="video_0002")), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="frame_timestamps"):
        load_rows(path, 0, "train")
    no_end = {k: v for k, v in row.items() if k != "t_end"}
    path.write_text(json.dumps(dict(no_end, source_id="video_0002")), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="t_end"):
        load_rows(path, 0, "train")
    # Valid streaming prefix with timestamps <= t_end passes; timestamp > t_end is rejected.
    two_frames = dict(row, frames=["f0.png", "f1.png"])
    path.write_text(json.dumps(dict(two_frames, source_id="video_0002", t_end=1.0, frame_timestamps=[0.0, 1.0],
                                    targets=dict(row["targets"], is_pre_fracture_warning=True))), encoding="utf-8-sig")
    loaded = load_rows(path, 0, "train")[0]
    assert loaded["is_pre_fracture_warning"] is True
    path.write_text(json.dumps(dict(two_frames, source_id="video_0002", t_end=1.0, frame_timestamps=[0.0, 2.0])),
                    encoding="utf-8-sig")
    with pytest.raises(ValueError, match="exceeds t_end"):
        load_rows(path, 0, "train")


def test_missing_subvideo_manifest_rejects_candidate_rows_but_allows_source_only(tmp_path, monkeypatch):
    import script.jev_cls.train as train_mod

    monkeypatch.setattr(train_mod, "SUBVIDEO_MANIFEST", tmp_path / "missing_manifest.json")
    path = tmp_path / "rows.jsonl"
    base = dict(source_id="video_0002", material_type="金属", frames=["f0.png"], t_end=0.0, frame_timestamps=[0.0],
                targets=dict(head_state="未断裂", head_mode="无法判断", head_site="无法判断",
                             head_aux=[0, 0, 0, 0], aux_mask=[1, 0, 1, 1]))
    path.write_text(json.dumps(base), encoding="utf-8-sig")
    assert len(load_rows(path, 0, "train")) == 1
    path.write_text(json.dumps(dict(base, candidate_id="video_0010_pre_01")), encoding="utf-8-sig")
    with pytest.raises(FileNotFoundError, match="subvideo manifest missing"):
        load_rows(path, 0, "train")


def test_non_uniform_streaming_timestamps_preserved_in_processor_metadata(tmp_path):
    from PIL import Image
    from script.jev_cls.train import forward_row
    from script.streaming_data.sampler import sample_streaming_frame_indices

    indices = sample_streaming_frame_indices(240, 24.0)
    timestamps = [i / 24.0 for i in indices]
    frames = [Image.new("RGB", (32, 32), (10, 20, 30)) for _ in indices]
    names = []
    for k, img in enumerate(frames):
        name = f"f{k}.png"
        img.save(tmp_path / name)
        names.append(name)
    path = tmp_path / "stream.jsonl"
    path.write_text(json.dumps(dict(
        source_id="video_0002", material_type="金属", frames=names, t_end=10.0, frame_timestamps=timestamps,
        targets=dict(head_state="未断裂", head_mode="无法判断", head_site="无法判断",
                     head_aux=[0, 0, 0, 0], aux_mask=[1, 0, 1, 1]),
    )), encoding="utf-8-sig")
    loaded = load_rows(path, 0, "train")[0]
    captured = {}

    class _FakeBatch(dict):
        def to(self, device):
            return self

    def fake_processor(**kwargs):
        captured.update(kwargs)
        return _FakeBatch(kwargs)

    forward_row(lambda **kw: kw, fake_processor, loaded, "cpu")
    meta = captured["video_metadata"][0]
    expected_indices = [round(t * 1000000) for t in timestamps]
    assert meta["fps"] == 1000000
    assert meta["frames_indices"] == expected_indices
    assert meta["total_num_frames"] == expected_indices[-1] + 1


def run_cli(monkeypatch, out, *extra):
    root = out.parent
    monkeypatch.setattr(sys, "argv", ["train", "--model-path", str(root / "model"), "--fold", "0",
                                     "--train-jsonl", str(root / "train.jsonl"), "--val-jsonl", str(root / "val.jsonl"),
                                     "--output-dir", str(out), "--epochs", "2", *extra])
    train.main()


def test_output_guard_before_loading_or_writing(tmp_path, monkeypatch):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(target, target_is_directory=True)
    for path in (link, link / "child"):
        with pytest.raises(ValueError, match="symlink"):
            run_cli(monkeypatch, path)
    assert not list(target.iterdir())
    (target / "jev_heads.pt").write_bytes(b"old")
    with pytest.raises(ValueError, match="non-empty"):
        run_cli(monkeypatch, target)
    assert (target / "jev_heads.pt").read_bytes() == b"old"


@pytest.mark.parametrize("flag,value", [("--grad-accum-steps", "0"), ("--log-every", "0"),
                                        ("--max-grad-norm", "0"), ("--max-grad-norm", "nan"),
                                        ("--weight-decay", "-0.1"), ("--weight-decay", "inf"),
                                        ("--non-composite-delam-weight", "0"), ("--non-composite-delam-weight", "1.1"),
                                        ("--delam-pos-weight", "0"), ("--delam-pos-weight", "nan"),
                                        ("--delam-pos-weight", "inf")])
def test_invalid_training_options(tmp_path, monkeypatch, flag, value):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, tmp_path / "out", flag, value)
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    targets = dict(state=0, mode=3, site=3, aux=[0]*4, aux_mask=[1, 0, 1, 1], is_pre_fracture_warning=False)
    row = dict(fold="fold_0", recent_k=4, stage="pre", t_end=1.0, frame_timestamps=[0.5],
               frames=["f.png"], material_type="金属", targets=targets, authoritative_mode="脆性断裂",
               t_frac_post=2.0, review_override=True)
    for split, sid, n in (("train", "video_0002", 3), ("val", "video_0001", 2)):
        (tmp_path / f"{split}.jsonl").write_text((json.dumps(dict(row, source_id=sid)) + "\n") * n)

    model, body, head, opt = Mock(), Mock(), Mock(), Mock()
    model.temperatures = {}
    model.aux_thresholds = {}
    model.to.return_value = model
    model.named_parameters.return_value = [("backbone.lora", body), ("head", head)]
    events = []
    run = SimpleNamespace(model=model, body=body, opt=opt, events=events, states=[0, 1], norm=0.8)
    run.val_logits = lambda epoch, row: {}

    class Loss:
        def __truediv__(self, divisor):
            return SimpleNamespace(backward=lambda: events.append(("backward", divisor)),
                                   detach=lambda: 6.0 / divisor)

    model.compute_loss.return_value = Loss()
    body.requires_grad_.side_effect = lambda flag: setattr(body, "active", flag)

    def forward(model, processor, row, device):
        if row["source_id"] == "video_0002":
            assert model.train.call_count == model.eval.call_count + 1
            events.append(("forward", body.active))
            return {}
        assert model.train.call_count == model.eval.call_count
        epoch = model.eval.call_count
        state = run.states[epoch - 1]
        vectors = dict(state=np.eye(3)[state] * epoch, mode=np.eye(4)[3], site=np.eye(4)[3], aux=np.zeros(4))
        vectors.update(run.val_logits(epoch, row))
        result = {}
        for h, values in vectors.items():
            tensor = Mock()
            tensor.float.return_value.cpu.return_value.numpy.return_value = values.astype(np.float32)
            result[h] = [tensor]
        return result

    def save(path):
        assert body.active
        (path / "adapter").mkdir(exist_ok=True)
        for f in ("adapter/adapter_model.safetensors", "jev_heads.pt"):
            (path / f).write_text(str(model.eval.call_count))

    def adam(groups, weight_decay):
        opt.param_groups = groups
        run.decay = weight_decay
        return opt

    def clip(params, max_norm):
        assert list(params) == [body, head]
        events.append(("clip", max_norm))
        return run.norm

    model.save_jev_artifact.side_effect = save
    opt.step.side_effect = lambda: events.append("step")
    opt.zero_grad.side_effect = lambda set_to_none: events.append(("zero", set_to_none))
    torch = Mock()
    torch.inference_mode = nullcontext
    torch.optim.AdamW.side_effect = adam
    torch.nn.utils.clip_grad_norm_.side_effect = clip
    torch.cuda.max_memory_allocated.return_value = 2**20
    torch.cuda.max_memory_reserved.return_value = 2**21
    run.torch = torch
    factory = Mock()
    factory.from_pretrained_qwen3_vl.return_value = model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoProcessor=Mock()))
    monkeypatch.setitem(sys.modules, "script.jev_cls.model", SimpleNamespace(Qwen3VLMultiHeadJev=factory))
    monkeypatch.setattr(train, "forward_row", forward)
    return run


@pytest.mark.parametrize("states,best", [([0, 1], 1), ([0, 0], 1), ([1, 0], 2)])
def test_best_epoch_artifacts_and_accumulation(tmp_path, monkeypatch, fake_run, states, best, capsys):
    run = fake_run
    run.states = states
    out = tmp_path / "out"
    out.mkdir()
    run_cli(monkeypatch, out, "--grad-accum-steps", "2", "--log-every", "1", "--seed", "71",
            "--weight-decay", "0.03", "--max-grad-norm", "2.5")
    assert run.model.train.call_count == run.model.eval.call_count == 2
    run.torch.manual_seed.assert_called_once_with(71)
    run.torch.cuda.manual_seed_all.assert_called_once_with(71)
    assert run.decay == 0.03
    expected = []
    for update, size in enumerate([2, 1, 2, 1]):
        expected += [("forward", update >= 1), ("backward", size)] * size
        expected += [("clip", 2.5), "step", ("zero", True)]
    assert run.events == expected
    assert run.model.save_jev_artifact.call_args_list == [call(out)] * best
    for f in ("adapter/adapter_model.safetensors", "jev_heads.pt"):
        assert (out / f).read_text() == str(best)
    report = json.loads((out / "validation.json").read_text())
    assert report["best_epoch"] == best and report["in_sample_calibration"] is True
    assert report["qualified_best_epoch"] is None and report["site_diagnostics"]["n"] == 0
    assert report["aux_auroc"] == {"视频异常": None, "界面分离": None, "界面分离_all": None}
    assert report["selection_score"] == report["uncalibrated_state_macro_f1"] == report["metrics"]["state"]["macro_f1"] == 1
    assert [e["selection_score"] for e in report["epoch_metrics"]] == [1 - s for s in states]
    assert report["calibration"]["aux"]["temperature"] == [1.0] * 4
    assert isinstance(report["calibration"]["state"]["temperature"], float)
    predictions = [json.loads(line) for line in (out / "val_predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 2
    for p in predictions:
        assert "frames" not in p and p["targets"]["aux_mask"] == [1, 0, 1, 1]
        assert p["review_override"] and p["is_pre_fracture_warning"] is False
        assert p["logits"]["state"] == [best, 0, 0] and p["prediction"]["state"]["value"] == "未断裂"
        assert p["fold"] == "fold_0" and p["recent_k"] == 4 and p["frame_timestamps"] == [0.5]
        for h, stats in report["calibration"].items():
            assert p["probs"][h] == pytest.approx(train.probabilities(h, p["logits"][h], stats["temperature"]))
    log = (out / "trainer_log.jsonl").read_text()
    assert capsys.readouterr().out == log
    entries = [json.loads(line) for line in log.splitlines()]
    assert [e["sample_step"] for e in entries] == [2, 3, 5, 6]
    assert [e["update_step"] for e in entries] == [1, 2, 3, 4]
    assert [e["lora_active"] for e in entries] == [False, True, True, True]
    assert [e["lora_lr"] for e in entries] == [0, 1e-4, 1e-4, 1e-4]
    assert [e["head_lr"] for e in entries] == [5e-4] * 4
    assert all(e["loss"] == 6 and e["grad_norm"] == 0.8 for e in entries)
    assert entries[-1]["eta_s"] == 0
    meta = json.loads((out / "train_meta.json").read_text())
    assert meta["best_epoch"] == best and meta["best_selection_score"] == 1
    assert meta["hyperparams"]["non_composite_delam_weight"] == meta["hyperparams"]["delam_pos_weight"] == 1
    assert meta["hyperparams"]["delam_scale_to_baseline"] is False
    assert meta["qualified_best_epoch"] is None and meta["hyperparams"]["lr_schedule"] == "constant"
    assert meta["peak_alloc_mib"] == 1 and meta["peak_reserved_mib"] == 2
    assert meta["hyperparams"]["seed"] == 71 and meta["dtype"] == "bfloat16" and meta["fold"] == 0
    for split, n in (("train", 3), ("val", 2)):
        path = tmp_path / f"{split}.jsonl"
        assert meta[f"{split}_jsonl"] == dict(path=str(path.resolve()), n=n,
                                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("warmup,epochs,accum,frozen", [(0, 2, 1, 0), (0.3, 2, 1, 1), (1, 2, 1, 6),
                                                       (0, 1, 3, 0), (0.5, 1, 2, 1)])
def test_cosine_optimizer_and_log(tmp_path, monkeypatch, fake_run, warmup, epochs, accum, frozen):
    out = tmp_path / "out"
    applied = []
    fake_run.opt.step.side_effect = lambda: applied.append([g["lr"] for g in fake_run.opt.param_groups])
    run_cli(monkeypatch, out, "--lr-schedule", "cosine", "--head-warmup-ratio", str(warmup),
            "--epochs", str(epochs), "--grad-accum-steps", str(accum), "--log-every", "1",
            "--lora-lr", "0.002", "--head-lr", "0.003")
    entries = [json.loads(line) for line in (out / "trainer_log.jsonl").read_text().splitlines()]
    assert applied == [[e["lora_lr"], e["head_lr"]] for e in entries]
    total = epochs * ((3 + accum - 1) // accum)
    assert len(entries) == total
    assert [e["lora_active"] for e in entries] == [i >= frozen for i in range(total)]
    for index, base, start in [(0, 0.002, frozen), (1, 0.003, 0)]:
        rates = [step[index] for step in applied]
        assert rates[:start] == [0.0] * start
        expected = base * (0.55 + 0.45 * np.cos(np.linspace(0, np.pi, total - start)))
        assert rates[start:] == pytest.approx(expected)
        assert all(a >= b for a, b in zip(rates[start:], rates[start + 1:]))


@pytest.mark.parametrize("qualifies", [True, False])
def test_site_gate_selects_matching_artifacts(tmp_path, monkeypatch, fake_run, qualifies):
    val = tmp_path / "val.jsonl"
    rows = [json.loads(line) for line in val.read_text().splitlines()]
    for site, r in enumerate(rows):
        r["targets"].update(state=1, site=site)
    val.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fake_run.states = [1, 0, 1]

    def site_logits(epoch, row):
        pred = row["targets"]["site"] if qualifies and epoch == 2 else (3 if epoch == 1 else 0)
        return dict(site=np.eye(4)[pred] * epoch)

    fake_run.val_logits = site_logits
    out = tmp_path / "out"
    run_cli(monkeypatch, out, "--epochs", "3")
    best = 2 if qualifies else 1
    for f in ("adapter/adapter_model.safetensors", "jev_heads.pt"):
        assert (out / f).read_text() == str(best)
    report = json.loads((out / "validation.json").read_text())
    meta = json.loads((out / "train_meta.json").read_text())
    assert report["best_epoch"] == meta["best_epoch"] == best
    assert report["qualified_best_epoch"] == meta["qualified_best_epoch"] == (2 if qualifies else None)
    assert report["selection_score"] == meta["best_selection_score"] == (0 if qualifies else 1)
    history = report["epoch_metrics"]
    assert [e["epoch"] for e in history] == [1, 2, 3]
    assert [e["selection_score"] for e in history] == [1, 0, 1]
    assert [e["site_gate_passed"] for e in history] == [False, qualifies, False]
    assert all(e["site_diagnostics"]["n"] == 2 for e in history)
    assert history[1]["site_diagnostics"]["logit_std"] == ([1, 1, 0, 0] if qualifies else [0] * 4)
    for key in ("metrics", "site_diagnostics", "site_gate_passed", "aux_auroc"):
        assert report[key] == history[best - 1][key]
    predictions = [json.loads(line) for line in (out / "val_predictions.jsonl").read_text().splitlines()]
    assert [p["logits"]["state"] for p in predictions] == [[2, 0, 0] if qualifies else [0, 1, 0]] * 2
    assert [p["prediction"]["site"]["value"] for p in predictions] == (
        ["标距内", "标距外非根部"] if qualifies else ["无法判断"] * 2)


def test_validate_empty_diagnostics(fake_run):
    report, predictions = train.validate(fake_run.model, None, [], "cpu")
    assert predictions == [] and report["site_diagnostics"]["logit_std"] == []
    assert report["site_gate_passed"] is False and report["aux_auroc"] == {"视频异常": None, "界面分离": None, "界面分离_all": None}


def test_validate_aux_auroc_uses_masked_raw_logits(tmp_path, fake_run):
    template = load_rows(tmp_path / "val.jsonl", 0, "val")[0]
    rows = []
    for composite, target, mask, scores in [(True, 0, 1, [1000, 1001]), (True, 1, 1, [1001, 1000]),
                                            (True, 1, 0, [-1, 2000]), (False, 0, 1, [1000, -1])]:
        targets = dict(template["targets"], aux=[target, target, 0, 0], aux_mask=[mask, mask, 1, 1])
        rows.append(dict(template, is_composite=composite, targets=targets, scores=scores))
    fake_run.val_logits = lambda epoch, row: dict(aux=np.array([*row["scores"], 0, 0]))
    fake_run.model.train()
    report, _ = train.validate(fake_run.model, None, rows, "cpu")
    assert report["aux_auroc"] == {"视频异常": 1.0, "界面分离": 0.0, "界面分离_all": 0.5}


@pytest.mark.parametrize("norm", [float("nan"), float("inf")])
def test_nonfinite_gradient_stops_before_step(tmp_path, monkeypatch, fake_run, norm):
    fake_run.norm = norm
    with pytest.raises(RuntimeError, match="non-finite gradient"):
        run_cli(monkeypatch, tmp_path / "out")
    fake_run.opt.step.assert_not_called()
    fake_run.model.save_jev_artifact.assert_not_called()


def test_masked_selection_fallback_and_full_warmup(tmp_path, monkeypatch, fake_run):
    val = tmp_path / "val.jsonl"
    row = json.loads(val.read_text().splitlines()[0])
    row["targets"]["state"] = -100
    val.write_text(json.dumps(row))
    out = tmp_path / "out"
    run_cli(monkeypatch, out, "--head-warmup-ratio", "1")
    report = json.loads((out / "validation.json").read_text())
    assert report["selection_score"] == -1.0 and report["uncalibrated_state_macro_f1"] is None
    assert report["best_epoch"] == 1
    fake_run.model.save_jev_artifact.assert_called_once_with(out)
    assert fake_run.events.count(("forward", False)) == 6
    assert fake_run.decay == 0.01
    fake_run.torch.manual_seed.assert_called_once_with(42)


def test_validate_no_prior_and_checkpoint_threshold(tmp_path, fake_run):
    row = load_rows(tmp_path / "val.jsonl", 0, "val")[0]
    row["targets"]["aux_mask"][1] = 1
    fake_run.val_logits = lambda epoch, r: dict(aux=np.array([0, r["score"], 0, 0]))
    fake_run.model.aux_thresholds = {"界面分离": 0.8}
    fake_run.model.train()
    report, preds = train.validate(fake_run.model, None, [dict(row, score=x) for x in (4, 1)], "cpu")
    assert [p["prediction"]["aux"]["界面分离"]["value"] for p in preds] == ["是", "否"]
    metrics = report["metrics"]
    assert metrics["delamination"]["n"] == 0
    assert metrics["delamination_all"]["fp"] == metrics["delamination_non_composite"]["fp"] == 1


def test_weighted_epoch_uses_only_valid_training_counts(tmp_path, monkeypatch, fake_run):
    path = tmp_path / "train.jsonl"
    template = json.loads(path.read_text().splitlines()[0])
    rows = []
    for mat, bit, mask in [("复材", 0, 1), ("复材", 1, 1), ("金属", 0, 1), ("金属", 0, 0), ("复材", 1, 0)]:
        targets = dict(template["targets"], aux=[0, bit, 0, 0], aux_mask=[1, mask, 1, 1])
        rows.append(dict(template, material_type=mat, targets=targets))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fake_run.torch.tensor.side_effect = lambda value, device: value
    out = tmp_path / "out"
    run_cli(monkeypatch, out, "--epochs", "1", "--video-anomaly-pos-weight", "2.5",
            "--delam-pos-weight", "3", "--non-composite-delam-weight", "0.25", "--delam-scale-to-baseline")
    params = json.loads((out / "train_meta.json").read_text())["hyperparams"]
    assert params["delam_scale_to_baseline"] is True and params["delam_pos_weight"] == 3
    assert params["video_anomaly_pos_weight"] == 2.5
    assert params["non_composite_delam_weight"] == 0.25
    calls = fake_run.model.compute_loss.call_args_list
    scale = 2 / (1 + 3 + 0.25)
    assert sorted(c.kwargs["aux_sample_weight"] for c in calls) == (
        [[1, scale * 0.25, 1, 1]] * 2 + [[1, scale, 1, 1]] * 3)
    assert all(c.kwargs["aux_pos_weight"] == [2.5, 3, 1, 1] for c in calls)
