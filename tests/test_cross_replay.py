"""CPU-only TA-36 replay contracts. No model imports or real media required."""
from contextlib import nullcontext
import csv
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from script.jev_cls import cross_replay as cr, runtime
from script.jev_cls.schema import HEAD_SPECS
from script.jev_sampling.plan import signature

CONFIGS = "M0:4:2.0,M5:4:1.0,M7:8:1.0"
TIMELINE = cr.ROOT / "data/streaming-timeline/dev-timeline-v2.json"
PTS = [round(i / 30, 6) for i in range(300)]


def entry(sid):
    return dict(source_id=sid, duration_sec=10., t_frac_pre=8.5, t_frac_post=8.533333, is_composite=False,
                source_state="发生断裂", material_type="金属", authoritative_mode="韧性断裂",
                authoritative_site="标距内")


def test_plans_and_dedup_key():
    e = entry("video_0001")
    cfg = cr.parse_configs(CONFIGS)
    rows = list(cr.plan(0, e, PTS, cfg, label_window_sec=2.))
    first = rows[:3]
    assert len({signature(r) for r in first}) == 1
    assert len({signature(r) for r in rows if r["t_end"] == 9.1}) == 3
    assert {r["config"] for r in rows if r["phase"]} == cfg.keys()
    for r in rows:
        assert r["frame_timestamps"] == [PTS[i] for i in r["frame_indices"]]
        assert len(set(r["frame_indices"])) == 16 and r["frame_timestamps"][-1] <= r["t_end"]
        assert r["label_window_sec"] == 2 and "targets" in r
        if r["phase"]:
            assert r["phase"] == .25 and 7.533333 <= r["t_end"] <= 10
    for key, val in (("phase", .25), ("t_end", .7), ("frame_indices", [1]), ("frame_timestamps", [.2])):
        assert signature(first[0]) != signature(dict(first[0], **{key: val}))
    intact = dict(e, t_frac_pre=None, t_frac_post=None, source_state="未断裂")
    assert all(not r["phase"] and "targets" not in r for r in cr.plan(0, intact, PTS, cfg))


@pytest.mark.parametrize("sid,reason", [("video_0005", "frozen test"), ("video_0006", "DEC-007"),
                                        ("video_0079", "DEC-007"), ("veval_001", "forbidden"),
                                        ("video_0003", "held-out")])
def test_forbidden_before_media(sid, reason, monkeypatch):
    monkeypatch.setattr(cr, "_entries", lambda *a: pytest.fail("accessed source"))
    with pytest.raises(ValueError, match=reason):
        cr.dev_sources(TIMELINE, 0, [sid])


@pytest.mark.parametrize("cfg", ["x:4:2,x:8:1", "x:16:1", "x:4:nan", "x:4:-1", ":4:1"])
def test_bad_configs(cfg):
    with pytest.raises(ValueError):
        cr.parse_configs(cfg)


def test_passthrough_decode(tmp_path):
    path = tmp_path / "测试 视频.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=36x48:rate=10:duration=1",
                    "-c:v", "libx264", str(path)], check=True)
    frames = cr.decode_rgb(path, 36, 48, 10, [{"frame_indices": [0, 4, 9]}])
    assert set(frames) == {0, 4, 9} and frames[4].mode == "RGB" and frames[4].size == (36, 48)


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    sources = {}
    for f, sid in enumerate(("video_0001", "video_0003", "video_0040")):
        video = tmp_path / f"{sid}.mp4"
        video.write_bytes(sid.encode())
        media = dict(roi_sha256=cr.digest(video), roi_media=dict(timestamps=PTS, width=4, height=4))
        sources[sid] = (f, entry(sid), media)
    monkeypatch.setattr(cr, "dev_sources", lambda timeline, fold=None, selected=None:
                        {s: v for s, v in sources.items() if fold is None or v[0] == fold})
    monkeypatch.setattr(cr, "decode_rgb", lambda *a: {})

    class Model:
        def to(self, device):
            assert device == "cuda"
            return self

    def predict(model, train, rows, frames, rid):
        origins = {}
        for r in rows:
            origin = origins.setdefault(signature(r), r["config"])
            logits = {k: [-1.] * len(spec["labels"]) for k, spec in HEAD_SPECS.items()}
            hit = train != "M0_auto" and r["t_end"] >= 8.533333
            logits["state"][int(hit)] = 1.
            yield dict(r, logits=logits, run_id=rid, origin=origin, token_sha256="token")

    monkeypatch.setattr(cr, "load_checkpoint", lambda root: (Model(), root.parent.name))
    monkeypatch.setattr(cr, "predict", predict)
    args = ["--configs", CONFIGS, "--timeline", str(TIMELINE)]

    def infer(train, fold=0, *, checkpoint=None):
        root = checkpoint or (tmp_path / "models" / train / f"fold_{fold}")
        if not root.exists():
            (root / "adapter").mkdir(parents=True)
            (root / "train_meta.json").write_text(json.dumps({"fold": fold}), encoding="utf-8")
            (root / "jev_heads.pt").write_bytes(f"{train}-fold-{fold}".encode())
            (root / "adapter/adapter_model.safetensors").write_bytes(f"adapter-{train}-{fold}".encode())
        return cr.main(["infer", *args, "--train-id", train, "--fold", str(fold), "--checkpoint-dir", str(root),
                        "--roi-dir", str(tmp_path), "--label-window-sec", "2", "--output-dir", str(tmp_path / train)])
    return infer, args


def test_resume_binds_plan_model_and_roi(tmp_path, pilot, monkeypatch):
    infer, _ = pilot
    infer("M0_auto")
    monkeypatch.setattr(cr, "load_checkpoint", lambda *a: pytest.fail("reloaded model"))
    infer("M0_auto")
    pred = tmp_path / "M0_auto/predictions/video_0001/predictions.jsonl"
    pred.write_bytes(pred.read_bytes()[:-100])
    with pytest.raises(ValueError, match="checksum"):
        infer("M0_auto")
    (tmp_path / "video_0001.mp4").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="ROI drift"):
        infer("M0_auto")
    (tmp_path / "models/M0_auto/fold_0/jev_heads.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        infer("M0_auto")


def test_checkpoint_fold_and_cross_fold_weight_guards(tmp_path, pilot):
    infer, args = pilot
    missing_meta = tmp_path / "models/bad_missing"
    (missing_meta / "adapter").mkdir(parents=True)
    (missing_meta / "jev_heads.pt").write_bytes(b"h")
    (missing_meta / "adapter/adapter_model.safetensors").write_bytes(b"a")
    with pytest.raises(ValueError, match="missing train_meta"):
        infer("M0_auto", 0, checkpoint=missing_meta)
    (missing_meta / "train_meta.json").write_text(json.dumps({"fold": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="fold mismatch"):
        infer("M0_auto", 0, checkpoint=missing_meta)
    # Reusing the exact same (heads, adapter) weights across folds must be rejected by score().
    for f in range(3):
        root = tmp_path / "models/dup" / f"fold_{f}"
        (root / "adapter").mkdir(parents=True)
        (root / "train_meta.json").write_text(json.dumps({"fold": f}), encoding="utf-8")
        (root / "jev_heads.pt").write_bytes(b"same-heads")
        (root / "adapter/adapter_model.safetensors").write_bytes(b"same-adapter")
        infer("M0_auto", f, checkpoint=root)
    with pytest.raises(ValueError, match="duplicate fold checkpoint"):
        cr.main(["score", *args, "--output-dir", str(tmp_path / "dup_out"),
                 "--run", f"M0_auto={tmp_path / 'M0_auto/predictions'}"])


def table(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_score_all_cells_and_paired_contrasts(tmp_path, pilot):
    infer, args = pilot
    out = tmp_path / "评分 结果"
    score = ["score", *args, "--output-dir", str(out)]
    for name in ("M0_auto", "M5_auto", "M7_auto"):
        for f in range(3):
            infer(name, f)
        score.extend(["--run", f"{name}={tmp_path / name / 'predictions'}"])
    cr.main(score)
    summary = table(out, "summary")
    assert len(summary) == 9 and {r["sources"] for r in summary} == {"3"}
    assert {r["transitions"] for r in summary if r["train_id"] == "M5_auto"} == {"3"}
    assert len(table(out, "sources")) == 27
    assert {r["group"] for r in table(out, "strata")} == {"fold", "material", "event", "duration_class"}
    p2 = table(out, "P2")
    assert len(p2) == 18 and all(r["n"] == "3" and float(r["delta"]) == 0 for r in p2)
    comparisons = [r for r in table(out, "contrasts") if r["metric"] == "transitions"]
    assert len(comparisons) == 7
    assert {r["effect"] for r in comparisons} == {"diagonal", "retrain", "match"}
    first = comparisons[0]
    assert (first["a"], first["b"]) == ("M5_auto@M5", "M0_auto@M0")
    assert all(float(first[k]) == 1 for k in ("delta", "lo", "hi", "fold0_delta", "fold1_delta", "fold2_delta"))
    assert float(first["p"]) == .25 and float(first["holm"]) == 1.
    assert "M7_auto@M7" in (out / "report.md").read_text()
    # Feeding auto sources.csv directly as manual reference must fail closed.
    auto_ref = tmp_path / "auto_ref.csv"
    auto_ref.write_bytes(b"".join((out / "sources.csv").read_bytes().splitlines(keepends=True)[:10]))
    with pytest.raises(ValueError, match="conflicting reference train_id"):
        cr.main([*score[:score.index(str(out))], str(tmp_path / "bad_ref"), *score[score.index(str(out)) + 1:],
                 "--reference-sources-csv", str(auto_ref)])
    # An unverified CSV without train_id column must also fail closed.
    no_tid = tmp_path / "no_tid.csv"
    rows_src = table(out, "sources")[:9]
    fields_no_tid = [k for k in rows_src[0] if k != "train_id"]
    with no_tid.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fields_no_tid)
        w.writeheader()
        w.writerows([{k: r[k] for k in fields_no_tid} for r in rows_src])
    with pytest.raises(ValueError, match="unverified manual reference csv"):
        cr.main([*score[:score.index(str(out))], str(tmp_path / "bad_ref2"), *score[score.index(str(out)) + 1:],
                 "--reference-sources-csv", str(no_tid)])
    # Explicit M0_manual train_id rows are accepted.
    ref = tmp_path / "manual.csv"
    with ref.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, list(rows_src[0].keys()))
        w.writeheader()
        w.writerows([dict(r, train_id="M0_manual") for r in rows_src])
    more = tmp_path / "with_reference"
    score[score.index(str(out))] = str(more)
    cr.main([*score, "--reference-sources-csv", str(ref)])
    assert len([r for r in table(more, "summary") if r["train_id"] == "M0_manual"]) == 3
    score[score.index(str(more))] = str(tmp_path / "broken")
    (tmp_path / "M0_auto/predictions/video_0001").rename(tmp_path / "other")
    with pytest.raises(ValueError, match="shard set"):
        cr.main(score)


def test_real_manual_reference_matches_delivery():
    path = cr.ROOT / "docs/sft/runs/20270101-jev-v31-sampling/results"
    sources = {r["source_id"]: (int(r["fold"]),) for r in table(path, "sources")}
    rows = list(cr.references(path / "sources.csv", cr.parse_configs(CONFIGS), sources))
    original = {r["config"]: r for r in table(path, "summary")}
    for row in rows:
        for key in ("sources", "transitions", "fp_min_micro", "median_delay", "delam_f1", "first_ge3"):
            assert row[key] == pytest.approx(float(original[row["infer_config"]][key]))


def test_real_predict_deduplicates_and_rejects_bad_logits(monkeypatch):
    rows = list(cr.plan(0, entry("video_0001"), PTS, cr.parse_configs(CONFIGS)))[:3]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    batch = MagicMock()
    batch["input_ids"].tolist.return_value = [[1, 2]]
    batch.to.return_value = {}
    encode = MagicMock(return_value=batch)
    monkeypatch.setattr(runtime, "encode_video", encode)
    raw = {}
    for k, spec in HEAD_SPECS.items():
        n = len(spec["labels"])
        raw[k] = MagicMock(shape=(1, n))
        raw[k][0].float().cpu().tolist.return_value = [0.] * n
    model = MagicMock(return_value=raw)
    frames = dict.fromkeys(rows[0]["frame_indices"])
    result = list(cr.predict(model, None, rows, frames, "run"))
    assert len(result) == 3 and {r["origin"] for r in result} == {"M0"}
    assert model.call_count == encode.call_count == 1
    raw["state"][0].float().cpu().tolist.return_value[0] = float("inf")
    with pytest.raises(ValueError, match="bad state"):
        list(cr.predict(model, None, rows, frames, "run"))
    raw["state"].shape = (2, 3)
    with pytest.raises(ValueError, match="logit shape"):
        list(cr.predict(model, None, rows, frames, "run"))


def test_custom_cadence_and_window_normalize_false_alarms():
    cfg = cr.parse_configs("pilot:6:1.25")
    e = entry("video_0001")
    rows = list(cr.plan(0, e, PTS, cfg, step=.4, phase_offset=.2))
    assert {r["phase"] for r in rows} == {0., .2}
    seq = [r for r in rows if r["phase"] == 0]
    for r in seq:
        r["logits"] = {k: [0.] * len(v["labels"]) for k, v in HEAD_SPECS.items()}
    seq[0]["logits"]["state"][1] = 1.
    data, _ = cr.source_metrics(seq, e, configs=cfg, step=.4)
    expected = 60 / (.4 * data["negative_ticks"])
    assert data["fp_min"] == cr.aggregate([data], step=.4)["fp_min_micro"] == expected


def test_large_step_retains_prior_tick_for_p2_transitions():
    cfg = cr.parse_configs("M0:4:2.0")
    e = dict(entry("video_0001"), duration_sec=30., t_frac_pre=26.366667, t_frac_post=26.4)
    pts = [round(i / 30, 6) for i in range(901)]
    rows = list(cr.plan(0, e, pts, cfg, step=2., phase_offset=.25))
    lo, hi = cr.p2_window(e["t_frac_post"], e["duration_sec"], 2.)
    for phase in (0., .25):
        clip = [r for r in rows if r["phase"] == phase and lo <= r["t_end"] <= hi]
        for r in clip:
            logits = {k: [-1.] * len(v["labels"]) for k, v in HEAD_SPECS.items()}
            logits["state"][int(r["t_end"] >= e["t_frac_post"])] = 1.
            r["logits"] = logits
        ep = cr.endpoint(clip, e["t_frac_post"])
        assert ep["opportunity_05"] == 1 and ep["eligible_pair"] == 1 and ep["transitions"] == 1
