from copy import deepcopy

import pytest

from script.jev_cls.schema import HEAD_SPECS
from script.jev_sampling.plan import (BR, IN, UN, CLOCKS, CONFIGS, main_tick, plan,
                                      signature, sources)
from script.jev_sampling.replay import (PILOT, pilot_check, publish, read_source, validate_rows)
from script.jev_sampling.metrics import (aggregate, check_series, endpoint, holm, mcnemar, paired,
                                         source_metrics)
from script.jev_sampling.score import baseline
from script.jev_sampling.plan import CONF


def fixture():
    _, original = sources()["video_0001"]
    e = dict(original, duration_sec=10.2, t_frac_pre=9.0, t_frac_post=9.033333,
             video_anomaly_spans=[], state_unjudgeable_spans=[], t_necking_start=None)
    return e, list(plan(0, e, [round(i/30,6) for i in range(306)]))


def output(row, state=IN):
    logits = {h:[-1.]*len(spec["labels"]) for h,spec in HEAD_SPECS.items()}
    logits["state"][HEAD_SPECS["state"]["labels"].index(state)] = 2.
    return dict(row, origin=row["config"], run_id="id", token_sha256="hash", logits=logits,
                pixels="pixels")


def test_population():
    d = sources()
    assert len(d) == 87 and not {"video_0006","video_0079"} & d.keys()
    assert [sum(i==f for i,_ in d.values()) for f in range(3)] == [29]*3


def test_plan_clocks_and_phase():
    entry, rows = fixture()
    assert {r["config"] for r in rows if main_tick(r)} == CONFIGS.keys()
    for r in rows:
        assert len(set(r["frame_indices"])) == 16 and max(r["frame_timestamps"]) <= r["t_end"]
        if r["phase"]:
            assert r["config"] in {"M0","M6","M7","M8"} and r["phase"] == .25
            assert -1 <= r["t_end"]-entry["t_frac_post"] <= 1.5
    group = [r for r in rows if r["p1"] and r["t_end"] == 9.1]
    assert [r["clock"] for r in group] == CLOCKS and len({signature(r) for r in group}) == 4
    for r in group:
        assert r["frame_indices"] == group[0]["frame_indices"]
        assert r["reference"] == group[0]["reference"]
        assert r["targets"] == group[0]["targets"]
    assert group[1]["encoded"] == [60+t for t in group[0]["frame_timestamps"]]
    assert group[2]["encoded"][::15] == group[0]["encoded"][::15]
    assert group[3]["encoded"][-1] == 15/24
    main = [r for r in rows if main_tick(r) and r["t_end"] == 9.1]
    assert all(r["reference"] == main[0]["reference"] for r in main)
    assert len({tuple(r["frame_indices"]) for r in main}) >= 7


def test_resume_and_partial(tmp_path):
    _, plan_rows = fixture()
    specs = [r for r in plan_rows if main_tick(r) and r["config"] == "M0"]
    saved = [output(r) for r in specs]
    folder = tmp_path.resolve()/"source"
    publish(folder, saved, specs, "id")
    assert read_source(folder, specs, "id") == saved
    with pytest.raises(ValueError):
        read_source(folder, specs, "different-model")
    with pytest.raises(ValueError):
        publish(folder, saved, specs, "id")
    for bad in [saved[:-1], saved[1:], saved+[saved[-1]], saved[1:]+[saved[0]]]:
        with pytest.raises(ValueError):
            validate_rows(bad, specs, "id")
    (folder/"predictions.jsonl").write_text("[]")
    with pytest.raises(ValueError,match="checksum"):
        read_source(folder, specs, "id")


@pytest.mark.parametrize("field,value", [("recent_window_sec",1),("phase",.25),("clock","synthetic_24fps"),
                                         ("fold",1),("origin","M2"),("config","M5"),("reference",{}),
                                         ("frame_indices",[]),("encoded",[])])
def test_foreign(field,value):
    _, rows = fixture()
    spec = rows[0]
    with pytest.raises(ValueError):
        validate_rows([dict(output(spec), **{field:value})],[spec],"id")


def test_invalid_logits_and_alias():
    _, rows = fixture()
    spec = [r for r in rows if main_tick(r) and r["t_end"] == .6][:2]
    assert signature(spec[0]) == signature(spec[1])
    saved = [dict(output(r),origin="M0") for r in spec]
    validate_rows(saved,spec,"id")
    saved[1]["logits"]["aux"][0] += 0.05
    with pytest.raises(ValueError,match="aliased"):
        validate_rows(saved,spec,"id")
    saved[1]["logits"]["aux"][0] = float("nan")
    with pytest.raises(ValueError,match="bad aux"):
        validate_rows(saved,spec,"id")


def test_pilot_rejects_h2_only_change():
    s,times = PILOT[0]
    _,rows = fixture()
    seq = [output(dict(rows[0], source_id=s, t_end=t)) for t in times]
    old = {(s,r["t_end"]): deepcopy(r) for r in seq}
    for r in old.values():
        r["prediction"] = dict(state=dict(value=IN), mode=dict(value="韧性断裂"), site=dict(value="标距内"),
                               aux={k:dict(value="否") for k in HEAD_SPECS["aux"]["labels"]})
    assert pilot_check(seq,old,0)["n"] == 4
    seq[1]["logits"]["mode"][0] += .001
    with pytest.raises(ValueError,match="pilot mismatch"):
        pilot_check(seq,old,0)


def test_endpoints_and_masks():
    e, rows = fixture()
    seq = [output(r,BR if r["reference"]["state"] == BR else IN)
           for r in rows if main_tick(r) and r["config"]=="M0"]
    tf=e["t_frac_post"]
    assert endpoint(seq,tf)["transitions"] == 1
    i=next(i for i,r in enumerate(seq) if r["t_end"]>=tf)
    seq[i-1]=output(seq[i-1],UN)
    p=endpoint(seq,tf)
    assert p["transitions"] == 0 and p["det_05_no_prior_tick_fp"] == 1
    seq[i-1]=output(seq[i-1],BR)
    p=endpoint(seq,tf)
    assert p["det_05_no_prior_tick_fp"] == 0 and p["det_05"] == 1
    seq[i+1]=output(seq[i+1],IN)
    seq[0]=output(seq[0],BR)
    seq[1]=output(seq[1],BR)
    summary,_=source_metrics(seq,e)
    assert summary["reversals_adjacent"]==1 and summary["fp_ticks"]==3 and summary["fp_episodes"]==2
    assert aggregate([summary])["exact_detected"]==1
    assert source_metrics(seq[:i],e)[0]["no_post_opportunity"] == 1
    with pytest.raises(ValueError):
        check_series(seq[:3]+seq[4:])
    with pytest.raises(ValueError):
        check_series(seq+[dict(seq[-1],phase=.25)])
    seq[i-1]["reference"]["state"]=UN
    assert endpoint(seq,tf)["eligible_pair"]==0


def test_reference_not_targets():
    e, rows = fixture()
    seq = [output(r) for r in rows if main_tick(r) and r["config"]=="M0"]
    a = source_metrics(seq,e)
    for r in seq:
        r["targets"] = {}
    assert source_metrics(seq,e) == a


def test_statistics():
    assert mcnemar(0,0) == 1 and mcnemar(6,0) == .03125 and mcnemar(1,3) == .625
    assert holm([.1,.01,.04]) == pytest.approx([.1,.03,.08])
    a = {s:dict(fold=i,hit=h) for i,(s,h) in enumerate(zip("abc",[1,0,1]))}
    b = {s:dict(fold=i,hit=h) for i,(s,h) in enumerate(zip("abc",[0,1,0]))}
    p = paired(a,b,"hit")
    assert p["gain"]==2 and p["loss"]==1 and p["delta"]==p["lo"]==p["hi"]==1/3
    with pytest.raises(ValueError):
        paired(a,{"a":b["a"]},"hit")
    baseline(CONF["baseline_M0"])
    with pytest.raises(ValueError):
        baseline(dict(CONF["baseline_M0"],transitions=33))


def isolated_deployment(tmp_path):
    from script.jev_sampling.audit import EXPERIMENT_FILES
    from script.jev_sampling.plan import HERE, ROOT, compact, digest, load
    spec = load(HERE/"runtime.json")
    for rel in EXPERIMENT_FILES | spec["dependencies"].keys():
        (tmp_path/rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path/rel).write_bytes((ROOT/rel).read_bytes())
    spec["dependencies"] = {rel: digest(tmp_path/rel) for rel in spec["dependencies"]}
    lock = tmp_path/"script/jev_sampling/runtime.json"
    lock.write_text(compact(spec), encoding="utf-8")
    return spec["runtime"], digest(lock)


def test_forbidden_extra_never_opened(tmp_path, monkeypatch):
    from pathlib import Path
    from script.jev_sampling.audit import deployment
    runtime, lock = isolated_deployment(tmp_path)
    forbidden = tmp_path/"data/roi/videos/video_0006.mp4"
    forbidden.parent.mkdir(parents=True)
    forbidden.touch()
    original = Path.open
    def guarded(p, *a, **kw):
        assert p != forbidden
        return original(p, *a, **kw)
    monkeypatch.setattr(Path, "open", guarded)
    with pytest.raises(ValueError, match="deployment file set"):
        deployment(tmp_path, runtime, expected_lock_sha256=lock)


def test_pinned_runtime_before_pilot(tmp_path):
    from script.jev_sampling.audit import deployment
    runtime, lock = isolated_deployment(tmp_path)
    deployment(tmp_path, runtime, expected_lock_sha256=lock)
    with pytest.raises(ValueError, match="runtime drift"):
        deployment(tmp_path, dict(runtime, python="other"), expected_lock_sha256=lock)
    with pytest.raises(ValueError, match="runtime lock"):
        deployment(tmp_path, runtime)
    path = tmp_path/"script/jev_cls/runtime.py"
    path.write_bytes(path.read_bytes() + b"# tampered")
    with pytest.raises(ValueError, match="dependency drift"):
        deployment(tmp_path, runtime, expected_lock_sha256=lock)


def test_range_upper_separate_from_exact():
    f,e = sources()["video_0024"]
    pts = [round(i/30,6) for i in range(e["total_frames"])]
    seq = [output(r,BR if r["t_end"] == 33.1 else IN) for r in plan(f,e,pts)
           if r["config"] == "M0" and main_tick(r)]
    r = source_metrics(seq,e)[0]
    assert r["range_opportunity_05"] == r["range_opportunity_1"] == 1
    assert r["range_detected"] == r["range_det_05"] == r["range_det_1"] == 1
    assert r["det_05"] == r["det_1"] == r["exact"] == r["eligible_pair"] == 0
    assert aggregate([r])["range_median_delay"] == pytest.approx(.233333)


def test_fallback_history():
    e,rows = fixture()
    first = [output(r) for r in rows if main_tick(r) and r["t_end"] == .6]
    r = source_metrics(first[:1],e)[0]
    assert r["hist_gap"] is None and r["hist_gap_ticks"] == 0 and r["global_equivalent_ticks"] == 1
    assert aggregate([r])["gap_sources"] == 0
    assert first[1]["history_n"] == 16 and source_metrics(first[1:2],e)[0]["hist_gap"] == pytest.approx(.04)
