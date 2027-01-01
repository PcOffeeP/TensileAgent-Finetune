import os
from collections import Counter
from threading import Event, Thread
import inspect

import pytest

from script.jev_dual import worker
from script.jev_sampling import replay
from script.jev_sampling.plan import sources


def test_no_repeated_owner_even_if_stalled():
    entries=sources()
    done=worker.order(entries)[:2]
    owner=worker.partition(entries,done,{s:e["duration_sec"] for s,(_,e) in entries.items()})
    calls=Counter(done)
    stalled=Event()
    release=Event()
    def run(d):
        for s in worker.assigned(owner,d):
            if d==1:
                stalled.set()
                release.wait(5)
            calls[s]+=1
    bg=Thread(target=run,args=(1,))
    bg.start()
    assert stalled.wait(3)
    run(0)
    assert all(calls[s]==int(owner[s]!=1) for s in entries)
    release.set()
    bg.join(3)
    assert calls == Counter(entries.keys())


def test_safe_boundary(tmp_path):
    names=["past","current","next"]
    target=worker.barrier(tmp_path,names,"current",["past"],500,2000,lambda:True)
    assert target.is_file()
    with pytest.raises(FileExistsError):
        worker.barrier(tmp_path,names,"current",["past"],500,2000,lambda:True)
    # Same branch as the primary loop: refuse before any prediction.
    with pytest.raises(ValueError,match="missing or symlink"):
        replay.read_source(target, [], worker.RID)
    with pytest.raises(ValueError,match="boundary"):
        worker.barrier(tmp_path,names,"current",["past"],1500,2000,lambda:True)
    with pytest.raises(ValueError,match="no active"):
        worker.barrier(tmp_path,names,"current",["past"],500,2000,lambda:False)


def test_frozen_matches_single():
    assert inspect.getsource(worker.frozen).replace("frozen(f,device)","frozen(f)").replace(
        "free(device)","gpu_free()").strip() == inspect.getsource(replay.frozen).strip()


@pytest.mark.parametrize("dev",[0,1])
def test_devices(monkeypatch,dev):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES",str(dev))
    token=worker.GPUS[dev]
    answers=[f"{token}, NVIDIA A40, 550.107.02, 1, 0","","%s, %s"%(os.getpid(),token)]
    monkeypatch.setattr(worker.subprocess,"check_output",lambda *a,**kw:answers.pop(0))
    assert worker.free(dev)[0]==token
    worker.physical(dev)
    with pytest.raises(ValueError,match="isolation"):
        worker.free(1-dev)
    answers.extend([f"{token}, NVIDIA A40, 550.107.02, 1, 0","222222"])
    with pytest.raises(ValueError,match="busy"):
        worker.free(dev)
    answers.append(f"{worker.GPUS[1-dev]}, NVIDIA A40, 550.107.02, 1, 0")
    with pytest.raises(ValueError,match="identity"):
        worker.free(dev)
    answers.append(f"{os.getpid()}, {worker.GPUS[1-dev]}")
    with pytest.raises(ValueError,match="process"):
        worker.physical(dev)


def test_interrupted_owner_blocks_before_restart(tmp_path):
    pred=tmp_path/"predictions"
    pred.mkdir()
    extra=tmp_path/"dual"
    extra.mkdir()
    cfg=dict(owner={"video_0001":0},prior={})
    forwards=[]
    def attempt():
        worker.reconcile(pred,extra,cfg)
        (extra/"gpu0-1.log").write_text("begin 0 0 video_0001 now\n")
        stage=pred/".partial-xyz"
        stage.mkdir()
        forwards.append("first")
        (stage/"predictions.jsonl").write_text("first\n")
    attempt()
    with pytest.raises(ValueError,match="partial"):
        attempt()
    assert forwards==["first"]
    empty=tmp_path/"empty"
    empty.mkdir()
    with pytest.raises(ValueError,match="unfinished"):
        worker.reconcile(empty,extra,cfg)


def test_second_source_conflict_before_decode(monkeypatch,tmp_path):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace())
    monkeypatch.setattr(worker,"PRED",tmp_path)
    monkeypatch.setattr(worker,"RID","id")
    monkeypatch.setattr(worker,"identity",lambda r:"id")
    monkeypatch.setattr(worker,"digest",lambda p:"test")
    monkeypatch.setattr(worker,"load",lambda p:{})
    names=["video_0001","video_0002"]
    monkeypatch.setattr(worker,"sources",lambda:{s:(0,{}) for s in names})
    for k in ("free","archived","probe","expected_rows","publish","read_source","seal","validate_worker"):
        monkeypatch.setattr(worker,k,lambda *a:None)
    monkeypatch.setattr(worker,"frozen",lambda *a:(1,1))
    monkeypatch.setattr(worker,"expected_rows",lambda *a:[1])
    decoded=[]
    monkeypatch.setattr(worker,"decode",lambda s,*a:decoded.append(s))
    monkeypatch.setattr(worker,"predict",lambda *a:[])
    mine=f"{os.getpid()}, {worker.GPUS[0]}"
    answers=[mine,mine+"\n99999999, "+worker.GPUS[0]]
    monkeypatch.setattr(worker.subprocess,"check_output",lambda *a,**kw:answers.pop(0))
    with pytest.raises(ValueError,match="another GPU process"):
        worker.consume(0,dict(run_id="id",worker_sha256="test",owner=dict.fromkeys(names,0)))
    assert decoded==names[:1]


def test_tables_missing_corrupt_or_wrong_pilot(tmp_path):
    import json
    folder=tmp_path/"results"
    folder.mkdir()
    pilot=tmp_path/"pilot.json"
    pilot.write_text("pilot")
    names=("summary","strata","sources","negative_bands","contrasts","interaction",
           "P1","P1_detail","P2","P2_detail","event_windows")
    tables=[folder/(n+".csv") for n in names]
    for p in tables:
        p.write_text(p.name)
    rec=dict(run_id=worker.RID,prediction_sha256={"s":"sha"},pilot=worker.digest(pilot),rows=2,
             main_forwards=1,table_sha256={p.name:worker.digest(p) for p in tables})
    (folder/"receipt.json").write_text(json.dumps(rec))
    def validate():
        worker.validate_tables(folder,pilot,dict(total=2,distinct=1),[dict(source="s",sha256="sha",rows=2)])
    validate()
    for p in tables:
        p.rename(tmp_path/p.name)
        with pytest.raises(ValueError,match="table set"):
            validate()
        p.write_text("bad")
        with pytest.raises(ValueError,match="score drift"):
            validate()
        (tmp_path/p.name).replace(p)
    pilot.write_text("wrong")
    with pytest.raises(ValueError,match="score drift"):
        validate()
