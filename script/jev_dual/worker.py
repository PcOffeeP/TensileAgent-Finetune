"""Source-boundary transfer and static, disjoint workers for the authorized A40 pair."""
from collections import Counter
import fcntl
import gc
import re
import os
from pathlib import Path
import subprocess
import sys
import time

from script.checks.output_guard import assert_safe_output_path
from script.jev_cls.schema import HEAD_SPECS
from script.jev_sampling.audit import archived, artifact, audit
from script.jev_sampling.plan import OUT, ROOT, probe, check, compact, digest, identity, load, main_tick, sources
from script.jev_sampling.replay import (decode, expected_rows, predict, publish, read_source, seal,
                                         validate_logits, verify_pilot)

RID = "4f34b71696f8ee10209e91af41400439f3fee4503e1f3e195488ebe6569a5af0"
GPUS = ["GPU-aa4a5b62-9422-8855-160e-e3a2e8e35812", "GPU-da110593-0368-41ac-c449-156bc924e2ba"]
EXTRA = OUT/"dual"
PRED = OUT/"predictions"


def free(device):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == str(device) and device in (0,1), "device isolation")
    args = ["nvidia-smi", "-i", str(device), "--format=csv,noheader,nounits"]
    info = subprocess.check_output(args+["--query-gpu=uuid,name,driver_version,memory.used,utilization.gpu"],
                                   text=True).strip().split(", ")
    check(info[:3] == [GPUS[device], "NVIDIA A40", "550.107.02"], "worker identity")
    jobs = subprocess.check_output(args+["--query-compute-apps=pid"], text=True).strip().splitlines()
    check(not (set(jobs)-{str(os.getpid())}) and int(info[3]) < 1500 and int(info[4]) == 0, "worker busy")
    return info[:3]


def physical(device):
    pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                    "--format=csv,noheader"], text=True).splitlines()
    check([v for v in pids if v.startswith(f"{os.getpid()}, ")] == [f"{os.getpid()}, {GPUS[device]}"], "GPU process")
    check([v for v in pids if v.split(",")[-1].strip()==GPUS[device]] ==
          [f"{os.getpid()}, {GPUS[device]}"],"another GPU process")


def frozen(f,device):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor
    from script.jev_cls.model import Qwen3VLMultiHeadJev

    free(device)
    check(torch.cuda.device_count() == 1, "device isolation")
    torch.manual_seed(20270101)
    root = artifact(f)
    saved = torch.load(root/"jev_heads.pt", map_location="cpu", weights_only=True)
    cfg = saved["config"]["pretrained"]
    model = Qwen3VLMultiHeadJev.from_pretrained_qwen3_vl(**cfg)
    model.load_jev_heads(root)
    adapter = model.backbone.language_model
    expected = load_file(root/"adapter/adapter_model.safetensors")
    actual = get_peft_model_state_dict(adapter, save_embedding_layers=False)
    check(expected.keys() == actual.keys() and expected and all(torch.equal(v, actual[k])
          for k, v in expected.items()), "adapter tensors")
    named = dict(model.named_parameters())
    check("task_queries" in saved["parameters"] and all(torch.equal(v, named[k])
          for k, v in saved["parameters"].items()), "task tensors")
    processor = AutoProcessor.from_pretrained(cfg["model_path"], local_files_only=True)
    model.eval().requires_grad_(False)
    free(device)
    return model.to("cuda"), processor


def compare(row, old):
    for k in ("fold", "source_id", "t_end", "end_frame", "step", "recent_k", "frame_indices", "frame_timestamps"):
        check(row[k] == old[k], f"worker M0 input {k}")
    errors = {}
    for r in (row, old):
        validate_logits(r["logits"])
    for h, spec in HEAD_SPECS.items():
        v = row["logits"][h]
        errors[h] = max(abs(x-y) for x,y in zip(v, old["logits"][h], strict=True))
        check(errors[h] <= 1e-5, f"worker M0 {h} drift")
        pred = old["prediction"][h]
        if h == "aux":
            check(all(pred[k]["value"] == ("是" if x>=0 else "否")
                      for k,x in zip(spec["labels"],v,strict=True)), "aux drift")
        else:
            check(pred["value"] == spec["labels"][v.index(max(v))], "class drift")
    return errors


def tagged(rows, worker, old, checks, device):
    for r in rows:
        if main_tick(r) and r["config"] == "M0" and len(checks) < 4:
            checks.append(compare(r, old[r["source_id"], r["t_end"]]))
        yield dict(r, device=GPUS[device], worker_id=worker)



def order(entries):
    return sorted(entries, key=lambda s:(entries[s][0],s))


def barrier(pred, names, current, completed, done, size, writing):
    check(names[:len(completed)] == completed and names[len(completed)] == current, "unexpected order")
    check(done > 0 and done % 500 == 0 and size-done >= 800, "too close to boundary")
    target = pred/names[len(completed)+1]
    check(writing() and not (pred/current).exists(), "no active source")
    with target.open("x") as fh:
        fh.write(compact(dict(run_id=RID, pid=1897093, after=current, target=target.name,
                              purpose="authorized handover at source boundary"))+"\n")
    check(writing() and not (pred/current).exists(), "unexpected source change")
    return target


def arm():
    proc = Path("/proc/1897093")
    check((OUT/"run.pid").read_text().strip()=="1897093" and (proc/"cwd").resolve() == ROOT
          and (proc/"cmdline").read_bytes().split(b"\0")[-3:-1] == [b"script.jev_sampling.replay", b"run"],
          "wrong job")
    check(identity(load(OUT/"manifest.json")) == RID, "wrong parent")
    lines = (OUT/"run.log").read_text().splitlines()
    match = re.fullmatch(r"(video_\d+) (\d+) / (\d+) \S+",lines[-1])
    check(match, "no stable active progress")
    s,n,total = match.groups()
    done = [x.split()[2] for x in lines if x.startswith("completed ")]
    check({p.name for p in PRED.iterdir() if not p.name.startswith(".")} == set(done), "foreign output")
    parts = list(PRED.glob(".partial-*"))
    check(len(parts)==1, "partial count")
    path = parts[0]/"predictions.jsonl"

    def writing():
        return (path.is_file() and any(p.resolve()==path for p in (proc/"fd").iterdir())
                and (OUT/"run.log").read_text().splitlines()[-1] == lines[-1])

    print("BARRIER",barrier(PRED,order(sources()),s,done,int(n),int(total),writing))


def partition(entries, completed, sizes):
    owner = dict.fromkeys(completed,-1)
    for f in range(3):
        loads = [0,0]
        ids = [s for s,(i,e) in entries.items() if i==f and s not in completed]
        for s in sorted(ids,key=lambda k:(-sizes[k],k)):
            device = int(loads[1] < loads[0])
            owner[s] = device
            loads[device] += sizes[s]
    check(owner.keys()==entries.keys() and set(owner.values()) == {-1,0,1},"partition")
    return owner


def assigned(owner, device):
    return [s for s in sorted(owner) if owner[s] == device]


def handoff(entries, videos, run):
    check(not Path("/proc/1897093").exists(),"original PID still active")
    lines = (OUT/"run.log").read_text().splitlines()
    done = [line.split()[2] for line in lines if line.startswith("completed ")]
    names = order(entries)
    check(done and names[:len(done)] == done, "original prefix")
    target = names[len(done)]
    gate = PRED/target
    receipt = EXTRA/"handover.json"
    marker = receipt if receipt.exists() else gate
    check(marker.is_file() and not marker.is_symlink() and
          load(marker) == dict(run_id=RID,pid=1897093,after=done[-1],target=target,
                               purpose="authorized handover at source boundary"),"marker")
    check(lines[-1] == f"ValueError: missing or symlink {gate}/predictions.jsonl", "not boundary exit")
    old = {}
    for s in done:
        read_source(PRED/s,expected_rows(s,entries,videos,run),RID)
        old[s] = digest(PRED/s/"predictions.jsonl")
    if not receipt.exists():
        check({p.name for p in PRED.iterdir()} == set(done+[target]), "unexpected in-flight files")
        gate.rename(receipt)
    return old


def validate_worker(folder, rows, run_id, dev, old):
    check(all(r["device"]==GPUS[dev] and r["worker_id"]==run_id for r in rows), "worker tags")
    samples = [r for r in rows if main_tick(r) and r["config"]=="M0"][:4]
    checks = [compare(r,old[r["source_id"],r["t_end"]]) for r in samples]
    check(checks and all(max(x.values())<=1e-5 for x in checks), "worker sample")
    return dict(source=folder.name, gpu=dev, device=GPUS[dev], worker_id=run_id,
                sha256=digest(folder/"predictions.jsonl"), rows=len(rows), checks=checks)


def consume(device, cfg):
    import torch
    entries, worker = sources(),identity(cfg)
    run = load(OUT/"manifest.json")
    check(identity(run)==cfg["run_id"]==RID and digest(EXTRA/"worker.py")==cfg["worker_sha256"], "version")
    free(device)
    for f in range(3):
        old = archived(f)
        model = processor = None
        for s in assigned(cfg["owner"],device):
            if entries[s][0] != f:
                continue
            folder = PRED/s
            t0 = time.monotonic()
            video = probe(s,entries[s][1])
            expected = expected_rows(s,entries,{s:video},run)
            if not folder.exists():
                if model is None:
                    model,processor = frozen(f,device)
                physical(device)
                print("begin",device,f,s,time.strftime("%FT%T"),flush=True)
                frames = decode(s,video,expected)
                checks = []
                stream = tagged(predict(model,processor,expected,frames,RID),worker,old,checks,device)
                publish(folder,stream,expected,RID)
                del frames
                print("completed",f,s,len(expected),round(time.monotonic()-t0,2),time.strftime("%FT%T"),flush=True)
            rows = read_source(folder,expected,RID)
            seal(EXTRA/f"{s}.json",validate_worker(folder,rows,worker,device,old),True)
        del model,processor
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(3)
    print("DONE",device,flush=True)


def reconcile(pred, extra, cfg):
    published = {p.name for p in pred.iterdir()}
    check(published <= cfg["owner"].keys() and cfg["prior"].keys() <= published,
          "partial or unrecognized prediction")
    starts, ends = {}, {}
    for path in extra.glob("gpu*-*.log"):
        device=int(path.name.split("-")[0][3:])
        for line in path.read_text().splitlines():
            if line.startswith(("begin ", "completed ")):
                fields=line.split()
                start=fields[0]=="begin"
                s=fields[3 if start else 2]
                log=starts if start else ends
                check(s not in log and cfg["owner"].get(s)==device and device in (0,1),
                      "duplicate or foreign claim")
                check((start and int(fields[1])==device) or (not start and s in starts),"log order")
                log[s]=device
    new=published-cfg["prior"].keys()
    check(starts==ends and starts.keys()==new,"unfinished claim")
    check({p.stem for p in extra.glob("video_*.json")}==new,"receipt set")
    return published


def validate_tables(results,pilot,run,records):
    expected={name+".csv" for name in ("summary","strata","sources","negative_bands","contrasts",
              "interaction","P1","P1_detail","P2","P2_detail","event_windows")}
    check(not results.is_symlink() and {p.name for p in results.iterdir()}==expected|{"receipt.json"},
          "table set")
    receipt=load(results/"receipt.json")
    check(receipt["run_id"]==RID and receipt["prediction_sha256"]=={r["source"]:r["sha256"] for r in records}
          and receipt["pilot"]==digest(pilot)
          and receipt["rows"]==sum(r["rows"] for r in records)==run["total"]
          and receipt["main_forwards"]==run["distinct"]
          and receipt["table_sha256"]=={p:digest(results/p) for p in expected},"score drift")


def verify_published(entries,run,videos,cfg,final):
    published=reconcile(PRED,EXTRA,cfg)
    check(not final or published==entries.keys(),"incomplete")
    records=[]
    archive=[archived(f) for f in range(3)]
    for s,(f,e) in entries.items():
        if s not in published:
            continue
        dev=cfg["owner"][s]
        folder=PRED/s
        rows=read_source(folder,expected_rows(s,entries,videos,run),RID)
        if dev==-1:
            h=digest(folder/"predictions.jsonl")
            check(h==cfg["prior"][s] and all("worker_id" not in r for r in rows),"legacy drift")
            record=dict(source=s,gpu=0,device=GPUS[0],sha256=h,rows=len(rows))
        else:
            record=validate_worker(folder,rows,identity(cfg),dev,archive[f])
            seal(EXTRA/f"{s}.json",record,False)
        records.append(dict(record,fold=f))
    return records


def accept(run,videos,cfg):
    records=verify_published(sources(),run,videos,cfg,True)
    check(sum(r["rows"] for r in records)==run["total"],"total")
    if not (OUT/"results").exists():
        from script.jev_sampling.score import score
        score(run,videos)
    validate_tables(OUT/"results",OUT/"pilot.json",run,records)
    seal(EXTRA/"devices.json",dict(run_id=RID,worker_id=identity(cfg),records=records),True)
    print("DUAL_OK",Counter(r["gpu"] for r in records),flush=True)


def coordinator(lock):
    check(not Path("/proc/1897093").exists(), "primary active")
    run,videos=audit()
    check(identity(run)==RID and run==load(OUT/"manifest.json"),"audit")
    seal(OUT/"pilot.json",dict(run_id=RID,checks=verify_pilot(run,videos)),False)
    entries=sources()
    prior=handoff(entries,videos,run)
    sizes={s:len(expected_rows(s,entries,videos,run)) for s in entries}
    owner=partition(entries,prior,sizes)
    cfg=dict(run_id=RID,prior=prior,owner=owner,devices=GPUS,worker_sha256=digest(EXTRA/"worker.py"))
    seal(EXTRA/"assignment.json",cfg,True)
    records=verify_published(entries,run,videos,cfg,False)
    if (OUT/"results").exists():
        check(len(records)==len(entries),"partial results")
        validate_tables(OUT/"results",OUT/"pilot.json",run,records)
    children=[]
    for d in (0,1):
        if all((PRED/s).is_dir() for s in assigned(owner,d)):
            continue
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(d))
        with (EXTRA/f"gpu{d}-{time.time_ns()}.log").open("x") as log:
            p=subprocess.Popen([sys.executable,"-Bu",str(EXTRA/"worker.py"),"child",str(d),str(lock.fileno()),identity(cfg)],
                               stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(lock.fileno(),))
        print("started",d,p.pid,len(assigned(owner,d)),flush=True)
        children.append(p)
    codes=[p.wait() for p in children]
    check(not any(codes),f"workers {codes}")
    accept(run,videos,cfg)


def main():
    check(ROOT == OUT/"code" and Path(__file__).resolve()==EXTRA/"worker.py"
          and os.environ.get("HF_HUB_OFFLINE")=="1","deployment")
    assert_safe_output_path(EXTRA)
    assert_safe_output_path(PRED)
    action=sys.argv[1]
    if action=="child":
        dev,fd=map(int,sys.argv[2:4])
        check(dev in (0,1) and os.path.samefile(fd,OUT/"job.lock"),"coordinator fd")
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (EXTRA/f"gpu{dev}.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cfg=load(EXTRA/"assignment.json")
            check(identity(cfg)==sys.argv[4],"assignment drift")
            consume(dev,cfg)
    elif action=="arm":
        arm()
    else:
        check(action=="run" and os.environ.get("CUDA_VISIBLE_DEVICES")=="0","coordinator")
        with (OUT/"job.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            coordinator(lock)


if __name__=="__main__":
    main()
