"""Frozen live evaluation. Only the scoring routine sees whole-grid solutions."""
from hashlib import sha256 as digest
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup
from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from .choice import HERE, PREVIOUS, CONTROL, TIMED, models
from .execute import solve, SIZE, WIDTH

FILES = ("PROTOCOL.md","run.py","run.slurm","choice.py","execute.py","cohort.py",
         "cohort.json","ids.json.gz","../symbol_pairing/evidence/shared-cluster.json",
         "../adaptive_depth/roll.py","../adaptive_depth/schedule.py","../clocked_trials/trial.py",
         "../symbol_pairing/train.py","../symbol_pairing/model.py","../symbol_pairing/affinity.py")


def to_host(x):
    return x.cpu().numpy() if isinstance(x,torch.Tensor) else x


def summary(q,names,target):
    r = q["fork"]
    ids = r["rows"]
    data = {}
    if len(ids):
        fingerprint = digest(b"".join(to_host(r[k]).tobytes() for k in ("history","sites","digits"))).hexdigest()
    else:
        fingerprint = None
    for i,name in enumerate(names):
        y = dict(correct=(q["grid"][i]==target).all(1).astype(int).tolist(),
                 work=q["work"][i].tolist(),depth=q["depth"][i].tolist(),
                 digest=digest(q["grid"][i].tobytes()).hexdigest())
        for field in ("stop","winner","source"):
            y[field] = to_host(q[field][i]).astype(int).tolist()
        if len(ids):
            def exact(k):
                return (to_host(r[k][i])==target[ids]).all(1).astype(int).tolist()
            release = (to_host(r["release"][i])==target[ids,None,:]).all(2)
            y.update(before=exact("prior_grid"),after=exact("post_grid"),
                     release=release.astype(int).tolist(),action=r["action"][i].tolist(),
                     pre=r["prior_best"][i].tolist(),post=r["post_best"][i].tolist())
        data[name] = y
    return dict(policies=data,fork=ids.tolist(),history=fingerprint,calls=q["calls"],read=q["reader_rows"])


def wave(model,nets,x,target,index):
    # Score after each complete, label-free pass. No outcome enters any policy.
    rng = np.random.default_rng(17119+index)
    passes = [("all",CONTROL)]+[(k,(k,)) for k in TIMED]
    logs,timing = {},{}
    order = []
    for j in rng.permutation(len(passes)):
        key,names = passes[j]
        order.append(key)
        torch.cuda.synchronize()
        start = perf_counter()
        output = solve(model,x,names,nets)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        logs[key] = summary(output,names,target)
        timing[key] = dict(seconds=elapsed,calls=output["calls"],reader_rows=output["reader_rows"])
        del output
    merged = logs["all"]
    for k in TIMED:
        if k=="single":
            continue
        direct = logs[k]
        assert direct["history"]==merged["history"] and direct["fork"]==merged["fork"],(index,k,"prefix")
        for field,v in direct["policies"][k].items():
            assert v==merged["policies"][k][field],(index,k,field)
    merged["policies"]["single"] = logs["single"]["policies"]["single"]
    return dict(wave=index,timing=timing,order=order,parity=True,**merged)


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    meta = json.loads((HERE/"cohort.json").read_text())
    assert sha256(a.fresh)==meta["sha"] and sha256(HERE/"ids.json.gz")==meta["ids"]
    assert sha256(a.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    model,base = setup(a)
    nets = models()
    with np.load(a.fresh,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        x,y = io["x"],io["y"]
    assert len(x)==len(y)==48*SIZE and x.shape==(48*SIZE,81)
    # Exercise both execution paths with existing calibration inputs, outside timing.
    warm = base["cal_x"][:WIDTH]
    warm_calls = sum(solve(model,warm,arms,nets)["calls"] for arms in (CONTROL,("single",)))
    record = dict(shard=a.mode,checkpoint=sha256(a.weights),source=meta["sha"],warm_calls=warm_calls,
                  sources={k:sha256(HERE/k) for k in FILES},device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),waves=[])
    for j in range(12*a.mode,12*(a.mode+1)):
        sl = slice(j*SIZE,(j+1)*SIZE)
        row = wave(model,nets,x[sl],y[sl],j)
        record["waves"].append(row)
        print("parity",j,"elapsed",round(perf_counter()-start,1),flush=True)
    record.update(peak_cuda=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start)
    file = a.out/"live.json.gz"
    file.write_bytes(gzip.compress(json.dumps(record,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
