"""A fresh full-budget comparison, internal to the training-file source."""
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.decision_stability.model import sha256
from experiments.recurrent_repair.evaluate import binary, signature, timed
from experiments.consequence_reader.common import args, sources, init, read, B, HERE as OLD
from experiments.consequence_reader.evaluate import EXTRA, readers, charges as previous_cost
from experiments.consequence_reader.policy import solve as previous
from .policy import solve, JOINT, SPECIAL, ALL, END, rule, pad

HERE = Path(__file__).parent
BASE = "b6d00f71530bb18b7f8d37bf4a5d3a8d48327cdb"
FILES = ("__init__.py","LOCK.md","balance.py","inputs.py","cohort.json","ids.json.gz",
         "prefix.py","policy.py","evaluate.py","run.slurm")
CORE = ("base","paired-101","keep-101","proxy-101","live-101",*SPECIAL)
OTHER = tuple(k for k in JOINT if k not in CORE)


def provenance():
    return {**{"../consequence_reader/"+k:v for k,v in sources(EXTRA).items()},
            **{k:sha256(HERE/k) for k in FILES}}


def fresh(a,base):
    spec = json.loads((HERE/"cohort.json").read_text())
    assert spec["generator"]==sha256(HERE/"inputs.py")
    assert spec["ids"]==sha256(HERE/"ids.json.gz")
    assert spec["effects"]==sha256(OLD/"cohort.json")
    path = a.fresh/"revisit.npz"
    assert sha256(path)==spec["files"]["revisit"]
    with np.load(path,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))["revisit"]
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        x,y = io["x"],io["y"]
    assert x.shape==y.shape==(81920,81) and np.all((x==1)|(x==y))
    return x,y


def charges(work,k):
    underlying = "frozen" if k in ("parallel","both") else "serial"
    t = previous_cost(work,underlying)
    first,how = rule(k)
    n = np.asarray(work)
    if how=="other":
        size = int((n>=END).sum())
        t["prior"] += size
        t["padded_prior"] += pad(size)
    if first!="frozen" or how.startswith("paired-"):
        t["correction"] = int((n>=(18 if first!="frozen" else END)).sum())
        t["padded_correction"] = pad(t["correction"])
    return t


def parity(q,r,key):
    i = JOINT.index(key)
    for k in ("ids","first","second","perm"):
        assert np.array_equal(q[k],r[k])
    for k in ("raw","prior"):
        assert torch.equal(q[k],r[k])
    for k in q["obs"]:
        assert torch.equal(q["obs"][k],r["obs"][k])
    for k in ("trial","val","cand","post","best"):
        assert torch.equal(q[k][i],r[k][0]),(key,k)
    for k in ("work","grid"):
        assert np.array_equal(q[k][i],r[k][0]),(key,k)
    assert (key in q["visits"])==(key in r["visits"])
    for k,v in q["visits"].get(key,{}).items():
        other = r["visits"][key][k]
        assert np.array_equal(v,other) if k=="ids" else torch.equal(v,other),(key,k)


def historical(q,old):
    for k in ("grid","work","ids"):
        assert np.array_equal(q[k],old[k]),k
    for k in ("raw","trial","best","val","cand","post","prior"):
        assert torch.equal(q[k],old[k]),k
    for k in q["obs"]:
        assert torch.equal(q["obs"][k],old["obs"][k])


def verify(q):
    # A cached state must reproduce the exact copy outputs seen earlier for
    # those same inputs under another policy, before selection or retirement.
    for name in JOINT:
        how = rule(name)[1]
        if how not in ("return","live") and not how.startswith("paired-"):
            continue
        direct = "base" if how in ("return","live") else how
        reference = JOINT.index(direct)
        v = q["visits"].get(name)
        if v is None:
            continue
        loc = np.searchsorted(q["ids"],v["ids"])
        assert torch.equal(q["trial"][reference,loc],v["edit"])
        if how!="live":
            assert torch.equal(q["cand"][reference,loc],v["answer"])
            assert torch.equal(q["val"][reference,loc],v["strength"])
    for s in (101,151,211):
        for keys in (["keep-"+str(s),"paired-"+str(s),"live-"+str(s)],
                     ["plain-"+str(s),"proxy-"+str(s)],["base","rotate","reverse-"+str(s)]):
            ix = [JOINT.index(k) for k in keys]
            for i,k in zip(ix[1:],keys[1:],strict=True):
                for f in ("trial","val","cand","post"):
                    assert torch.equal(q[f][ix[0]],q[f][i])
                assert np.array_equal(q["work"][ix[0]].clip(max=END),q["work"][i].clip(max=END))
                if keys[0] in q["visits"]:
                    left,right = [q["visits"][t] for t in (keys[0],k)]
                    assert torch.equal(left["before"],right["before"])
                    assert np.array_equal(left["ids"],right["ids"])


def results(q,y,names):
    ids = q["ids"]
    def cpu(v):
        return v.cpu().numpy()
    def exact(grid,target):
        return binary((cpu(grid)==target).all(-1))
    records = {}
    for i,k in enumerate(names):
        record = dict(correct=binary((q["grid"][i]==y).all(1)),
                      work=q["work"][i].tolist(),grid=signature(q["grid"][i]),
                      proposal=signature(cpu(q["trial"][i])),
                      early=exact(q["post"][i],y[ids]),
                      early_hit=exact(q["cand"][i],y[ids,None]),
                      late=None)
        if k in q["visits"]:
            v = q["visits"][k]
            r = v["ids"]
            repeat = (v["edit"][:,:,None]==v["early"][:,None]).all(-1).any(-1)
            record["late"] = dict(ids=r.tolist(),prior=exact(v["before"],y[r]),
                    edit=signature(cpu(v["edit"])),copies=signature(cpu(v["answer"])),
                    exact=exact(v["answer"],y[r,None]),post=exact(v["after"],y[r]),
                    duplicate=binary(cpu(repeat)),retired=binary(cpu(v["retired"])))
        records[k] = record
    return dict(first=q["first"],second=q["second"],ids=ids.tolist(),perm=q["perm"].tolist(),
                prior=exact(q["prior"],y[ids]),released=exact(q["raw"],y[ids,None]),
                policies=records)


def timers(j):
    return (*CORE,OTHER[j%len(OTHER)])


def one(model,nets,trained,x,y,j):
    columns = timers(j)
    order = np.random.default_rng(34961+j).permutation(("all",*columns)).tolist()
    runs,timing = {},{}
    for k in order:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        r,sec = timed(solve,model,x,nets,trained,JOINT if k=="all" else (k,),j)
        runs[k] = r
        peak = torch.cuda.max_memory_allocated()
        t = r["charges"]
        if k!="all":
            assert {a:b for a,b in t.items() if a!="saved_state_bytes"}==charges(r["work"][0],k),k
        timing[k] = dict(seconds=sec,charges=t,extra_bytes=peak-base,peak=peak)
    q = runs["all"]
    verify(q)
    for k in columns:
        if k not in SPECIAL:
            parity(q,runs[k],k)
    # First access to labels. The serial and parallel paths may have different eligibility.
    return dict(wave=j,order=order,timing=timing,parity=True,joint=results(q,y,JOINT),
                **{k:results(runs[k],y,(k,)) for k in SPECIAL})


@torch.inference_mode()
def main():
    a = args()
    start = perf_counter()
    model,nets,base,meta = init(a,EXTRA)
    trained = readers(a.out.parent,nets)
    meta.update(sources=provenance(),base_revision=BASE)
    cal,_ = read(a,"cal",base)
    warm = cal[a.mode*B:(a.mode+1)*B]
    q = solve(model,warm,nets,trained,JOINT,0)
    verify(q)
    keys = JOINT[a.mode::5]
    for k in keys:
        parity(q,solve(model,warm,nets,trained,(k,),0),k)
    for now,before in (("base","serial"),("parallel","frozen")):
        historical(solve(model,warm,nets,trained,(now,),0),previous(model,warm,nets,trained,(before,),0))
    del q
    print("verified warmup",keys,round(perf_counter()-start,1),flush=True)
    x,y = fresh(a,base)
    meta.update(waves=[],warmup=list(keys),matched_old=True)
    for j in range(16*a.mode,16*(a.mode+1)):
        sl = slice(j*B,(j+1)*B)
        meta["waves"].append(one(model,nets,trained,x[sl],y[sl],j))
        print("verified wave",j,round(perf_counter()-start,1),flush=True)
    peak = max(t["peak"] for w in meta["waves"] for t in w["timing"].values())
    meta.update(seconds=perf_counter()-start,peak_cuda=peak)
    target = a.out/"evaluate.json.gz"
    target.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(target),flush=True)


if __name__=="__main__":
    main()
