"""Frozen comparison on the remaining disjoint control sample."""
import gzip
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from experiments.live_pairing.execute import SIZE
from .bank import HERE, init, sources, read
from .evaluate import fits, timed, binary, signature
from .model import SEEDS, Repair
from .replicate import solve as locked
from .snapshot import FILES, ARMS
from .control import solve, LEARNED, parity
from .control_cal import LOCK, select

EXTRA = (*LOCK,"control_inputs.py","control_run.py","controls.json","controls.json.gz",
         "evidence/snapshot-cluster.json","evidence/control_cal-cluster.json")


def inputs(a,base):
    spec = json.loads((HERE/"controls.json").read_text())
    assert spec["generator"]==sha256(HERE/"control_inputs.py")
    assert spec["ids"]==sha256(HERE/"controls.json.gz")
    assert spec["replication"]==sha256(HERE/"replica.json")
    path = a.fresh/"controls.npz"
    assert sha256(path)==spec["files"]["controls"]
    with np.load(path,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==json.loads(gzip.decompress((HERE/"controls.json.gz").read_bytes()))["controls"]
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        x,y = io["x"],io["y"]
    assert x.shape==y.shape==(32*SIZE,81)
    assert np.all((x==1)|(x==y))
    return x,y


def records(root,key):
    meta = json.loads((HERE/"evidence"/(key+"-cluster.json")).read_text())
    for i,(job,name) in enumerate(meta["raw"].items()):
        path = root/job
        assert sha256(path)==meta["hashes"][name]
        data = json.loads(path.read_text())
        assert data["mode"]==i
        yield path.parent,data


def models(root):
    nets = fits(root)
    for folder,item in records(root,"snapshot"):
        seed = item["seed"]
        assert seed==SEEDS[item["mode"]] and item["sources"]==sources(FILES)
        for arm in ARMS:
            path = folder/(arm+".pt")
            assert sha256(path)==item["models"][arm]["sha"]
            net = Repair(np.zeros((4,81,81),np.float32))
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            assert signature(net.maps.numpy())==item["maps"]
            nets[arm,seed] = net.cuda().eval()
            assert torch.equal(nets[arm,seed].maps,nets["parent",seed].maps)
    return nets


def calibration_hash():
    # The archived calibration only called simple() and never learned readers.
    # Its digest predates the cache guard added during pre-test review. Verify
    # every byte, including the original unreachable branch, for that run.
    source = (HERE/"control.py").read_bytes()
    old = b'if first and f"cache-{seed}" in names:'
    new = b'if first and arm=="double" and f"cache-{seed}" in names:'
    assert source.count(new)==1
    digest = hashlib.sha256(source.replace(new,old)).hexdigest()
    assert digest=="a3bafaa7e437dbd32dc2c0a42f9169ea4bbe5e9d3e6eb95bd6d0844e990007fb"
    return digest


def shortlist(root):
    waves = []
    for _,data in records(root,"control_cal"):
        actual = sources(LOCK)
        assert data["sources"] in (actual,dict(actual,**{"control.py":calibration_hash()}))
        waves.extend(data["waves"])
    return select(waves)


def verify(q,names):
    f = q["info"][0]
    assert f["mask"].all()
    for seed in SEEDS:
        i,j,k = (names.index(arm+"-"+str(seed)) for arm in ("double","cache","single"))
        for field in ("trial","value","cand"):
            assert torch.equal(f[field][i],f[field][j])
            assert torch.equal(f[field][i,:,0],f[field][k,:,0])
        assert torch.equal(f["post"][i],f["post"][j])
        g = q["info"][2]
        assert np.array_equal(g["mask"][i],g["mask"][j])
        common = g["mask"][i]&g["mask"][k]
        for field in ("trial","value","cand"):
            assert torch.equal(g[field][i,common,0],g[field][k,common,0])


def outcomes(q,x,y,names):
    out = {}
    for i,key in enumerate(names):
        record = dict(grid=signature(q["grid"][i]),work=q["work"][i].tolist(),
                      correct=binary((q["grid"][i]==y).all(1)))
        lanes = 1 if key.startswith("single-") else 2
        for t,f in q["info"].items():
            mask = f["mask"][i]
            ids = f["ids"][mask]
            edits = f["trial"][i,mask,:lanes].cpu().numpy()
            guesses = f["cand"][i,mask,:lanes].cpu().numpy()
            changed = edits!=x[ids,None]
            assert ((x[ids,None]==1)|~changed).all()
            assert (changed.sum(-1)==((1 if t==0 else 2) if key=="current" else 5)).all()
            if key!="current" and lanes==2:
                assert ((edits[:,0]!=edits[:,1]).sum(1)==1).all()
            trial = dict(ids=ids.tolist(),proposal=signature(edits),first=signature(guesses[:,0]),
                         first_input=signature(edits[:,0]),
                         correct=binary((guesses==y[ids,None]).all(-1).T),
                         errors=(changed&(edits!=y[ids,None])).sum(-1).T.tolist())
            for field in ("prior","post"):
                trial[field] = binary((f[field][i,mask].cpu().numpy()==y[ids]).all(1))
            record["start" if t==0 else "trial"] = trial
        out[key] = record
    return out


def wave(model,nets,x,y,names,clocks,j):
    order = np.random.default_rng(18162+j).permutation(("all",*clocks)).tolist()
    results,timing = {},{}
    for k in order:
        args = names if k=="all" else (k,)
        q,elapsed = timed(solve,model,x,nets,args)
        results[k] = q
        timing[k] = dict(seconds=elapsed,calls=q["calls"],aux=q["aux"] if k!="all" else None)
    allout = results["all"]
    verify(allout,names)
    for k in clocks:
        parity(allout,names,results[k],k)
    return dict(order=order,timing=timing,parity=True,wave=j,policies=outcomes(allout,x,y,names))


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    model,base,meta = init(a)
    totals,choices = shortlist(a.out.parent)
    nets = models(a.out.parent)
    fixed = ("current",*choices)
    names = (*fixed,*(f"{k}-{s}" for k in LEARNED for s in SEEDS))
    clocks = (*fixed,*(k+"-17" for k in LEARNED))
    cal,_ = read(a,"cal",base)
    warm = cal[:SIZE]
    q = solve(model,warm,nets,names)
    verify(q,names)
    for key in clocks:
        parity(q,names,solve(model,warm,nets,(key,)),key)
    for s in SEEDS:
        parity(q,names,solve(model,warm,nets,("cache-"+str(s),)),"cache-"+str(s))
        key = "double-"+str(s)
        parity(q,names,locked(model,warm,nets,(key,)),key)
    del q
    print("verified calibration and prior solver",choices,round(perf_counter()-start,1),flush=True)
    x,y = inputs(a,base)
    meta.update(sources=sources(EXTRA),waves=[],totals=totals,choices=choices)
    for j in range(8*a.mode,8*(a.mode+1)):
        sl = slice(j*SIZE,(j+1)*SIZE)
        item = wave(model,nets,x[sl],y[sl],names,clocks,j)
        meta["waves"].append(item)
        print("verified wave",j,round(perf_counter()-start,1),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    file = a.out/"control_run.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
