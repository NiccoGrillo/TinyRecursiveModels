"""Frozen choices on the fresh four shards. No solution is passed to the reader."""
import gzip
import json
import os
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from .generate import FILES as GENERATOR
from .model import (ARMS, KEYS, PAIRS, Reader, cheap, coverage_labels, marginal)
from .train import HERE, SEEDS, PREV, inputs, predict, sources
from .affinity import EXTRA, locked, read_prior, frequency_rule, view, observe, position_maps


def fresh(root,jobs):
    manifest = json.loads((HERE/"cohort.json").read_text())
    generator = {k:sha256(HERE/k) for k in GENERATOR}
    tables = []
    hashes = {}
    assert len(set(jobs))==len(jobs)==4
    for i,job in enumerate(jobs):
        src = root/job
        meta = json.loads((src/"fresh.json").read_text())
        assert meta["sources"]==generator and meta["source"]==manifest["sha"]
        assert meta["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        assert meta["shard"]==i and meta["first"]==i*12288 and meta["n"]==12288
        assert sha256(src/"fresh.npz")==meta["sha"]
        hashes[job] = sha256(src/"fresh.json")
        with np.load(src/"fresh.npz",allow_pickle=False) as io:
            assert (io["index"]//12288==i).all() and (io["stage"]==1).all()
            assert len(io["index"])==meta["histories"]
            tables.append({k:io[k] for k in (*KEYS,"index","truth","prior","outcome","covered")})
    data = {k:np.concatenate([p[k] for p in tables]) for k in tables[0]}
    assert np.all(np.diff(data["index"])>0)
    return {k:torch.as_tensor(v,device="cuda") for k,v in data.items()},hashes


def decisions(obs,root,jobs,shared):
    predictions,clock,checks = {},{},{}
    equivariance = []
    assert len(set(jobs))==len(jobs)==3
    for k,v in cheap(obs).items():
        predictions[k] = [dict(direction=v.sign().int().tolist())]
    if shared:
        frequency,maps,prior = read_prior()
        f = torch.as_tensor(frequency,device="cuda")
        predictions["frequency"] = [dict(direction=frequency_rule(obs,f).sign().int().tolist())]
    model = Reader().cuda().eval()
    for seed,job in zip(SEEDS,jobs):
        src = root/job
        meta = json.loads((src/"train.json").read_text())
        assert meta["seed"]==seed and meta["sources"]==(locked() if shared else sources())
        assert meta["ledger"]==sha256(PREV/"bank-cluster.json")
        checks[job] = sha256(src/"train.json")
        if shared:
            assert meta["prior"]==prior
        for arm in (EXTRA if shared else ARMS):
            path = src/(arm+".pt")
            assert meta["models"][arm]["sha"]==sha256(path)
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
            if shared:
                ref = torch.as_tensor(position_maps(maps,arm),device="cuda")
                assert all(torch.equal(block.pos,ref) for block in model.blocks)
            for k in ([arm,"local","swap"] if arm=="joint" else [arm]):
                name = arm if k==arm else "joint_"+k
                torch.cuda.synchronize()
                start = perf_counter()
                x,_ = inputs(observe(obs,k),view(k),15123)
                y,z = predict(model,x)
                independent,mix = marginal(z,x[1],x[2])
                direction = independent if arm=="marginal" else y[:,:,1]
                row = dict(direction=direction.sign().int().tolist())
                if arm!="marginal":
                    # Three classes have probabilities c*p, c*(1-p) and 1-c.
                    c,p = y[:,:,0].sigmoid(),y[:,:,1].sigmoid()
                    probs = torch.stack((c*p,c*(1-p),1-c),2)
                    row["classification"] = probs.argmax(2).tolist()
                    row["pair"] = probs[:,:,:2].amax(-1).argmax(1).tolist()
                torch.cuda.synchronize()
                clock.setdefault(name,[]).append(perf_counter()-start)
                assert torch.isfinite(y).all() and torch.isfinite(z).all()
                predictions.setdefault(name,[]).append(row)
                if name=="joint":
                    # Global permutation is a placebo. Repeat on the same features.
                    ix = torch.tensor([3,5,7,0,1,6,8,2,4],device=y.device)
                    yr,_ = predict(model,(x[0].index_select(2,ix),x[1],ix.argsort()[x[2]]))
                    flipped = (y[:,:,1].sign()!=yr[:,:,1].sign()).sum()
                    yt,_ = predict(model,(x[0].flip(1),x[1],x[2]))
                    assert torch.equal(yt,y)
                    equivariance.append(dict(swap_equal=True,relabel_max=float((y-yr).abs().max()),
                                             flips=int(flipped)))
                if arm!="marginal" and k==arm:
                    predictions.setdefault(arm+"_margin",[]).append(
                        dict(direction=independent.sign().int().tolist()))
                    if arm=="add":
                        predictions.setdefault("add_mix",[]).append(dict(direction=mix.sign().int().tolist()))
    return predictions,clock,checks,equivariance


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    tables = os.environ["PH_TEST_IDS"].split(",")
    fits = os.environ["PH_FIT_IDS"].split(",")
    data,banks = fresh(a.out.parent,tables)
    obs = {k:data[k] for k in KEYS}
    assert a.mode in (0,1)
    shared_maps = a.mode==1
    pred,clock,checks,equivariance = decisions(obs,a.out.parent,fits,shared_maps)
    # First lookup of the target and realized return after the choices are frozen.
    y = coverage_labels(data["symbols"],data["truth"])
    d = data["symbols"]
    shared = torch.stack([(d[:,i,:,None]==d[:,j,None,:]).any(2).any(1) for i,j in PAIRS],1)
    result = dict(banks=banks,models=checks,sources=locked() if shared_maps else sources(),
             shared_maps=shared_maps,affinity_code=sha256(HERE/"affinity.py"),evaluator=sha256(HERE/"evaluate.py"),
             index=data["index"].tolist(),prior=data["prior"].tolist(),shared=shared.tolist(),
             target=y.tolist(),outcome=data["outcome"].byte().tolist(),covered=data["covered"].tolist(),
             moves=pred,read_seconds=clock,equivariance=equivariance,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
             seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    path = a.out/"predictions.json.gz"
    path.write_bytes(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print("verified",sha256(path),flush=True)


if __name__=="__main__":
    main()
