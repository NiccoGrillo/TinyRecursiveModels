"""Matched Isambard training. No confirmatory table is opened here."""
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from .model import (ARMS, KEYS, PAIRS, Reader, coverage_labels, field_labels, losses,
                    masks, transform)

HERE = Path(__file__).parent
PREV = HERE.parent/"released_digits"/"evidence"
FILES = ("DESIGN.md","LEARNING.md","run.slurm","model.py","train.py")
SEEDS = (17,47,83)
BATCH = 192
EPOCHS = 24


def sources():
    return {f:sha256(HERE/f) for f in FILES}


def private_tables(part):
    assert part in ("train","cal")
    ledger = json.loads((PREV/"bank-cluster.json").read_text())
    root = Path(os.environ["PH_OLD"])
    chunks = []
    first = 0
    for name,p in ledger["raw"].items():
        meta = root/name
        assert sha256(meta)==ledger["hashes"][p]
        spec = json.loads(meta.read_text())["parts"][part]
        raw = meta.parent/(part+".npz")
        assert sha256(raw)==spec["sha"] and spec["first"]==first
        with np.load(raw,allow_pickle=False) as io:
            assert (io["index"]>=first).all() and (io["index"]<first+spec["n"]).all()
            chunks.append({k:io[k] for k in (*KEYS,"answer","truth","index")})
        first += spec["n"]
    data = {k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    assert len(set(zip(data["index"],data["stage"])))==len(data["index"])
    assert len(data["index"])=={"train":18267,"cal":620}[part]
    assert np.array_equal(np.take_along_axis(data["answer"],data["sites"],1),data["truth"])
    return {k:torch.as_tensor(v,device="cuda") for k,v in data.items() if k!="index"}


def inputs(source,arm,seed):
    # Generate independent masks without consuming model-initialization RNG.
    assert set(source)==set(KEYS)
    perm,swap = masks(source["sites"],torch.Generator(device="cuda").manual_seed(seed))
    chunks = []
    for i in range(0,len(perm),512):
        sl = slice(i,i+512)
        x = transform({k:v[sl] for k,v in source.items()},arm,perm[sl],swap[sl])
        chunks.append(x.bfloat16())
    return (torch.cat(chunks),source["sites"].long(),source["symbols"].long()),perm


def dataset(data,arm,seed):
    x,perm = inputs({k:data[k] for k in KEYS},arm,seed)
    y = (coverage_labels(data["symbols"],data["truth"]),
         field_labels(data["answer"].long(),perm,arm),data["blank"],data["sites"].long())
    assert torch.equal(y[1].gather(1,y[3]),data["truth"].long())
    return x,y


def score_loss(parts,arm):
    digits = .5*(parts[2]+parts[3])
    return digits if arm=="marginal" else parts[0]+.5*parts[1]+digits


@torch.no_grad()
def predict(net,x):
    net.eval()
    out = []
    for start in range(0,len(x[0]),BATCH):
        field,loc,sym = (v[start:start+BATCH] for v in x)
        out.append(net(field.float(),loc,sym))
    return tuple(torch.cat(t) for t in zip(*out))


@torch.no_grad()
def validate(net,cal,arm):
    x,y = cal
    pred = predict(net,x)
    v = losses(pred,y).tolist()
    error = (v[2]+v[3]) if arm=="marginal" else v[0]
    assert np.isfinite(v).all()
    return dict(error=error,terms=v)


@torch.no_grad()
def check_symmetry(net,x):
    a,b,c = (v[:64] for v in x)
    ix = torch.tensor([3,5,7,0,1,6,8,2,4],device=a.device)
    inv = ix.argsort()
    y,h = predict(net,(a,b,c))
    yr,hr = predict(net,(a.index_select(2,ix),b,inv[c]))
    yf,hf = predict(net,(a.flip(1),b,c))
    assert torch.equal(y,yf) and torch.equal(h,hf.flip(1))
    alt = c.clone()
    alt[:,0] = c[:,0].flip(1)
    yo,ho = predict(net,(a,b,alt))
    flip = torch.tensor([-1 if 0 in pair else 1 for pair in PAIRS],device=a.device)
    assert torch.equal(h,ho)
    residual = dict(relabel=float((y-yr).abs().max()),
                    dense=float((h.index_select(3,ix)-hr).abs().max()),
                    reverse=float((y[:,:,1]*flip-yo[:,:,1]).abs().max()),
                    coverage=float((y[:,:,0]-yo[:,:,0]).abs().max()))
    assert max(residual.values())<.001, residual
    return dict(swap_equal=True,**residual)


def train_one(out,train,cal,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    tx,ty = dataset(train,arm,15121)
    validation = dataset(cal,arm,15122)
    n = len(tx[0])
    net = Reader().cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02,fused=True)
    total = math.ceil(n/BATCH)
    baseline = validate(net,validation,arm)
    check_symmetry(net,validation[0])
    initial = {k:v.detach().clone() for k,v in net.named_parameters()}
    gen = torch.Generator(device="cuda").manual_seed(seed+920)
    trace = []
    best = float("inf")
    path = out/(arm+".pt")
    for epoch in range(EPOCHS):
        net.train()
        order = torch.randperm(n,device="cuda",generator=gen)
        epoch_loss = torch.zeros((),device="cuda")
        for t,idx in enumerate(order.split(BATCH)):
            step = epoch*total+t+1
            progress = max(0.,(step-2*total)/(total*(EPOCHS-2)))
            lr = .001*min(1.,step/(2*total))*(.55+.45*math.cos(math.pi*progress))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                p = net(*(v.index_select(0,idx) for v in tx))
            parts = losses(p,tuple(v.index_select(0,idx) for v in ty))
            loss = score_loss(parts,arm)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if step==1:
                keys = ["stem.weight","blocks.0.pos","digit.weight"]
                if arm!="marginal":
                    keys += ["candidate.0.weight","head.4.weight"]
                grads = {k:float(v.grad.norm()) for k,v in net.named_parameters() if k in keys}
                assert len(grads)==len(keys) and min(grads.values())>0 and torch.isfinite(norm)
            optimizer.step()
            epoch_loss += loss.detach()*len(idx)
        valid = validate(net,validation,arm)
        trace.append(dict(epoch=epoch+1,loss=float(epoch_loss)/n,**valid))
        assert np.isfinite(trace[-1]["loss"])
        if valid["error"]<best:
            best,selected = valid["error"],epoch+1
            torch.save(net.state_dict(),path)
        if epoch==0 or (epoch+1)%4==0:
            print(arm,epoch+1,"error",round(valid["error"],6),"elapsed",round(perf_counter()-start,1),flush=True)
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
    changes = {k:float((v.detach().bfloat16().float()-initial[k].bfloat16().float()).norm())
               for k,v in net.named_parameters() if k in grads}
    assert min(changes.values())>0
    check = check_symmetry(net,validation[0])
    assert abs(validate(net,validation,arm)["error"]-best)<1.e-6
    torch.cuda.synchronize()
    return dict(n=n,cal=len(validation[0][0]),params=sum(p.numel() for p in net.parameters()),
         selected=selected,steps=total*EPOCHS,sha=sha256(path),grad=grads,cast_change=changes,
         symmetry=check,initial=baseline,curve=trace,seconds=perf_counter()-start)


def main():
    a = arguments()
    start = perf_counter()
    seed = SEEDS[a.mode]
    train,cal = private_tables("train"),private_tables("cal")
    report = dict(seed=seed,models={},sources=sources(),
              ledger=sha256(PREV/"bank-cluster.json"),device=torch.cuda.get_device_name(),
              torch=str(torch.__version__))
    for arm in np.random.default_rng(seed+65).permutation(ARMS).tolist():
        report["models"][arm] = train_one(a.out,train,cal,seed,arm)
        report.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
        (a.out/"train.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("selected",arm,report["models"][arm]["selected"],flush=True)


if __name__=="__main__":
    main()
