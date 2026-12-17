"""Separately locked training after observing overfit on the first calibration set."""
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from .model import Reader, losses, marginal
from .train import (PREV, SEEDS, BATCH, EPOCHS, private_tables, predict, score_loss,
                    validate, check_symmetry, dataset)
from .affinity import EXTRA, locked, read_prior, observe, view, position_maps


def diagnostic_data():
    # Calibration returns are logged only. Selection still uses classification losses.
    meta = json.loads((PREV/"bank-cluster.json").read_text())
    out,free = [],[]
    for name in meta["raw"]:
        path = (Path(os.environ["PH_OLD"])/name).parent/"cal.npz"
        with np.load(path,allow_pickle=False) as io:
            out.append(io["outcome"])
            free.append(~io["prior"].astype(bool))
    y = torch.as_tensor(np.concatenate(out),device="cuda").float().mean(2)
    return (y[:,4::2]-y[:,5::2])*.5,torch.as_tensor(np.concatenate(free),device="cuda")


@torch.no_grad()
def diagnostic(net,cal,arm,cal_y):
    delta,free = cal_y
    x,t = cal
    pred = predict(net,x)
    v = losses(pred,t).tolist()
    error = (v[2]+v[3]) if arm=="marginal" else v[0]
    decision = marginal(pred[1],x[1],x[2])[0] if arm=="marginal" else pred[0][:,:,1]
    correct = (decision.sign()*t[0])[t[0]!=0].float().mean()*.5+.5
    return dict(error=error,terms=v,correct=float(correct),
                gain=float(100*(decision.sign()*delta)[free].mean()))


def train_one(out,train,cal,seed,arm,maps,cal_y):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    tx,ty = dataset(observe(train,arm),view(arm),15121)
    validation = dataset(observe(cal,arm),view(arm),15122)
    n = len(tx[0])
    net = Reader().cuda()
    fixed = torch.as_tensor(position_maps(maps,arm),device="cuda")
    for block in net.blocks:
        block.pos.requires_grad_(False).copy_(fixed)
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
                keys = ["stem.weight","blocks.0.value.weight","digit.weight"]
                if arm!="marginal":
                    keys += ["candidate.0.weight","head.4.weight"]
                grads = {k:float(v.grad.norm()) for k,v in net.named_parameters() if k in keys}
                assert len(grads)==len(keys) and min(grads.values())>0 and torch.isfinite(norm)
            optimizer.step()
            epoch_loss += loss.detach()*len(idx)
        valid = diagnostic(net,validation,arm,cal_y)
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
    assert all(torch.equal(block.pos,fixed) for block in net.blocks)
    return dict(n=n,cal=len(validation[0][0]),params=sum(p.numel() for p in net.parameters() if p.requires_grad),
         selected=selected,steps=total*EPOCHS,sha=sha256(path),grad=grads,cast_change=changes,
         symmetry=check,initial=baseline,curve=trace,seconds=perf_counter()-start)


def main():
    a = arguments()
    start = perf_counter()
    seed = SEEDS[a.mode]
    train,cal = private_tables("train"),private_tables("cal")
    _,maps,record = read_prior()
    cal_y = diagnostic_data()
    report = dict(seed=seed,models={},sources=locked(),prior=record,
              ledger=sha256(PREV/"bank-cluster.json"),device=torch.cuda.get_device_name(),
              torch=str(torch.__version__))
    for arm in np.random.default_rng(seed+65).permutation(EXTRA).tolist():
        report["models"][arm] = train_one(a.out,train,cal,seed,arm,maps,cal_y)
        report.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
        (a.out/"train.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("selected",arm,report["models"][arm]["selected"],flush=True)


if __name__=="__main__":
    main()
