"""Isambard only. Three scorers receive the same complete panels and order."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from io_utils import sources, save_json, digest, manifest, start
from reader import Reader, ARMS, objective

STEPS, WARM, PEAK, EMA = 3200, 150, .001, .99
KEYS = ("x","grids","energy","strict")


def signature():
    return dict(sources(), **{"READERS.md":digest(Path(__file__).with_name("READERS.md"))})


def tables(root):
    source = json.loads((root/"summary.json").read_text())
    code = signature()
    if not all(code[name]==value for name,value in source["code"].items()):
        raise RuntimeError("wrong collector")
    result = []
    for split,size in (("train",8192),("dev",256)):
        rows = []
        for i,seed in enumerate((17,53)):
            path = root/f"{split}_{seed}.npz"
            data, = [x for x in source["rows"] if x["split"]==split and x["seed"]==seed]
            if (data["sha"]!=digest(path) or data["data"]!=manifest(split)["sha256"] or
                    data["first"]!=size*i+(256 if split=="dev" else 0) or data["n"]!=size):
                raise ValueError("unverified partition")
            with np.load(path,allow_pickle=False) as file:
                x,y,e,h = [file[name] for name in KEYS]
            if (x.shape!=(size,900) or y.shape!=(size,24,900) or e.shape!=h.shape or
                    e.shape!=(size,24) or h.dtype!=np.bool_ or not np.isfinite(e).all()):
                raise ValueError("malformed pool")
            rows.append((x,y,e,h))
        result.append(tuple(torch.as_tensor(np.concatenate(a),device="cuda") for a in zip(*rows,strict=True)))
    return result


def plan(hit,seed):
    good = hit.all(1)
    bad = ~hit.any(1)
    groups = [mask.nonzero().flatten() for mask in (~(good|bad),good,bad)]
    if not all(g.numel() for g in groups):
        raise ValueError("missing class")
    rng = torch.Generator().manual_seed(seed+571729)
    for s in range(1,STEPS+1):
        ids = torch.cat([g[torch.randint(len(g),(n,),generator=rng)]
                         for g,n in zip(groups,(8,2,2),strict=True)])
        size = 4 if s%4==0 and s<=2400 else 8
        lanes = torch.randperm(8,generator=rng)[:size]
        transform = int(torch.randint(8,(),generator=rng))
        yield s,ids,torch.cat([lanes+i*8 for i in range(3)]),transform


def transform(y,g):
    v = y.unflatten(-1,(30,30))
    if g>=4:
        v = v.flip(-1)
    return torch.rot90(v,g%4,(-2,-1)).flatten(-2)


def sample(train,ids,cols,g):
    x,y,e,h = [a.index_select(0,ids) for a in train]
    return transform(x,g),transform(y.index_select(1,cols),g),e.index_select(1,cols),h.index_select(1,cols)


def rate(step):
    f = max(0,step-WARM)/(STEPS-WARM)
    return PEAK*min(1.,step/WARM)*(.08+.92*(1+math.cos(math.pi*f))/2)


def forward(model,x,y,e,shuffle=False):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return model(x,y,e,shuffle)


@torch.no_grad()
def evaluate(model,dev):
    x,y,e,h = dev
    picked,loss = [],[]
    for j in range(0,len(x),16):
        sl = slice(j,j+16)
        out = forward(model,x[sl],y[sl],e[sl])
        picked.append(out.choose())
        loss.append(objective(out,h[sl])[0])
    idx = torch.cat(picked)
    def hit(index):
        return h.gather(1,index[:,None]).squeeze(1)
    b = hit(e.argmin(-1))
    v = hit(idx)
    return dict(n=len(x),energy=int(b.sum()),available=int(h.any(1).sum()),selected=int(v.sum()),
                gains=int((v & ~b).sum()),losses=int((~v & b).sum()),
                mean_batch_loss=float(torch.stack(loss).mean()))


def model_for(arm,seed):
    torch.manual_seed(seed+2768)
    return Reader(arm).cuda().to(memory_format=torch.channels_last)


def preflight(train,seed):
    pool = next(plan(train[-1].cpu(),seed))
    _,rows,ids,g = pool
    x,y,e,h = sample(train,rows.cuda(),ids.cuda(),g)
    report = {}
    for arm in ARMS:
        m = model_for(arm,seed)
        pred = forward(m,x,y,e)
        if not torch.equal(pred.choose(),e.argmin(-1)):
            raise ValueError("initial rank mismatch")
        start_loss = objective(pred,h)[0]
        start_loss.backward()
        if not bool(m.confidence[-1].weight.grad.norm()>0):
            raise ValueError("ranking loss disconnected")
        # A nonzero head is necessary for the other layers to receive gradients.
        with torch.no_grad():
            m.confidence[-1].weight.normal_(std=.03)
        m.zero_grad(set_to_none=True)
        a = forward(m,x,y,e)
        loss = objective(a,h)[0]
        loss.backward()
        norms = {key:float(p.grad.norm()) for key,p in
                 (("record",m.record[0].weight),("local",m.stem.weight),("count",m.frequency))}
        if not all(math.isfinite(z) and z>0 for z in norms.values()):
            raise ValueError(f"disconnected {arm} {norms}")
        with torch.no_grad():
            # Reassign only the first clock, preserving the later nomination order.
            perm = torch.arange(24,device=x.device)
            perm[:8] = perm[:8].roll(1)
            b = forward(m,x,y[:,perm],e[:,perm])
            delta = (a.score[:,8:]-b.score[:,8:]).abs()
            if arm!="joint" and not bool(delta.max()<1.e-4):
                raise ValueError(f"unwanted dependence in {arm}: {delta.max()}")
            if arm=="joint" and not bool(delta.max()>0):
                raise ValueError("history path inactive")
        report[arm] = dict(parameters=sum(p.numel() for p in m.parameters()),
                           grad=norms,delta=float(delta.max()),identity=True)
    return report


def fit(train,dev,run,seed,arm,config):
    model = model_for(arm,seed)
    opt = torch.optim.AdamW(model.parameters(),lr=PEAK,betas=(.9,.95),weight_decay=.01,fused=True)
    ema = {k:v.detach().clone() for k,v in model.named_parameters()}
    assert set(ema)==set(model.state_dict())
    ref = model_for(arm,seed).eval()
    schedule = hashlib.sha256()
    losses,checks = [],[]
    tic = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for s,idx,c,g in plan(train[-1].cpu(),seed):
        schedule.update(bytes((len(c),g))+idx.numpy().tobytes()+c.numpy().tobytes())
        x,y,e,h = sample(train,idx.cuda(),c.cuda(),g)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(s)
        result = forward(model,x,y,e)
        loss,stats = objective(result,h)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()),list(model.parameters()),1.-EMA)
        losses.append(torch.cat((loss.detach().view(1),stats,norm.detach().view(1))))
        if s in (1,20) or s%100==0:
            row = dict(step=s,arm=arm,mean=torch.stack(losses).mean(0).tolist(),updates=len(losses))
            losses.clear()
            if s in (200,800,1600,2400,STEPS):
                ref.load_state_dict(ema,strict=True)
                row["dev"]=evaluate(ref,dev)
                checks.append((s,row["dev"]))
            row["seconds"]=time.monotonic()-tic
            with (run/"train.jsonl").open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
            print(row)
        if s%800==0:
            dest = run/f"{arm}_{s}.pt"
            torch.save(dict(ema=ema,config=config,arm=arm,step=s,schedule=schedule.hexdigest()),
                       run/"saving.tmp")
            (run/"saving.tmp").replace(dest)
    return dict(arm=arm,seed=seed,steps=s,checks=checks,schedule=schedule.hexdigest(),
                ema_sha=digest(dest),peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-tic)


def main(data,run,mode,seed,archive):
    if mode!="joint" or seed not in (17,53) or not archive.isdecimal():
        raise ValueError("use one complete triple for each seed")
    start(run,seed)
    root = run.parent/archive
    train,dev = tables(root)
    config = dict(seed=seed,bank=archive,archive_sha=digest(root/"summary.json"),
                  steps=STEPS,lr=PEAK,warm=WARM,ema=EMA,arms=list(ARMS),code=signature())
    save_json(run/"config.json",config)
    audit = preflight(train,seed)
    print("checked",audit)
    save_json(run/"audit.json",audit)
    fits = [fit(train,dev,run,seed,arm,config) for arm in ARMS]
    if len(set(r["schedule"] for r in fits))!=1:
        raise RuntimeError("layout order mismatch")
    save_json(run/"done.json",dict(config=config,fits=fits))
    print("complete",run.name)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
