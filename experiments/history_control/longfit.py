"""Longer reader fits. Use the same frozen training bank and no test root."""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

from fit import tables, sample, forward, evaluate, WARM, PEAK, EMA, signature
from io_utils import digest, start, save_json
from reader import objective
from history import Control, model_for, READERS, FIT_SEEDS, STEPS, plan

HERE = Path(__file__).resolve().parent
BANK = "9673365"
DIGEST = "90af5c665c3519a435eed989103ce7ae3dbf57badfc1f6e326cee8e8c1a384c6"


def code():
    return dict(signature(),**{k:digest(HERE/k) for k in ("PLAN.md","long.slurm","fresh.json")})


def rate(step):
    f = max(0,step-WARM)/(STEPS-WARM)
    return PEAK*min(1.,step/WARM)*(.08+.92*(1+math.cos(math.pi*f))/2)


def weight_id(model):
    h = hashlib.sha256()
    for name,w in model.named_parameters():
        h.update(name.encode())
        h.update(w.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def preflight(train,seed):
    _,rows,ids,g = next(plan(train[-1].cpu(),seed))
    x,y,e,h = sample(train,rows.cuda(),ids.cuda(),g)
    audit = {}
    for kind in READERS:
        m = model_for(kind,seed)
        result = forward(m,x,y,e)
        if not torch.equal(result.choose(),e.argmin(1)):
            raise ValueError("initial rank")
        with torch.no_grad():
            m.confidence[-1].weight.normal_(std=.03)
        a = forward(m,x,y,e)
        objective(a,h)[0].backward()
        norms = [float(p.grad.norm()) for p in (m.record[0].weight,m.stem.weight,m.frequency)]
        if not all(math.isfinite(z) and z>0 for z in norms):
            raise ValueError(f"gradient path in {kind}")
        with torch.no_grad():
            # Reassign first clocks 1..7. Every clock of recipient zero is intact.
            perm = torch.arange(24,device=x.device)
            perm[1:8] = perm[1:8].roll(1)
            other = forward(m,x,y[:,perm],e[:,perm])
            delta = float((other.score[:,::8]-a.score[:,::8]).abs().max())
            if kind!="joint" and delta>=1.e-4:
                raise ValueError(f"reassignment changed control {kind}")
        audit[kind] = dict(gradients=norms,delta=delta,parameters=sum(p.numel() for p in m.parameters()))
    if {a["parameters"] for a in audit.values()}!={44260}:
        raise ValueError("matched capacity")
    return audit


def fit(train,dev,run,seed,arm,config):
    model = model_for(arm,seed)
    initialization = weight_id(model)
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
        loss,stats = objective(forward(model,x,y,e),h)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()),list(model.parameters()),1.-EMA)
        losses.append(torch.cat((loss.detach().view(1),stats,norm.detach().view(1))))
        if s in (1,20) or s%200==0:
            row = dict(step=s,seed=seed,arm=arm,mean=torch.stack(losses).mean(0).tolist(),updates=len(losses))
            losses.clear()
            if s in (200,800,1600,2400) or s%1600==0:
                ref.load_state_dict(ema,strict=True)
                row["dev"]=evaluate(ref,dev)
                checks.append((s,row["dev"]))
            row["seconds"]=time.monotonic()-tic
            with (run/"train.jsonl").open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
            if "dev" in row:
                print("progress",seed,arm,s,row["dev"],round(row["seconds"],1))
        if s%3200==0:
            dest = run/f"{seed}_{arm}_{s}.pt"
            torch.save(dict(ema=ema,config=config,seed=seed,arm=arm,step=s,schedule=schedule.hexdigest()),
                       run/"saving.tmp")
            (run/"saving.tmp").replace(dest)
    return dict(arm=arm,seed=seed,steps=s,checks=checks,schedule=schedule.hexdigest(),
                initialization=initialization,ema_sha=digest(dest),
                peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-tic)


def main(run):
    start(run,92451)
    source = run.parent/BANK
    if digest(source/"summary.json")!=DIGEST or (run.parent.parent/"data/test.csv").exists():
        raise ValueError("bank mismatch or evaluation root")
    train,dev = tables(source)
    config = dict(bank=BANK,bank_sha=DIGEST,seeds=list(FIT_SEEDS),arms=list(READERS),steps=STEPS,
                  lr=PEAK,warm=WARM,ema=EMA,code=code())
    save_json(run/"config.json",config)
    audit = {str(s):preflight(train,s) for s in FIT_SEEDS}
    if not any(a["joint"]["delta"]>0 for a in audit.values()):
        raise ValueError("all pooled history probes inactive")
    save_json(run/"audit.json",audit)
    print("checked",[(s,a["joint"]["delta"]) for s,a in audit.items()])
    fits = []
    for seed in FIT_SEEDS:
        group = [fit(train,dev,run,seed,a,config) for a in READERS]
        if len({(f["initialization"],f["schedule"]) for f in group})!=1:
            raise ValueError("unmatched fit")
        fits.extend(group)
        save_json(run/f"finished_{seed}.json",group)
    save_json(run/"done.json",dict(config=config,fits=fits))
    print("complete",run.name)


if __name__=="__main__":
    main(Path(sys.argv[1]))
