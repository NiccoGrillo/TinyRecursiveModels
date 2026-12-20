"""Frozen solver training on GH200. Only Controller receives optimizer updates."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from branches import Branches, load_base, prime, SEEDS, ARMS, CHUNK, FORK, WRITE
from feedback import grade, strict, verify, SCORER
from io_utils import sources, start, table, manifest, save_json, digest
from objective import COUNT_NAMES, choose, objective
from schedule import PACK, STEPS, TRAIN, WIDTHS, LENGTHS, EMA, LR, WARM, plan, key, rate


@torch.no_grad()
def progress(model,dev,ema):
    """Fixed 256 development layouts. No alternate tails or test access."""
    m = model.controller
    saved = {k:p.detach().clone() for k,p in m.named_parameters()}
    m.load_state_dict(ema,strict=True)
    model.eval()
    torch.cuda.manual_seed(302571)
    x,y = dev
    records = []
    for i in range(0,len(x),8):
        puzzle,label = x[i:i+8],y[i:i+8]
        state = model.start(puzzle,8)
        for t in range(4):
            out = model(puzzle,state)
            assert out.shadow is None
            state = out.state
        grid = torch.stack([out.native.grid(),out.acted.grid()])
        ha,hb = strict(puzzle,label,grid)
        ea,eb = (grid==label).all(-1)
        def selected(a,b):
            return choose(out.native.energy,out.acted.energy,a,b)
        records.append(torch.stack((ha.any(0), hb.any(0), (ha|hb).any(0), selected(ha,hb),
                                    selected(ea,eb), out.take.float().mean(0)),1).float())
    m.load_state_dict(saved,strict=True)
    model.train()
    return dict(zip(("native","challenger","any","selected","reference","take"),
                    torch.cat(records).mean(0).tolist()))


def fit(data,run,arm,seed,audit_id):
    if arm not in ARMS or seed not in SEEDS or not audit_id.isdecimal():
        raise ValueError("unknown specification")
    start(run,seed)
    verify()
    audit = json.loads((run.parent/audit_id/"audit.json").read_text())
    code = sources()
    if audit["status"]!="pass" or not all(code[name]==value for name,value in audit["code"].items()):
        raise RuntimeError("audit not valid for these sources")
    model = Branches(load_base(data,seed),arm).cuda().train()
    prime(model)
    fields = ("question","answer")
    train_x,train_y = (table(data,"train",f) for f in fields)
    dev = tuple(table(data,"dev",f)[:256] for f in fields)
    assert len(train_x)==TRAIN
    trainable = list(model.controller.parameters())
    assert len(trainable)==sum(int(p.requires_grad) for p in model.parameters())
    opt = torch.optim.AdamW(trainable,lr=LR,betas=(.9,.95),weight_decay=.01,fused=True)
    ema = {k:p.detach().clone() for k,p in model.controller.named_parameters()}
    assert set(ema)==set(model.controller.state_dict())
    config = dict(seed=seed,arm=arm,audit=audit_id,code=code,steps=STEPS,pack=PACK,
                  widths=WIDTHS,lengths=LENGTHS,ema=EMA,peak=LR,warmup=WARM,seed_fit=SEEDS[seed],
                  chunk=CHUNK,decision=FORK,writes=WRITE,scorer=SCORER,
                  train=manifest("train")["sha256"],dev=manifest("dev")["sha256"],
                  trainable=sum(p.numel() for p in trainable),
                  frozen=sum(p.numel() for p in model.base.parameters()),strata=COUNT_NAMES)
    save_json(run/"config.json",config)
    print("training",arm,seed,config["trainable"],"frozen",config["frozen"])
    strata = torch.zeros(3,4,len(COUNT_NAMES),dtype=torch.long,device="cuda")
    schedule = hashlib.sha256()
    start_time = time.monotonic()
    stats,history = [],[]
    draws = 0
    for s,k,t,idx in plan(seed):
        schedule.update(bytes((k,t))+idx.numpy().tobytes())
        torch.cuda.manual_seed(key(seed,s))
        if t==1:
            ids = idx.cuda()
            x,y = train_x[ids],train_y[ids]
            state = model.start(x,k)
            draws += len(ids)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(s)
        out = model(x,state,paired=True)
        hits = grade(x,y,out)
        loss,log,credit = objective(out,y,hits,s/STEPS)
        state = out.state
        if state.z.requires_grad or state.history.requires_grad:
            raise RuntimeError("unbounded graph between segments")
        strata[k.bit_length()-2,t-1] += credit.counts
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()),trainable,1.-EMA)
        stats.append(torch.cat((log,grad.reshape(1))))
        del loss,out,hits,credit
        if s in (1,10,250) or s%100==0:
            names = ("loss","released","gate_bce","replacement","decision","strength","accept_probability",
                     "native_miss","grad")
            row = dict(step=s,updates=len(stats),draws=draws,descents=s*PACK*CHUNK,
                       shadow_descents=s*(PACK//2)*(CHUNK-FORK),scores=s*PACK*3//2,
                       peak_bytes=torch.cuda.max_memory_allocated(),
                       **dict(zip(names,torch.stack(stats).mean(0).tolist())),strata=strata.tolist())
            stats.clear()
            strata.zero_()
            if s==250 or s%5000==0:
                row["dev"] = progress(model,dev,ema)
                history.append((s,row["dev"]))
            row["seconds"] = round(time.monotonic()-start_time,3)
            with (run/"train.jsonl").open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
            print(json.dumps({a:b for a,b in row.items() if a!="strata"},allow_nan=False))
        if s==250 or s%1000==0:
            payload = dict(step=s,config=config,ema=ema,draws=draws,schedule_sha=schedule.hexdigest())
            path = run/f"ema_{s}.pt"
            torch.save(payload,run/"saving.tmp")
            (run/"saving.tmp").replace(path)
    done = dict(arm=arm,seed=seed,steps=STEPS,schedule_sha=schedule.hexdigest(),draws=draws,
                seconds=time.monotonic()-start_time,ema_sha=digest(path),
                descents=STEPS*PACK*CHUNK,shadow_descents=STEPS*(PACK//2)*(CHUNK-FORK),
                scores=STEPS*PACK*3//2,development=history)
    save_json(run/"done.json",done)
    print("complete",done)


if __name__=="__main__":
    data,run,arm,seed,audit_id = sys.argv[1:]
    fit(Path(data),Path(run),arm,int(seed),audit_id)
