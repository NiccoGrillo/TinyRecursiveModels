"""Train a C6 preservation gate and corrective field. Isambard, one frozen bank and seed."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
import c3train as c3
from backbone import released, WEIGHTS
from io_utils import start, digest, save_json
import c6_bank as records
import c6_model as model
import c6_objective as train
import c5_roll as roll

SEED=17
require=c3.verify_case


def components(base):
    cfg=base.config
    torch.manual_seed(511007)
    writer=model.Writer(cfg.hidden_size,cfg.vocab_size,(cfg.board_height,cfg.board_width)).cuda()
    native=base.level.energy.energy_head
    head=model.EnergyHead(native,cfg.hidden_size).cuda()
    base.level.energy.energy_head=head
    net=nn.ModuleDict(dict(writer=writer,projection=head.projection))
    return net,head


def restore(data,path,arm):
    path=Path(path)
    meta=json.loads((path/"done.json").read_text())
    require(arm in train.ARMS and meta["arm"]==arm and meta["job"]==path.name and
            meta["step"]==train.STEPS and meta["seed"]==SEED and
            meta["code"]==digest(path/"code.txt") and meta["config"]==digest(path/"config.json")
            and digest(path/"final.pt")==meta["sha256"],"invalid C6 model")
    raw=torch.load(path/"final.pt",map_location="cpu",weights_only=True)
    cfg=raw["config"]
    require(cfg==json.loads((path/"config.json").read_text()) and cfg["code"]==meta["code"]
            and cfg["arm"]==arm and cfg["gain"]==meta["gain"] and cfg["release"]==WEIGHTS
            and cfg["bank_sha"]==meta["bank_sha"]==digest(path/"bank.json") and cfg["seed"]==SEED
            and raw["step"]==train.STEPS,"inconsistent C6 provenance")
    base=released(data).eval().requires_grad_(False)
    c3.prime(base)
    net,head=components(base)
    net.load_state_dict(raw["ema"],strict=True)
    head.gain=meta["gain"]
    net.eval().requires_grad_(False)
    return base.eval().requires_grad_(False),net["writer"]


def branch(arm):
    return arm


def rms(a,b):
    return float((a.detach().float()-b.detach().float()).square().mean().sqrt())


@torch.no_grad()
def calibrate(base,net,head,batch,ctx,ref):
    # The same pre-fit control on all three jobs. Calibration never inspects labels.
    zero=roll.suffix(base,ctx,None)
    require(torch.equal(zero.z,ref.z) and torch.equal(zero.grid,ref.grid),"native replay altered")
    writer=net["writer"]
    p=batch["p"]
    decision=writer.decide(*ctx.args,p,"full")
    field=decision.raw
    swapped=writer(*ctx.args,p.roll(1,0),"ungated")
    own=writer(*ctx.args,p,"private")
    require(torch.equal(own,writer(*ctx.args,p.roll(1,0),"private")),"private leak")
    require(rms(field,swapped)>0 and torch.isfinite(field).all(),"donor access")
    scores=[]
    for exp in range(-10,4):
        head.gain=2.**exp
        changed=roll.suffix(base,ctx,field)
        diff=rms(changed.first,zero.first)
        require(torch.isfinite(changed.z).all() and diff>=0,"nonfinite calibration")
        scores.append((head.gain,diff))
    head.gain,effect=min(scores,key=lambda a:abs(a[1]-.025))
    require(0<effect<.25,"no usable post-cast scale")
    first=roll.suffix(base,ctx,field)
    other=roll.suffix(base,ctx,swapped)
    change=rms(first.first,other.first)
    require(change>0,"disconnected history after projection")
    gated=roll.suffix(base,ctx,decision.coeff)
    applied=rms(gated.first,ref.first)
    require(0<applied<.25,"gate inactive at initialization")
    # Keep every lane in place. Dropping rows would change noise assignment.
    closed=torch.arange(len(field),device=field.device)%2==0
    mixed=roll.suffix(base,ctx,field.masked_fill(closed[:,None,None],0.))
    for k in ("z","grid","first","logp","intermediate"):
        require(torch.equal(getattr(mixed,k)[closed],getattr(ref,k)[closed]),"closed gate parity")
        require(torch.equal(getattr(mixed,k)[~closed],getattr(first,k)[~closed]),"open gate parity")
    return dict(native=True,private=True,closed=True,gain=head.gain,calibration=scores,
                projected=effect,gated=applied,donor_rms=change)


def audit(base,net,head,batch,ctx,ref,arm):
    record=calibrate(base,net,head,batch,ctx,ref)
    base.level.train()
    with torch.no_grad():
        ref=roll.suffix(base,ctx,net["writer"](*ctx.args,batch["p"],branch(arm)))
    coeff=net["writer"](*ctx.args,batch["p"],branch(arm))
    coeff.retain_grad()
    out=roll.suffix(base,ctx,coeff)
    require(all(torch.equal(getattr(out,k),getattr(ref,k))
                for k in ("z","grid","first","logp","intermediate")),"derivative replay changed forward")
    (-out.logp.gather(-1,batch["y"][...,None]).sum()/len(coeff)).backward()
    gradients=dict(coeff=c3.norm(coeff.grad),projection=c3.norm(head.projection.weight.grad),
                   history=c3.norm(net["writer"].history.weight.grad),
                   recipient=c3.norm(net["writer"].recipient.weight.grad))
    gate=net["writer"].gate
    if arm!="ungated":
        gradients["gate"]=c3.norm(gate.output.weight.grad)
    else:
        require(all(p.grad is None for p in gate.parameters()), "ungated predictor received a gradient")
    require(min(gradients.values())>0,"disconnected writer")
    allowed={id(p) for p in net.parameters()}
    require(all(p.grad is None for p in base.parameters() if id(p) not in allowed),
            "unfrozen native parameters")
    require(head.coeff is None,"residual still installed")
    net.zero_grad(set_to_none=True)
    record.update(replay=True,terminal_grads=gradients)
    return record


def one(base,net,arm,batch,draw):
    x=batch["x"]
    state=roll.prefix(base,x,draw)
    ref=roll.suffix(base,state,None)
    decision=net["writer"].decide(*state.args,batch["p"],arm)
    out=roll.suffix(base,state,decision.coeff)
    ok,previous=c3.strict(x,batch["y"],torch.stack((out.grid,ref.grid))[:,None])[:,0]
    loss,stats=train.objective(out,ref,decision,batch,arm,ok,previous)
    miss=batch["miss"]
    gate=decision.gate.detach()
    counts=dict(rows=len(x),misses=int(miss.sum()),worker_hits=int(ok.sum()),
                release_hits=int(previous.sum()),gains=int((miss&ok&~previous).sum()),
                losses=int((miss&previous&~ok).sum()),recoveries=int((miss&ok).sum()),
                changed=int((out.grid!=ref.grid).any(-1).sum()))
    closed=gate==0
    require(torch.equal(out.grid[closed],ref.grid[closed]),"closed gate altered the grid")
    for group,mask in (("keep",miss&previous),("need",miss&~previous),("covered",~miss)):
        counts[group]=int(mask.sum())
        counts[group+"_gate"]=float(gate[mask].sum())
        counts[group+"_closed"]=int((mask&closed).sum())
        counts[group+"_open"]=int((mask&(gate==1)).sum())
        for label,field in (("raw",decision.raw),("applied",decision.coeff)):
            row_rms=field.detach().float().square().mean((1,2)).sqrt()
            counts[group+"_"+label]=float(row_rms[mask].sum())
    return loss,dict(loss=float(loss.detach()),shift=rms(out.first,ref.first),
                     **{k:float(v) for k,v in stats.items()}),counts


def init_digest(net):
    h=hashlib.sha256()
    for k,t in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(t.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(data,root,jobs,training,expected,run,arm,prior,deadline):
    require(arm in train.ARMS and not (data/"test.csv").exists(),"training only")
    start(run,SEED)
    c3.verify()
    require(digest(training)==expected,"training audit changed")
    bank,spec=records.load(root,jobs,training)
    save_json(run/"bank.json",spec)
    checksum=digest(run/"bank.json")
    print("C6 retained",spec["misses"],"misses and",spec["covered"],"controls",flush=True)
    base=released(data).eval().requires_grad_(False)
    c3.prime(base)
    _,ids,draw=next(train.plan(bank))
    fixed=train.sample(bank,ids)
    ctx=roll.prefix(base,fixed["x"],529900000)
    native=roll.suffix(base,ctx,None)
    net,head=components(base)
    checks=audit(base,net,head,fixed,ctx,native,arm)
    save_json(run/"audit.json",checks)
    print("C6 checked",checks,flush=True)
    del fixed,ctx,native
    cfg=dict(arm=arm,steps=train.STEPS,batch=train.BATCH,seed=SEED,bank=jobs,training_sha=expected,
             bank_sha=checksum,release=WEIGHTS,gain=head.gain,code=digest(run/"code.txt"),
             initial=init_digest(net),parameters=sum(p.numel() for p in net.parameters()),
             ema=.995,peak_rate=.00035)
    save_json(run/"config.json",cfg)
    opt=torch.optim.AdamW(net.parameters(),lr=train.rate(1),betas=(.9,.95),weight_decay=.01)
    ema=c3.clone(net)
    steps=0
    seconds=0.
    log=[]
    if prior is not None:
        check=json.loads((prior/"progress.json").read_text())
        require(digest(prior/"resume.pt")==check["sha256"],"resume receipt")
        ckpt=torch.load(prior/"resume.pt",map_location="cpu",weights_only=True)
        require(ckpt["config"]==cfg and ckpt["step"]==check["step"],"wrong branch for resume")
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["optimizer"])
        ema={k:v.cuda() for k,v in ckpt["ema"].items()}
        steps,seconds,log=(ckpt[n] for n in ("step","seconds","log"))
        del ckpt
    spent=Counter()
    counts=Counter()
    exposure=torch.zeros(len(bank["ids"]),dtype=torch.long)
    # Replay only the deterministic ID stream on resume. All solver noise is step-indexed.
    begin=time.monotonic()
    for t,ids,draw in train.plan(bank):
        exposure.index_add_(0,ids,torch.ones_like(ids))
        if t<=steps:
            continue
        batch=train.sample(bank,ids)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=train.rate(t)
        loss,stats,c=one(base,net,arm,batch,draw)
        loss.backward()
        stats["grad"]=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        with torch.no_grad():
            for k,v in net.state_dict().items():
                ema[k].lerp_(v,.005)
        del loss,batch
        spent.update(stats)
        counts.update(c)
        guard=time.time()>deadline
        if t in (1,5,20,50) or t%100==0 or guard:
            elapsed=seconds+time.monotonic()-begin
            n=counts["rows"]//train.BATCH
            row=dict(step=t,seconds=round(elapsed,3),updates=n,peak_bytes=torch.cuda.max_memory_allocated(),
                     **{k:v/n for k,v in spent.items()},**counts,unique=int((exposure>0).sum()),
                     max_reuse=int(exposure.max()))
            require(row["misses"]==n*6 and row["covered"]==n*2 and
                    row["keep"]+row["need"]==n*6 and
                    row["recoveries"]==row["keep"]+row["gains"]-row["losses"],"exposure or rescue counts")
            log.append(row)
            save_json(run/"trace.json",log)
            print("fit",arm,t,json.dumps(row,allow_nan=False),flush=True)
            spent.clear()
            counts.clear()
        if t%200==0 or guard:
            ckpt=dict(config=cfg,step=t,net=net.state_dict(),optimizer=opt.state_dict(),ema=ema,
                      seconds=elapsed,log=log)
            sha=c3.write(run,"resume.pt",ckpt)
            save_json(run/"progress.json",dict(step=t,sha256=sha,seconds=elapsed))
            if guard and t<train.STEPS:
                raise SystemExit(75)
    require(log[-1]["step"]==train.STEPS,"incomplete training")
    save_json(run/"trace.json",log)
    final=c3.write(run,"final.pt",dict(config=cfg,step=train.STEPS,ema=ema))
    done=dict(job=run.name,seed=SEED,arm=arm,step=train.STEPS,code=cfg["code"],bank=cfg["bank"],
              config=digest(run/"config.json"),bank_sha=checksum,sha256=final,gain=head.gain,
              seconds=log[-1]["seconds"],audit=digest(run/"audit.json"),trace=digest(run/"trace.json"))
    save_json(run/"done.json",done)
    print("C6 complete",done,flush=True)


if __name__=="__main__":
    data,root,jobs,training,expected,run,arm,prior,deadline=sys.argv[1:]
    fit(Path(data),Path(root),jobs.split(":"),Path(training),expected,Path(run),arm,
        None if prior=="none" else Path(prior),int(deadline))
