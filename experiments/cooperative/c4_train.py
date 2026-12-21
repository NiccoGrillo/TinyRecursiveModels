"""C4 one-seed screen. Staged flat files, one allocated Isambard GH200 only."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import torch

import c3_probe
import c3train as c3
import c4_learn as learn
import c4_model
import c4_panel as panel
import c4_roll
import credit
import rollout
from pg_cache import source_bank
from io_utils import sources, start, digest, save_json

SEED = learn.SEED
PARENTS = {
    "private":("9781438","111b6821937fffa22cb1c74cf0b09f27636bc7f7c74cedf779494751bdffb822"),
    "linked":("9781371","f8bcc0fe84727cb821fb81e56829387bf3ffe978bfc831dc905ae370ec705e8e")}
ARMS = ("linked",)*7+("private","single","endpoint")
require = c3.verify_case


def frozen(data,parents,arm):
    job,expected = PARENTS[arm]
    path = parents/job
    receipt = json.loads((path/"done.json").read_text())
    weights = path/"ema_6000.pt"
    require(receipt["sha256"] == digest(weights) == expected and receipt["step"]==6000
            and receipt["seed"]==SEED and receipt["arm"]==arm,"C3 identity")
    ckpt = torch.load(weights,map_location="cpu",weights_only=True)
    spec = ckpt["config"]
    require(spec["arm"]==arm and spec["seed"]==SEED and ckpt["step"]==6000
            and spec["reader"]==c3.READERS[SEED] and spec["origin"]==c3.signature(SEED),
            "C3 training provenance")
    base = c3.load_base(data,SEED).cuda().requires_grad_(False).eval()
    base.level.load_state_dict(ckpt["level"],strict=True)
    c3.prime(base)
    ctrl = c3.controller(base,SEED)
    ctrl.load_state_dict(ckpt["controller"],strict=True)
    return base,ctrl.requires_grad_(False).eval()


def verify_system(base,writer,reader,batch):
    """Check all critical numerical assumptions before optimizer step one."""
    draw = 141700000
    x,p = batch["x"],batch["p"]
    with torch.no_grad():
        state = c4_roll.prefix(base,x,p,draw)
        act = torch.arange(2,6,device=p.device).expand(len(x),4)
        ref = rollout.deploy(base,None,x,None,draw,"off")
        zero = writer(*state.args,act*0)
        off = c4_roll.suffix(base,state,zero)
        require(torch.equal(ref.grid,off.grid) and torch.equal(ref.z,off.z)
                and off.support.max()==0,"no-write parity")
        field = writer(*state.args,act)
        changed = (*state.args[:4],p.roll(1,1),*state.args[5:])
        alt = writer(*changed,act)
        require(torch.equal(writer(*changed,act,"private"),writer(*state.args,act,"private")),
                "private disclosure")
        delta = float((field-alt).abs().max())
        original = state.args[0][:,None]
        post = (original.float()+field).to(original.dtype)
        other = (original.float()+alt).to(original.dtype)
        actual = int((post!=other).any(-1).sum())
        require(delta>0 and actual>0,"disconnected donor field")
        visible = c4_roll.suffix(base,state,field)
        require(0<int(visible.support.max())<=72,"invalid effective support")
    base.level.train()
    out_field = writer(*state.args,act)
    out_field.retain_grad()
    out = c4_roll.suffix(base,state,out_field)
    require(torch.equal(visible.grid,out.grid) and torch.equal(visible.logp,out.logp)
            and torch.equal(visible.z,out.z),"gradient replay changed forward")
    labels,_,_,_ = c3.grade(reader,batch,out)
    (-out.logp.gather(-1,labels[...,None]).sum()/len(x)).backward()
    grads = dict(output=c3.norm(out_field.grad),writer=c3.norm(writer.field.weight.grad),
                 aligned=c3.norm(writer.aligned.weight.grad),retrieval=c3.norm(writer.kv.weight.grad))
    require(all(p.grad is None for m in (base,reader) for p in m.parameters()),"unfrozen weights")
    writer.zero_grad(set_to_none=True)
    return dict(native=True,replay=True,private=True,precast_delta=delta,
                donor_changed_positions=actual,terminal_grads=grads,
                peak_bytes=torch.cuda.max_memory_allocated())


def warm(base,writer,reader,bank,run,config,prior,deadline):
    groups,_ = c3.subsets(bank["train"]["valid"])
    opt = torch.optim.AdamW(writer.parameters(),betas=(.9,.95),weight_decay=.01,fused=True)
    ema = c3.clone(writer)
    counts,trace,previous,seconds = Counter(),[],0,0.
    if prior:
        receipt = json.loads((prior/"progress.json").read_text())
        require(receipt["sha256"]==digest(prior/"resume.pt"),"resume digest")
        previous_state = torch.load(prior/"resume.pt",map_location="cpu",weights_only=True)
        require(previous_state["config"]==config and previous_state["step"]==receipt["step"],
                "wrong parent")
        writer.load_state_dict(previous_state["writer"])
        opt.load_state_dict(previous_state["optimizer"])
        for key in ema:
            ema[key].copy_(previous_state["ema"][key])
        previous,trace,seconds = (previous_state[k] for k in ("step","trace","seconds"))
        del previous_state
    base.level.train()
    begin = time.monotonic()
    for t,ids in c3.plan(groups,SEED,steps=learn.STEPS):
        if t<=previous:
            continue
        require(int(ids.min())>=learn.RESERVED,"reserved layout")
        batch = c3.take(bank["train"],ids.cuda())
        opt.param_groups[0]["lr"] = learn.rate(t)
        opt.zero_grad(set_to_none=True)
        action = learn.warm_actions(t,"cuda")
        state = c4_roll.prefix(base,batch["x"],batch["p"],151700000+10*t)
        field = writer(*state.args,action,ARMS[t%len(ARMS)])
        out = c4_roll.suffix(base,state,field)
        valid = panel.hits(c3.strict,batch,out.grid)
        target = credit.target(batch["y"],torch.cat((batch["grid"],out.grid),1),
                               torch.cat((batch["valid"],valid),1))
        loss,nll = learn.warm_loss(out,target,valid,action)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(writer.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for key,v in writer.state_dict().items():
                ema[key].lerp_(v,.01)
            counts.update(steps=1,loss=float(loss),nll=float(nll),grad=float(norm),
                          successful=int(valid.sum()),active=int((out.support>0).sum()),
                          allowed=int((action!=0).sum()),positions=int(out.support.sum()))
        del out,loss,state,field
        guard = time.time()>deadline
        if t in (1,10,25,50) or t%100==0 or guard:
            sec = seconds+time.monotonic()-begin
            n = counts["steps"]
            row = dict(step=t,seconds=round(sec,3),updates=n,
                       **{k:counts[k]/n for k in ("loss","nll","grad")},
                       successes=counts["successful"],workers=16*n,allowed=counts["allowed"],
                       changed=counts["active"],positions=counts["positions"],
                       peak_bytes=torch.cuda.max_memory_allocated())
            print("warm",json.dumps(row,allow_nan=False),flush=True)
            trace.append(row)
            save_json(run/"trace.json",trace)
            counts.clear()
        if t%200==0 or guard:
            checkpoint = dict(step=t,config=config,writer=writer.state_dict(),optimizer=opt.state_dict(),
                              trace=trace,ema=ema,seconds=sec)
            sha = c3.write(run,"resume.pt",checkpoint)
            save_json(run/"progress.json",dict(step=t,sha256=sha,seconds=sec))
            if guard:
                raise SystemExit(75)
    require(trace[-1]["step"]==learn.STEPS,"incomplete writer")
    if previous==learn.STEPS:
        sha = c3.write(run,"resume.pt",dict(step=previous,config=config,writer=writer.state_dict(),
                       optimizer=opt.state_dict(),trace=trace,ema=ema,seconds=seconds))
        save_json(run/"progress.json",dict(step=previous,sha256=sha,seconds=seconds))
        save_json(run/"trace.json",trace)
    base.eval()
    writer.load_state_dict(ema)
    writer.requires_grad_(False).eval()
    return c3.write(run,"writer.pt",dict(config=config,ema=ema))


def collect(run,bank,base,writer,reader,ids,name,origin,deadline,router=None):
    rows = []
    start_time = time.monotonic()
    data = bank["dev" if name=="natural" else "train"]
    for i,block in enumerate(ids.split(learn.BLOCK)):
        if time.time()>deadline:
            raise SystemExit(75)
        require(len(block)==learn.BLOCK,"unexpected tail batch")
        batch = c3.take(data,block.cuda())
        sub = panel.collect(base,writer,reader,c3.strict,batch,origin+10*i,router,audit=(i==0))
        rows.append(sub)
        if i%16==0 or len(rows)*learn.BLOCK==len(ids):
            progress=dict(part=name,layouts=len(rows)*learn.BLOCK,total=len(ids),
                          seconds=time.monotonic()-start_time,peak_bytes=torch.cuda.max_memory_allocated())
            print("replay",progress,flush=True)
            save_json(run/"collection.json",progress)
    record = {k:torch.cat([r[k] for r in rows]) for k in rows[0]}
    record["ids"] = ids
    record["draw"] = origin+10*(torch.arange(len(ids))//learn.BLOCK)
    checksum = c3.write(run,name+".pt",{k:v.cpu() for k,v in record.items()})
    return record,dict(sha256=checksum,**progress)


@torch.no_grad()
def deployment_cost(source,base,writer,reader,router,tokens):
    """One real execution per layout. No cached donors, replay or grading in the timer."""
    def forward(x,draw):
        bank = source_bank(source,x,draw)
        s = c4_roll.prefix(base,x,bank["p"],draw+1)
        field,actions = writer.deploy(router,*s.args)
        out = c4_roll.suffix(base,s,field)
        grids = torch.cat((bank["grid"],out.grid),1)
        idx = panel.decision(reader,x,grids).choose()
        return grids[torch.arange(len(grids),device=x.device),idx],actions
    block = learn.BLOCK
    batches = tokens.split(block)
    warmup = forward(batches[0],211700000)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    timers = []
    for i,x in enumerate(batches):
        torch.cuda.synchronize()
        then = time.perf_counter()
        actual = forward(x,211700000+10*i)
        torch.cuda.synchronize()
        timers.append(time.perf_counter()-then)
        if i==0:
            require(all(torch.equal(a,b) for a,b in zip(warmup,actual,strict=True)),
                    "deployment RNG mismatch")
    return dict(batch=block,layouts=len(tokens),seconds=sum(timers),ms=1000*sum(timers)/len(tokens),
                warmup_batches=1,depth=84,solver_steps=336,choices=6,worker_writes=1,
                peak_bytes=torch.cuda.max_memory_allocated(),resident_bytes=initial,
                extra_bytes=torch.cuda.max_memory_allocated()-initial,first_replay=True)


def main(data,cache,readers,parents,run,prior,deadline):
    begin = time.monotonic()
    start(run,SEED)
    c3.verify()
    require(not (data/"test.csv").exists() and
            (cache.name,digest(cache/"done.json"))==c3.CACHES[SEED],"unverified training inputs")
    bank = c3.load_bank(data,cache,SEED)
    splits = learn.split(bank["train"]["valid"])
    reader = c3.frozen(readers,SEED)
    source = c3.load_base(data,SEED).cuda().eval().requires_grad_(False)
    c3.prime(source)
    base,_ = frozen(data,parents,"private")
    cfg = base.config
    torch.manual_seed(142017)
    writer = c4_model.Writer(cfg.hidden_size,cfg.vocab_size,(cfg.board_height,cfg.board_width)).cuda()
    config = dict(seed=SEED,parents={k:list(v) for k,v in PARENTS.items()},writer_steps=learn.STEPS,
                  batch=learn.BATCH,ema=.99,code=sources(),cache=list(c3.CACHES[SEED]),
                  origin=c3.signature(SEED),reader=c3.READERS[SEED],rng_base=142017,
                  layouts={name:len(ids) for name,ids in splits.items()},
                  writer_parameters=sum(p.numel() for p in writer.parameters()),
                  router_epochs=learn.EPOCHS,actions=6,draws=2,roles=list(ARMS))
    save_json(run/"config.json",config)
    print("C4 loaded",config["layouts"],flush=True)
    admin = c3.take(bank["train"],splits["train"][:4].cuda())
    audit = verify_system(base,writer,reader,admin)
    base.eval()
    test = learn.Policy(writer.worker_dim,writer.bank_dim).cuda().eval()
    with torch.no_grad():
        test.score[-1].weight.normal_(0,.01)
    trial = panel.collect(base,writer,reader,c3.strict,
                          c3.take(bank["train"],splits["train"][:8].cuda()),145700000,test,True)
    audit.update(preflight=panel.diagnostics(trial),stages=True)
    panel.describe(trial)
    save_json(run/"audit.json",audit)
    print("C4 parity and gradients",audit,flush=True)
    del trial,test
    linked,guide = frozen(data,parents,"linked")
    probe = c3_probe.probe(linked,guide,source,reader,bank)
    save_json(run/"probe.json",probe)
    print("C3 matched",probe["matched_vs_crossed"],flush=True)
    del linked,guide
    torch.cuda.empty_cache()
    writer_sha = warm(base,writer,reader,bank,run,config,prior,deadline)
    print("writer complete",writer_sha,flush=True)
    result = dict(seed=SEED,job=run.name,writer=writer_sha,code=digest(run/"code.txt"),
                  config=digest(run/"config.json"),audit=digest(run/"audit.json"),
                  probe=digest(run/"probe.json"),stages={},screen={})
    train,cost = collect(run,bank,base,writer,reader,splits["train"],"train",161700000,deadline)
    result["stages"]["train"] = cost
    result["signal"] = panel.diagnostics(train)
    print("training signal",result["signal"],flush=True)
    save_json(run/"signal.json",result["signal"])
    router,history = learn.learn(train)
    del train
    save_json(run/"learning.json",history)
    result["router"] = c3.write(run,"router.pt",dict(config=config,writer=writer_sha,
                                router=router.state_dict(),training=cost["sha256"]))
    result["router_parameters"] = sum(p.numel() for p in router.parameters())
    print("router complete",result["router"],flush=True)
    for i,part in enumerate(("failed","mixed","natural")):
        record,cost = collect(run,bank,base,writer,reader,splits[part],part,171700000+100000*i,
                              deadline,router)
        result["stages"][part] = cost
        result["screen"][part] = panel.describe(record)
        save_json(run/"screen.json",result)
        print("screen",part,result["screen"][part]["contrasts"]["private"]["returned"],flush=True)
        del record
    # Leave only the frozen networks and timed inputs resident during deployment.
    tokens = bank["dev"]["x"].clone()
    del bank,admin,_
    torch.cuda.empty_cache()
    result["cost"] = deployment_cost(source,base,writer,reader,router,tokens)
    result["seconds"] = time.monotonic()-begin
    save_json(run/"done.json",result)
    print("C4 complete",result["seconds"],flush=True)


if __name__=="__main__":
    data,cache,readers,parents,run,prior,deadline = sys.argv[1:]
    main(Path(data),Path(cache),Path(readers),Path(parents),Path(run),
         None if prior=="none" else Path(prior),int(deadline))
