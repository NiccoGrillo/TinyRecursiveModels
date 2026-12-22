"""Cross-fitted C7 training, three objectives in lockstep. Isambard only."""
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import folds, roles_model as model, roles_live as live
else:
    import folds, roles_model as model, roles_live as live

STEPS, BATCH, INIT = 2400, 12, 731
HERE=Path(__file__).parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan():
    g=torch.Generator().manual_seed(72701)
    queues=[[] for _ in folds.SEEDS]
    for t in range(1,STEPS+1):
        k=(t-1)%4
        if len(queues[k])<BATCH:
            rest=queues[k]
            nxt=torch.randperm(250,generator=g).tolist()
            # Preserve a full epoch without duplicates across a batch boundary.
            queues[k]=rest+[i for i in nxt if i not in rest]+[i for i in nxt if i in rest]
        ids,queues[k]=queues[k][:BATCH],queues[k][BATCH:]
        yield t,k,torch.tensor(ids),torch.randperm(BATCH,generator=g),621000000+20*t


def rate(t):
    return .0003*min(1.,t/150)*(.55+.45*math.cos(math.pi*max(0,t-150)/(STEPS-150)))


def digest(net):
    h=hashlib.sha256()
    for name,p in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def store(run,name,data,sha):
    tmp=run/(name+".tmp")
    torch.save(data,tmp)
    tmp.replace(run/name)
    return sha(run/name)


def teacher(folder, seed, raw, driver):
    import solver, selector_eval
    from evaluators import common
    sha=solver.sha
    cfg=read(folder/"frozen.json")
    identity=cfg["identity"]
    status=read(folder/"status.json")
    proof={file:h for h,file in (s.split() for s in (folder/"receipts.sha256").read_text().splitlines())}
    expected={f:h for h,f in (s.split() for s in (HERE/"fold1.sha256").read_text().splitlines())}
    require(proof["code.txt"]==sha(HERE/"fold1.sha256") and proof["actual.slurm"]==expected["train.slurm"]
            and proof["inputs.txt"]==expected["inputs.txt"] and sha(driver)==expected["solver.py"]
            and sha(HERE/"folds.py")==expected["folds.py"],"wrong teacher version")
    for name in ("solver.pth","code.txt","status.json","frozen.json","actual.slurm","inputs.txt"):
        require(proof[name]==sha(folder/name),"teacher receipt mismatch")
    used,omitted=folds.split(raw["inputs"],seed)
    fold=read(folder/"fold.json")
    require(identity["seed"]==status["seed"]==seed==fold["seed"] and cfg["training_only"]
            and not cfg["check_only"] and cfg["config"]["eval_interval_steps"] is None
            and identity["train"]==solver.TRAIN_SHA and identity["source"]==solver.SOURCE_SHA
            and identity["driver"]==sha(driver) and identity["split"]==fold
            and fold["indices"]==omitted.tolist() and fold["split_code"]==sha(HERE/"folds.py")
            and status["frozen_sha"]==proof["frozen.json"] and status["completed"]
            and status["step"]==50000 and proof["solver.pth"]==status["solver_sha"],
            "unverified fold identity")
    for field in ("inputs","labels"):
        f="all__"+field+".npy"
        file=folder/"arrays"/"train"/f
        require(sha(file)==fold["files"][f] and
                np.array_equal(np.load(file,allow_pickle=False),raw[field][used]),"fold leakage")
    data=torch.load(folder/"solver.pth",map_location="cpu",weights_only=True)
    require(data["step"]==50000 and data["ema"]["mu"]==.999 and data["config"]["seed"]==seed
            and all(torch.isfinite(v).all() for v in data["ema"]["shadow"].values()),"invalid EMA")
    base=selector_eval.load_base(data,common)
    with torch.random.fork_rng(devices=[0]):
        for m in base.modules():
            if hasattr(m,"_ensure_verified"):
                m._ensure_verified(torch.device("cuda"),torch.bfloat16)
    base.level.train()
    lift=model.readout_lift(base.lm_head.weight.to(base.forward_dtype))
    info=dict(job=folder.name,seed=seed,weights=status["solver_sha"],code=proof["code.txt"],
              frozen=status["frozen_sha"],raw=digest(base))
    return (base,lift,torch.as_tensor(raw["inputs"][omitted],device="cuda",dtype=torch.long),
            torch.as_tensor(raw["labels"][omitted],device="cuda",dtype=torch.long)),info


@torch.no_grad()
def context(ops,base,tokens,y,draw):
    # Four independent native peers define the weight, never a writer input.
    x=base.input_embeddings(tokens)
    peers=x.repeat(4,1,1)
    torch.cuda.manual_seed(draw)
    state=ops.fresh(base,peers)
    state=ops.advance(base,state,peers,42)
    correct=(base.decode(state).argmax(-1).unflatten(0,(4,-1))==y[None]).all(-1)
    torch.cuda.manual_seed(draw+3)
    z=ops.fresh(base,x)
    history=[]
    for t in range(1,22):
        z=ops.step(base,z,x)
        if t in model.READS:
            history.append(live.probabilities(base,z))
    return (x,z,torch.stack(history,-2)),~correct.any(0)


def continuation(ops,base,ctx,delta,draw):
    """Use native descent numerics in the forward pass and its graded local derivative."""
    from models.losses import log_stablemax
    x,z,_=ctx
    torch.cuda.manual_seed(draw+4)
    for t in range(22,43):
        if delta is not None and t-1 in model.WRITES:
            z=live.pulse(z,delta)
        noise=.4*torch.randn_like(z)
        with torch.no_grad():
            native=ops.step(base,z.detach(),x,noise)
        if torch.is_grad_enabled() and delta is not None:
            graded=ops.step(base,z,x,noise)
            require(graded.requires_grad,"missing descent gradient")
            z=native+(graded-graded.detach())
        else:
            z=native
    logits=base.decode(z)
    return logits.detach().argmax(-1),log_stablemax(logits.double(),-1).float()


def preflight(ops,teacher,writer):
    base,lift,x,y=teacher
    t,_,ids,perm,draw=next(plan())
    x,y=x[ids],y[ids]
    ctx,miss=context(ops,base,x,y,draw)
    z=ctx[1]
    field=writer(x,ctx[2]) @ lift
    with torch.no_grad():
        choices=[]
        for i in range(-12,7):
            shift=(live.pulse(z,field*(2.**i)).float()-z.float()).square().mean().sqrt().item()
            choices.append((2.**i,shift))
        gain,effect=min(choices,key=lambda p:abs(p[1]-.04))
        require(.005<effect<.12,"projection scale")
        reference=continuation(ops,base,ctx,None,draw)
        zero=continuation(ops,base,ctx,field*0,draw)
        expected=continuation(ops,base,ctx,field*gain,draw)
        require(all(torch.equal(a,b) for a,b in zip(reference,zero)),"no-write mismatch")
        require(not torch.equal(expected[1],reference[1]),"write has no effect")
    out=continuation(ops,base,ctx,field*gain,draw)
    require(all(torch.equal(a,b) for a,b in zip(out,expected)),"forward parity")
    field.retain_grad()
    model.objective(out[1],y,miss,"targeted",perm).backward()
    g=float(field.grad.float().square().mean().sqrt())
    w=float(torch.nn.utils.clip_grad_norm_(writer.parameters(),1.,error_if_nonfinite=True))
    require(0<g<math.inf and w>0 and all(p.grad is None for p in base.parameters()),"gradient path")
    writer.zero_grad(set_to_none=True)
    return dict(gain=gain,rms=effect,field_grad=g,writer_grad=w,identity=True,parity=True,
                frozen=True,initial=digest(writer),parameters=sum(p.numel() for p in writer.parameters()))


def train(root,folders,run,deadline,resume=None):
    import solver,backbone as ops,pretrain
    sha=solver.sha
    gpu=solver.gpu_setup(run)
    torch.set_float32_matmul_precision("high")
    solver.source(Path(pretrain.__file__).resolve().parent)
    require(not (root/"data/test.csv").exists() and len(set(folders))==4,"training data only")
    raw=solver.prepare(root/"data/train.csv",run/"source_arrays")
    teachers,records=zip(*(teacher(folder,seed,raw,HERE/"fold_driver.py")
                          for folder,seed in zip(folders,folds.SEEDS,strict=True)))
    del raw
    torch.manual_seed(INIT)
    initial=model.Writer().cuda()
    check=preflight(ops,teachers[0],initial)
    gain=check["gain"]
    code=sha(run/"code.txt")
    cfg=dict(teachers=list(records),gain=gain,code=code,steps=STEPS,batch=BATCH,seed=INIT,
             initial=check["initial"],priority=model.PRIORITY,arms=list(model.ARMS))
    solver.write(run/"audit.json",dict(**check,**gpu))
    solver.write(run/"config.json",cfg)
    print("C7 preflight",check,flush=True)
    nets={arm:copy.deepcopy(initial) for arm in model.ARMS}
    opts={k:torch.optim.AdamW(v.parameters(),lr=rate(1),betas=(.9,.95),weight_decay=.01)
          for k,v in nets.items()}
    ema={k:{n:v.detach().clone() for n,v in w.state_dict().items()} for k,w in nets.items()}
    logs=[]
    steps=0
    seconds=0.
    if resume:
        chk=read(resume/"saved.json")
        require(sha(resume/"resume.pt")==chk["sha256"],"resume hash")
        state=torch.load(resume/"resume.pt",map_location="cpu",weights_only=True)
        require(state["config"]==cfg and 0<state["step"]==chk["step"]<STEPS,"wrong resume")
        for arm in nets:
            nets[arm].load_state_dict(state["nets"][arm])
            opts[arm].load_state_dict(state["opts"][arm])
            ema[arm]={k:v.cuda() for k,v in state["ema"][arm].items()}
        logs,steps,seconds=state["logs"],state["step"],state["seconds"]
        del state
    counts=Counter()
    start=time.monotonic()
    for t,k,ids,perm,draw in plan():
        if t<=steps:
            continue
        base,lift,x,y=teachers[k]
        x,y=x[ids],y[ids]
        ctx,miss=context(ops,base,x,y,draw)
        with torch.no_grad():
            native=continuation(ops,base,ctx,None,draw)[0]
            prev=(native==y).all(-1)
        n=int(miss.sum())
        counts.update(dict(rows=BATCH,updates=1,misses=n,mixed=int(0<n<BATCH),
                           overlap=int((miss & miss[perm]).sum()),release=int(prev.sum()),
                           release_adds=int((prev & miss).sum())))
        for arm,net in nets.items():
            opt=opts[arm]
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"]=rate(t)
            delta=gain*(net(x,ctx[2]) @ lift)
            pred,logp=continuation(ops,base,ctx,delta,draw)
            loss=model.objective(logp,y,miss,arm,perm)
            require(torch.isfinite(loss),"nonfinite training loss")
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for name,val in net.state_dict().items():
                    ema[arm][name].lerp_(val,.005)
                ok=(pred==y).all(-1)
                vals=dict(loss=float(loss),grad=float(grad),mass=float(model.weights(miss,arm,perm)[miss].sum()),
                          correct=int(ok.sum()),adds=int((ok&miss).sum()),gains=int((ok&~prev&miss).sum()),
                          losses=int((~ok&prev&miss).sum()),shift=float(delta.square().mean().sqrt()))
                counts.update({arm+"_"+name:value for name,value in vals.items()})
            del pred,logp,loss,delta
        guard=time.time()>deadline
        if t in (1,5,20,50) or t%100==0 or guard:
            elapsed=seconds+time.monotonic()-start
            nd=counts["updates"]
            for field in list(counts):
                if field.endswith(("_loss","_grad","_mass","_shift")):
                    counts[field]/=nd
            record=dict(step=t,seconds=elapsed,eta_minutes=(STEPS-t)*elapsed/(60*t),
                        peak_bytes=torch.cuda.max_memory_allocated(),**counts)
            logs.append(record)
            solver.write(run/"trace.json",logs)
            solver.write(run/"progress.json",record)
            print("joint step",t,record,flush=True)
            counts.clear()
        if t%200==0 or guard:
            bundle=dict(config=cfg,step=t,logs=logs,seconds=elapsed,ema=ema,
                        nets={a:w.state_dict() for a,w in nets.items()},
                        opts={a:o.state_dict() for a,o in opts.items()})
            saved=store(run,"resume.pt",bundle,sha)
            solver.write(run/"saved.json",dict(step=t,sha256=saved))
            if guard and t<STEPS:
                raise SystemExit(75)
    for (base,_,_,_),spec in zip(teachers,records,strict=True):
        require(digest(base)==spec["raw"] and all(p.grad is None for p in base.parameters()),
                "teacher weights changed")
    require(sum(v["updates"] for v in logs)==STEPS,"incomplete training")
    final=store(run,"final.pt",dict(ema=ema,step=STEPS,gain=gain,code=code),sha)
    solver.write(run/"done.json",dict(job=run.name,step=STEPS,gain=gain,code=code,sha256=final,
                 config=sha(run/"config.json"),audit=sha(run/"audit.json"),trace=sha(run/"trace.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("run",type=Path)
    cli.add_argument("deadline",type=int)
    cli.add_argument("parents",nargs=4,type=Path)
    cli.add_argument("--resume",type=Path)
    args=cli.parse_args()
    train(args.root,args.parents,args.run,args.deadline,args.resume)
