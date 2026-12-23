"""Train C10's small hypothesis generator on a verified frozen EBR checkpoint sequence.

Only the generator enters the optimizer and EMA. Upstream second-order self-tests
need differentiable native parameters, so their gradients are discarded each step.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

if __package__:
    from . import c10_model, contrast, solver
else:
    import c10_model, contrast, solver


ARMS = c10_model.ARMS
SEED = 17
INIT_SEED = 1017017
ANCHOR = "9772335"
STATUS = "79fab1487ab2febe5a783a0c311adffbe17ec61c56f1b3831ddf7b4161b7e440"
EXPORT = "f65a8f014fe94b2a2946976d2b48def0767028487506ab71d3bec356556a48eb"
STEPS, INTERVAL, BATCH = 50000, 5000, 64
require, sha, write = solver.require, solver.sha, solver.write
HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_text())


def digest(values):
    h = hashlib.sha256()
    for name,p in sorted(values.items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def identity(arm, code):
    require(arm in ARMS,"unregistered C10 condition")
    return dict(arm=arm,seed=SEED,init_seed=INIT_SEED,train=solver.TRAIN_SHA,anchor=ANCHOR,
                status=STATUS,solver=EXPORT,steps=STEPS,rows=BATCH,interval=INTERVAL,code=code)


def rate(step):
    require(1<=step<=STEPS,"step outside training budget")
    phase=max(0,step-500)/(STEPS-500)
    return 3e-4*min(step/500,1.)*(.55+.45*math.cos(math.pi*phase))


def save(out,name,payload):
    tmp=out/(name+".tmp")
    torch.save(payload,tmp)
    tmp.replace(out/name)
    return sha(out/name)


def native_weights(head,gen):
    excluded={id(p) for p in gen.parameters()}
    params={k:p for k,p in head.named_parameters() if id(p) not in excluded}
    require(len(params)==15 and sum(p.numel() for p in params.values())==1773064,
            "original EBR structure changed")
    return params


@torch.no_grad()
def assign(params,weights):
    require(params.keys()==weights.keys(),"backbone key mismatch")
    for name,p in params.items():
        w=weights[name]
        require(p.shape==w.shape and p.dtype==w.dtype and torch.isfinite(w).all(),"anchor structure")
        p.copy_(w)
    value=digest(weights)
    require(digest(params)==value,"backbone copy mismatch")
    return value


def install_anchor(anchors,n,params):
    from utils.checkpoint import load_checkpoint
    path,expected,_=anchors[n]
    require(sha(path)==expected,"anchor checkpoint changed")
    obj=load_checkpoint(str(path),map_location="cpu")
    require(obj["step"]==n and obj["ema"]["mu"]==.999,"anchor EMA")
    value=assign(params,obj["ema"]["shadow"])
    if n==STEPS:
        dest=path.parent.parent/"solver.pth"
        require(sha(dest)==EXPORT,"anchor export changed")
        export=torch.load(dest,weights_only=True,map_location="cpu")
        require(export["step"]==n and value==digest(export["ema"]["shadow"]),"deployment EMA mismatch")
    return value


def stream(loader):
    while True:
        for name,batch,size in loader:
            require(name=="all" and size==BATCH,"wrong native sampling")
            yield batch


@torch.no_grad()
def variation(gen,x):
    codes=torch.stack([gen(x,torch.full((len(x),),i,device=x.device,dtype=torch.long))
                       for i in range(4)])
    require(torch.isfinite(codes).all(),"nonfinite hypotheses")
    return dict(rms=float(codes.square().mean().sqrt()),
                between_puzzles=float(codes.std(1,unbiased=False).mean()),
                between_codes=float(codes.std(0,unbiased=False).mean()))


def train(args):
    out=args.out.absolute()
    job=os.environ.get("SLURM_JOB_ID","")
    require(job.isdigit() and job==out.name and args.anchor.name==ANCHOR
            and not (out/"c10.json").exists(),"new C10 allocation required")
    start=time.monotonic()
    fit=identity(args.arm,sha(out/"code.txt"))
    info=solver.gpu_setup(out)
    import pretrain as ebr
    solver.source(Path(ebr.__file__).resolve().parent)
    require(ebr.init_distributed()==(0,1),"single process required")
    device=torch.device("cuda")
    data=out/"arrays"
    arrays=solver.prepare(args.train,data)
    cfg=solver.configuration(ebr,data,SEED)
    sample=solver.sampler_check(ebr,cfg,arrays)
    _,anchors=contrast._jobs(solver,SEED,[(args.anchor,STATUS)])
    require(list(anchors)==list(range(INTERVAL,STEPS+1,INTERVAL)),"anchor sequence")
    ebr.seed_everything(SEED)
    loader,meta=solver.loader(ebr,cfg)
    torch.manual_seed(SEED)
    head=ebr.build_model(cfg,meta,device=device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(INIT_SEED)
        gen=c10_model.Generator(args.arm).to(device)
    c10_model.install(head.model.inner,gen,training=True)
    head.train()
    ebr.seed_attention_self_test(head,SEED)
    params=native_weights(head,gen)
    named=dict(gen.named_parameters())
    require(len(named)+len(params)==len(list(head.parameters())) and
            {id(v) for v in named.values()}.issubset({id(v) for v in head.parameters()}),
            "generator attachment mismatch")
    weights=list(named.values())
    opt=torch.optim.AdamW(weights,lr=rate(1),betas=(.9,.95),weight_decay=.01)
    ema=ebr.EMAHelper(mu=.999)
    ema.register(gen)
    require(named.keys()==ema.shadow.keys(),"EMA parameters")
    n=sum(v.numel() for v in weights)
    fixed=dict(job=job,identity=fit,training_only=True,initial=digest(named),sampler=sample,
               parameters=dict(native=1773064,extra=n,total=1773064+n),
               anchors={str(k):b[1] for k,b in anchors.items()},
               environment=dict(**info,torch=str(torch.__version__)))
    write(out/"c10.json",fixed)
    print("C10 initialized",args.arm,n,"parameters",flush=True)
    probe=torch.as_tensor(arrays["inputs"][:16],device=device,dtype=torch.long)
    sequence=stream(loader)
    checkpoints={}
    training_start=time.monotonic()
    for stage in anchors:
        frozen=install_anchor(anchors,stage,params)
        print("C10 frozen backbone",stage,frozen,flush=True)
        carry=None
        running=None
        for step in range(stage-INTERVAL+1,stage+1):
            batch=ebr.tree_to_device(next(sequence),device)
            if carry is None:
                carry=head.initial_carry(batch)
            head.zero_grad(set_to_none=True)
            carry,total,metrics,answer,_=head(carry=carry,batch=batch,return_keys=["logits"])
            loss=total/BATCH
            loss.backward()
            # All native tensors remain outside AdamW and the generator moving average.
            norm=torch.nn.utils.clip_grad_norm_(weights,1.,error_if_nonfinite=True)
            if step==1:
                grads={k:float(v.grad.float().norm()) if v.grad is not None else 0.
                       for k,v in named.items()}
                require(all(math.isfinite(g) for g in grads.values()) and max(grads.values())>0,
                        "missing first generator gradient")
                write(out/"gradients.json",grads)
            lr=rate(step)
            opt.param_groups[0]["lr"]=lr
            opt.step()
            ema.update(gen)
            with torch.no_grad():
                correct=(answer["logits"].argmax(-1)==carry.current_data["labels"]).all(-1)
                totals=torch.stack((carry.halted,correct&carry.halted)).reshape(2,-1,4).sum(1)
                values=torch.cat((loss.detach().float().reshape(1),norm.float().reshape(1),
                                  totals.flatten().float())).double()
                running=values if running is None else running+values
            if step==1 or step%100==0:
                window=1 if step==1 else 99 if step==100 else 100
                block=running.tolist()
                require(all(math.isfinite(t) for t in block) and block[1]>0,"training signals")
                elapsed=time.monotonic()-training_start
                halted,solved=list(map(int,block[2:6])),list(map(int,block[6:10]))
                item=dict(step=step,total_steps=STEPS,stage="train",anchor_step=stage,seed=SEED,
                          window=window,loss=block[0]/window,grad_norm=block[1]/window,lr=lr,
                          halted=halted,solved=solved,fit_seconds=elapsed,elapsed_s=time.monotonic()-start,
                          updates_per_s=step/elapsed,eta_minutes=elapsed*(STEPS-step)/step/60,
                          peak_bytes=torch.cuda.max_memory_allocated(),codes=variation(gen,probe))
                write(out/"progress.json",item)
                with (out/"metrics.jsonl").open("a") as log:
                    log.write(json.dumps(item,allow_nan=False)+"\n")
                print("C10 progress",json.dumps(item),flush=True)
                running=None
        require(frozen==digest(params),"native state drifted")
        require(all(torch.isfinite(p).all() for p in ema.shadow.values()),"EMA nonfinite")
        record=dict(job=job,identity=fit,step=stage,anchor=frozen,ema=ema.state_dict())
        h=save(out,f"gen-{stage}.pt",record)
        checkpoints[str(stage)]=dict(sha=h,anchor=frozen,ema=digest(ema.shadow))
        save(out,"optimizer.pt",dict(optimizer=opt.state_dict(),generator=gen.state_dict(),
                    step=stage,identity=fit,ema_hash=h))
        write(out/"checkpoints.json",checkpoints)
        print("C10 verified through",stage,flush=True)
    require(digest(ema.shadow)!=fixed["initial"],"no learned change")
    write(out/"done.json",dict(**fixed,step=STEPS,checkpoints=checkpoints,
                               progress=sha(out/"progress.json"),gradient=sha(out/"gradients.json")))
    print("C10 completed",args.arm,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=ARMS,required=True)
    for k in ("out","train","anchor"):
        cli.add_argument("--"+k,type=Path,required=True)
    train(cli.parse_args())
