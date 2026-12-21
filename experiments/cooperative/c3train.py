"""C3 training entry point. Run only inside the staged single-GH200 job."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import torch

from branches import load_base, prime, SEEDS
from challengers import Challenger
from controller import Controller
import credit
from feedback import strict, verify
from io_utils import sources, start, digest, save_json
from pg_cache import load_bank, signature, RANGES
from prior import BATCH, STEPS, RESERVED, LR, WARM, EMA, CHECKS, subsets, plan, rate
from recovery import observe, finish
from rollout import roll, deploy

CACHES = {17: ("9702898","068dceacc997f94e6cf1d55ed49d5080b561d1d9302188e33accfb9d5068211c"),
          53: ("9702899","1d4fd9345dc7505390902bfcc8a87d92fc0cb354f11af073d929a0bcda8d9de6")}
READERS = {17:"6d50cd2bb9d838ed5db44090833cd6a0ca373a6d14cca9f71bc64b3e3701fc38",
           53:"2d580d3e946c0bed65dd1620a2168204468a3df4082b6b8ad9d72a15c38eadcc"}
ARMS = ("private","single","linked")
SLOW = 3e-6


def verify_case(condition, message):
    if not condition:
        raise ValueError(message)


def frozen(readers,seed):
    path = readers/f"{seed}_no_energy_9600.pt"
    verify_case(digest(path)==READERS[seed],"wrong fixed reader")
    raw = torch.load(path,weights_only=True,map_location="cpu")
    verify_case((raw["step"],raw["seed"],raw["arm"])==(9600,seed,"no_energy"),
                "mismatched reader identity")
    reader = Challenger("no_energy").cuda().to(memory_format=torch.channels_last)
    reader.load_state_dict(raw["ema"],strict=True)
    return reader.eval().requires_grad_(False)


def controller(base,seed):
    c = base.config
    torch.manual_seed(456002+seed)
    return Controller(c.hidden_size,c.vocab_size,(c.board_height,c.board_width)).cuda()


def take(bank,ids):
    return {k:bank[k][ids] for k in ("x","y","p","grid","valid")}


@torch.no_grad()
def grade(reader, batch, out):
    x,y = batch["x"],batch["y"]
    grids = torch.cat((batch["grid"],out.grid),1)
    zeros = grids.new_zeros(grids.shape[:2],dtype=torch.float32)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        d = reader(x,grids,zeros,clocks=1)
    ok = strict(x,y,out.grid.transpose(0,1)[None])[0].T
    valid = torch.cat((batch["valid"],ok),1)
    have,pick,ids = credit.panels(grids,valid,d.score)
    verify_case(torch.equal(ids[:,1],d.choose()) and torch.isfinite(d.score).all(),
                "invalid reader decision")
    stats = {k:int(v.sum()) for k,v in credit.counts(valid,have,pick).items()}
    stats["exact"] = int((grids[torch.arange(len(x),device=x.device),ids[:,1]]==y).all(-1).sum())
    return credit.target(y,grids,valid),have,pick,stats


def norm(t):
    v = float(t.detach().float().norm())
    verify_case(math.isfinite(v) and v>0,"missing gradient")
    return v


def audit(base,net,reader,batch,seed,arm):
    x,p = batch["x"],batch["p"]
    draw = 75100000+seed*100000
    old = finish(base,observe(base,x,draw),None).grid
    off = deploy(base,net,x,p,draw,"off")
    verify_case(torch.equal(old,off.grid),"different native answers with guidance disabled")
    ref = deploy(base,net,x,p,draw,arm)
    alt = deploy(base,net,x,p.roll(1,0),draw,arm)
    effect = [float((a-b).abs().max()) for a,b in zip(ref.fields,alt.fields)]
    verify_case((arm=="private" and max(effect)==0 and torch.equal(ref.grid,alt.grid))
                or (arm!="private" and min(effect)>0),"incorrect source access")
    out = roll(base,net,x,p,draw,arm)
    for a,b in zip((ref.grid,ref.logp,*ref.intermediate,*ref.fields),
                   (out.grid,out.logp,*out.intermediate,*out.fields),strict=True):
        verify_case(torch.equal(a,b),"gradient replay changed deployment")
    goal,_,_,stats = grade(reader,batch,out)
    for field in out.fields:
        field.retain_grad()
    (-out.logp.gather(-1,goal[...,None]).sum()/goal.shape[0]).backward()
    grads = dict(first=norm(out.fields[0].grad),second=norm(out.fields[1].grad),
                 write=norm(net.write.weight.grad),key=norm(net.key.weight.grad),
                 level=norm(torch.stack([w.grad.norm() for w in base.level.parameters()
                                         if w.grad is not None])))
    x0 = out.x.unflatten(0,(4,len(x))).transpose(0,1)
    support = [((x0.float()+f.detach()).to(x0.dtype)!=x0).any(-1).sum(-1) for f in out.fields]
    active = [int(s.sum()) for s in support]
    verify_case(min(active)>0 and max(int(s.max()) for s in support)<=72,"invalid support after rounding")
    verify_case(all(p.grad is None for p in reader.parameters()),"reader update")
    base.zero_grad(set_to_none=True)
    net.zero_grad(set_to_none=True)
    return dict(native=True,replay=True,source_effect=effect,active=active,terminal_grads=grads,
                counts=stats,peak_bytes=torch.cuda.max_memory_allocated())


def clone(module):
    return {k:v.detach().clone() for k,v in module.state_dict().items()}


@torch.no_grad()
def development(base,net,reader,bank,diagnostic,seed,arm,ema):
    before = clone(base.level),clone(net)
    base.level.load_state_dict(ema["level"])
    net.load_state_dict(ema["controller"])
    base.eval()
    net.eval()
    records = {}
    for i,(name,split,ids) in enumerate((
            ("natural","dev",torch.arange(256)),("enriched","train",diagnostic))):
        for mode in (arm,"off"):
            totals = Counter()
            for j,g in enumerate(ids.split(8)):
                batch = take(bank[split],g.cuda())
                draw = 78100000+seed*100000+i*10000+10*j
                out = deploy(base,net,batch["x"],batch["p"],draw,mode)
                totals.update(grade(reader,batch,out)[-1])
            records[name+"_"+mode] = dict(totals)
    base.level.load_state_dict(before[0])
    net.load_state_dict(before[1])
    base.level.train()
    net.train()
    return records


def write(run,filename,record):
    tmp = run/"atomic.tmp"
    torch.save(record,tmp)
    tmp.replace(run/filename)
    return digest(run/filename)


def train(data,cache,readers,run,seed,arm,prior,deadline):
    verify_case(arm in ARMS and seed in SEEDS and not (data/"test.csv").exists(),"training inputs")
    start(run,seed)
    verify()
    verify_case((cache.name,digest(cache/"done.json"))==CACHES[seed] and
                RANGES=={"train":(16384,65536),"dev":(768,1024)},"cache receipt")
    bank = load_bank(data,cache,seed)
    groups,diagnostic = subsets(bank["train"]["valid"])
    verify_case(len(groups[2])==40960 and max(diagnostic.tolist())<RESERVED,"fit boundary")
    reader = frozen(readers,seed)
    base = load_base(data,seed).cuda().eval()
    base.level.requires_grad_(True).train()
    prime(base)
    net = controller(base,seed)
    config = dict(seed=seed,arm=arm,steps=STEPS,batch=BATCH,peak=[LR,SLOW],warm=WARM,ema=EMA,
                  code=sources(),reader=READERS[seed],cache=list(CACHES[seed]),
                  origin=signature(seed),strata=list(map(len,groups)),
                  controller_parameters=sum(w.numel() for w in net.parameters()),
                  level_parameters=sum(w.numel() for w in base.level.parameters()))
    save_json(run/"config.json",config)
    report = audit(base,net,reader,take(bank["train"],next(plan(groups,seed))[1].cuda()),seed,arm)
    print("audit",seed,arm,json.dumps(report,allow_nan=False))
    save_json(run/"audit.json",report)
    opt = torch.optim.AdamW([dict(params=net.parameters()),dict(params=base.level.parameters())],
                            betas=(.9,.95),weight_decay=.01,fused=True)
    ema = dict(controller=clone(net),level=clone(base.level))
    seen = torch.zeros(len(bank["train"]["x"]),dtype=torch.long)
    first,elapsed,trace = 0,0.,[]
    if prior:
        receipt = json.loads((prior/"progress.json").read_text())
        path = prior/"resume.pt"
        verify_case(digest(path)==receipt["sha256"],"resume hash")
        previous = torch.load(path,map_location="cpu",weights_only=True)
        verify_case(config==previous["config"] and previous["step"]==receipt["step"],"resume identity")
        net.load_state_dict(previous["controller"])
        base.level.load_state_dict(previous["level"])
        opt.load_state_dict(previous["optimizer"])
        for component,values in ema.items():
            for name,v in values.items():
                v.copy_(previous["ema"][component][name])
        first,elapsed,seen,trace = (previous[k] for k in ("step","seconds","seen","trace"))
        del previous
    begin = time.monotonic()
    stats,metrics,n = Counter(),Counter(),0
    for t,ids in plan(groups,seed):
        if t<=first:
            continue
        verify_case(int(ids.min())>=RESERVED,"reserved fitting row")
        seen.index_add_(0,ids,torch.ones_like(ids))
        batch = take(bank["train"],ids.cuda())
        for group,peak in zip(opt.param_groups,(LR,SLOW),strict=True):
            group["lr"] = rate(t)*peak/LR
        opt.zero_grad(set_to_none=True)
        draw = 46100000+seed*100000+10*t
        out = roll(base,net,batch["x"],batch["p"],draw,arm)
        goal,have,pick,counts = grade(reader,batch,out)
        loss,nll = credit.loss(out.logp,out.intermediate,goal,have,pick)
        loss.backward()
        norms = [float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
                 for m in (net,base.level)]
        opt.step()
        with torch.no_grad():
            for name,m in (("controller",net),("level",base.level)):
                for key,value in m.state_dict().items():
                    if value.is_floating_point():
                        ema[name][key].lerp_(value,1-EMA)
                    else:
                        ema[name][key].copy_(value)
        stats.update(counts)
        metrics.update(loss=float(loss.detach()),nll=float(nll),controller_grad=norms[0],level_grad=norms[1])
        n += 1
        del out,loss
        stop = time.time()>=deadline
        if t in (1,10,25,50) or t%100==0 or t in CHECKS or stop:
            point = dict(step=t,updates=n,unique=int((seen>0).sum()),max_reuse=int(seen.max()),
                         counts=dict(stats),mean={k:v/n for k,v in metrics.items()},
                         seconds=round(elapsed+time.monotonic()-begin,3),
                         peak_bytes=torch.cuda.max_memory_allocated())
            print("fit",seed,arm,json.dumps(point,allow_nan=False))
            if t in CHECKS:
                point["dev"] = development(base,net,reader,bank,diagnostic,seed,arm,ema)
                print("development",seed,arm,t,json.dumps(point["dev"]))
            trace.append(point)
            save_json(run/"trace.json",trace)
            stats.clear()
            metrics.clear()
            n=0
        if t%250==0 or stop:
            seconds = elapsed+time.monotonic()-begin
            state = dict(config=config,step=t,controller=net.state_dict(),level=base.level.state_dict(),
                         optimizer=opt.state_dict(),ema=ema,seen=seen,trace=trace,seconds=seconds)
            sha = write(run,"resume.pt",state)
            save_json(run/"progress.json",dict(step=t,seconds=seconds,sha256=sha))
            if stop and t<STEPS:
                print("time guard",t)
                raise SystemExit(75)
    verify_case(int(seen.sum())==BATCH*STEPS and trace[-1]["step"]==STEPS,"incomplete fitting")
    final = write(run,"ema_6000.pt",dict(config=config,step=STEPS,**ema))
    save_json(run/"done.json",dict(seed=seed,arm=arm,step=STEPS,sha256=final,
                                  seconds=elapsed+time.monotonic()-begin))
    print("complete",seed,arm,final)


if __name__=="__main__":
    data,cache,readers,run,seed,arm,prior,deadline = sys.argv[1:]
    train(Path(data),Path(cache),Path(readers),Path(run),int(seed),arm,
          None if prior=="none" else Path(prior),int(deadline))
