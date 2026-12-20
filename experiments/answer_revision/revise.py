"""Fit on verified cached training outcomes. Never stage a test table here.

python -u revise.py DATA RUN CACHE READERS audit SEED
python -u revise.py DATA RUN CACHE READERS train SEED AUDIT_ID paired|private
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from challengers import Challenger
from feedback import strict, verify
from io_utils import sources, start, digest, save_json
from pg_cache import load_bank, signature, RANGES
from revision import (Revision, ARMS, BATCH, CHECKS, EMA, PEAK, WARM, K, RESERVED, ROUNDS,
                      STEPS, gather, objective, plan, rate, subsets, target)


CACHES = {17:"9702898",53:"9702899"}
READERS = {17:"6d50cd2bb9d838ed5db44090833cd6a0ca373a6d14cca9f71bc64b3e3701fc38",
           53:"2d580d3e946c0bed65dd1620a2168204468a3df4082b6b8ad9d72a15c38eadcc"}
METRICS = ("loss","nll","rank","final_nll","edit_rate","target_rate","direct_copy_rate",
           "edit_recall","gradient")
EVENTS = ("layouts","source_empty","base_selected","available","selected","added",
          "rescued","harmed","failed_selected","novel_valid","requires_new",
          "unique_revised","different_workers","successful_workers","repaired_workers",
          "spoiled_workers","changed_cells","copied_peer_cells","unsupported_cells",
          "single_copy_repairs","multi_copy_repairs","novel_repairs")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def identity(cache,seed):
    return dict(seed=seed, code=sources(), reader=READERS[seed],
                cache={str(s):dict(job=j,sha=digest(cache.parent/j/"done.json"),source=signature(s))
                       for s,j in CACHES.items()})


def load(data,cache,readers,seed):
    verify()
    check(cache.name == CACHES[seed] and RANGES["train"] == (16384,65536), "registered caches")
    bank = load_bank(data,cache,seed)
    other, = [s for s in CACHES if s != seed]
    sibling = load_bank(data,cache.parent/CACHES[other],other)["train"]
    train = bank["train"]
    check(all(torch.equal(train[k],sibling[k]) for k in ("x","y")), "different source rows")
    # No reserved sibling proposal or diagnostic label enters a sampled target.
    # Keep a compact label pool independent of sister histories and parameters.
    train["sister"] = sibling["grid"]
    train["sister_valid"] = sibling["valid"]
    del sibling
    groups,diagnostic = subsets(train["valid"])
    check(len(groups[2]) == 40960 and max(diagnostic.tolist()) < RESERVED, "training boundary")
    reader = frozen(readers,seed)
    torch.manual_seed(481004+seed)
    net = Revision().cuda()
    return bank,groups,diagnostic,reader,net


def frozen(readers,seed):
    path = readers/f"{seed}_no_energy_9600.pt"
    check(digest(path) == READERS[seed], "wrong fixed reader")
    raw = torch.load(path,weights_only=True,map_location="cpu")
    check((raw["step"],raw["seed"],raw["arm"]) == (9600,seed,"no_energy"),
          "mismatched reader identity")
    reader = Challenger("no_energy").cuda().to(memory_format=torch.channels_last)
    reader.load_state_dict(raw["ema"],strict=True)
    return reader.eval().requires_grad_(False)


def orient(t,g,axis=-1):
    if g == 0:
        return t
    a = axis % t.ndim
    h = t.unflatten(a,(30,30))
    if g >= 4:
        h = h.flip(a+1)
    return torch.rot90(h,g%4,(a,a+1)).flatten(a,a+1).contiguous()


def training_batch(train,ids,order,mask,g):
    check(int(ids.min()) >= RESERVED, "reserved layout in fitting batch")
    ids,order,mask = (t.to(train["x"].device) for t in (ids,order,mask))
    x,grid,p = (train[k][ids] for k in ("x","grid","p"))
    y = target(grid,train["y"][ids],train["valid"][ids],
               train["sister"][ids],train["sister_valid"][ids])
    observations = orient(x,g),orient(grid,g),orient(p,g,-3),order
    return observations,orient(gather(y,order),g),mask


def update(net,arm,batch):
    observations,y,mask = batch
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out = net(*observations,arm,drop=mask)
        loss,stats = objective(out,y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        guess = out.grid
        edited,needed = guess != out.anchor,y != out.anchor
        exact = ((guess == y) & needed).sum()/needed.sum().clamp_min(1)
        aux = torch.stack((edited.float().mean(),needed.float().mean(),
                           ((guess == out.peer) & edited).float().mean(),exact,norm))
        return torch.cat((loss.detach()[None],stats,aux))


def values(row):
    return dict(zip(METRICS,row.tolist(),strict=True))


@torch.no_grad()
def choose(reader,x,grid):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        dec = reader(x,grid,grid.new_zeros(grid.shape[:2],dtype=torch.float32),clocks=1)
    check(torch.isfinite(dec.score).all(), "nonfinite choice")
    return dec.choose()


@torch.no_grad()
def events(x,y,grid,valid,order,out,reader):
    """Diagnostics only. Complete all choices before calling the outcome scorer."""
    g = out.grid
    picked_native = choose(reader,x,grid)
    picked = choose(reader,x,torch.cat((grid,g),1))
    h = strict(x,y,g.transpose(0,1)[None])[0].T
    old = valid.gather(1,picked_native[:,None]).squeeze(1)
    chosen = torch.cat((valid,h),1).gather(1,picked[:,None]).squeeze(1)
    empty = ~valid.any(1)
    changed = (g != out.anchor)
    start = gather(valid,order)
    novel = (g[:,:,None] != grid[:,None]).any(-1).all(-1)
    absent = (g[:,:,None] != grid[:,None]).all(2)
    unsupported = (g != out.peer) & changed
    from_peer = (g == out.peer) & changed
    repairs = h & ~start
    in_pair = ~unsupported.any(2)
    data = (torch.ones_like(old),empty,old,~empty | h.any(1),chosen,
            empty & h.any(1),chosen & ~old,old & ~chosen,empty & chosen,
            (h & novel).any(1),empty & (h & absent.any(-1)).any(1),
            novel,changed.any(-1),h,repairs,start & ~h,changed,from_peer,unsupported,
            repairs & in_pair & (changed.sum(-1) == 1),
            repairs & in_pair & (changed.sum(-1) > 1),
            repairs & ~in_pair)
    return torch.stack([t.sum() for t in data])


@torch.no_grad()
def development(net,reader,bank,diagnostic,seed,arm,ema):
    saved = {k:v.detach().clone() for k,v in net.named_parameters()}
    net.load_state_dict(ema,strict=True)
    net.eval()
    result = {}
    for j,(name,split) in enumerate((("dev","dev"),("reserved","train"))):
        src = bank[split]
        ids = torch.arange(len(src["x"]),device=src["x"].device) if j==0 else diagnostic
        rng = torch.Generator().manual_seed(765431+seed+j*1000)
        orders = torch.rand(len(ids),K,generator=rng).argsort(1).to(ids.device)
        groups = []
        for i in range(0,len(ids),16):
            batch = ids[i:i+16]
            x,y,g,p,v = (src[k][batch] for k in ("x","y","grid","p","valid"))
            o = orders[i:i+16]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out = net(x,g,p,o,arm)
            groups.append(events(x,y,g,v,o,out,reader))
        result[name] = dict(zip(EVENTS,torch.stack(groups).sum(0).tolist(),strict=True))
    net.load_state_dict(saved,strict=True)
    net.train()
    return result


def positive(grad):
    norm = float(grad.float().norm()) if grad is not None else 0.
    check(0 < norm < float("inf"), "absent or invalid gradient")
    return norm


@torch.no_grad()
def parity(net,batch):
    obs,y,_ = batch
    x,g,p,order = obs
    def run(arm,mode="policy"):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return net(*obs,arm,mode=mode)
    paired = run("paired")
    own = run("private")
    off = run("paired","own")
    check(torch.equal(own.stages[-1].logp,off.stages[-1].logp), "private mismatch")
    # Perturb every next peer, checking output slot zero remains isolated when private.
    z,w = g.clone(),p.clone()
    ix = torch.arange(len(x),device=x.device)
    z[ix,order[:,1]] = 0
    w[ix,order[:,1]] = 0
    with torch.autocast("cuda",dtype=torch.bfloat16):
        isolated = net(x,z,w,order,"private")
    check(torch.equal(own.stages[-1].logp[:,0],isolated.stages[-1].logp[:,0]),
          "private lane leaked another proposal")
    result = {}
    for mode in ("own","displace","unlinked"):
        other = run("paired",mode)
        result[mode] = positive(paired.stages[-1].logp-other.stages[-1].logp)
    for stage in paired.stages:
        check(torch.isfinite(stage.logp).all() and
              (stage.logp.exp().sum(-1)-1.).abs().amax() < 1.e-5, "invalid probabilities")
    check(torch.equal(paired.anchor,gather(g,order)) and
          torch.equal(paired.peer,paired.anchor.roll(-1,1)), "misaligned witnesses")
    result.update(changed_targets=int((paired.anchor != y).sum()),
                  correct_anchors=int((paired.anchor == y).all(-1).sum()),
                  disagreement=int((paired.peer != paired.anchor).sum()))
    return result


def audit(data,run,cache,readers,seed):
    ident = identity(cache,seed)
    bank,groups,diagnostic,reader,net = load(data,cache,readers,seed)
    draws = iter(plan(groups,seed,12))
    batch = training_batch(bank["train"],*next(draws)[1:])
    checked = parity(net.eval(),batch)
    net.train()
    gradients = {}
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        stats = update(net,arm,batch)
        check(torch.isfinite(stats).all(), "nonfinite audit")
        gradients[arm] = {k:positive(v.grad) for k,v in (
            ("history",net.history[0].weight),("local",net.local[0].weight),
            ("attention",net.global_block.qkv[1].weight),("feedback",net.embed.weight),
            ("output",net.head[-1].weight))}
        gradients[arm].update({k:positive(v) for k,v in (
            ("new",net.head[-1].weight.grad[:-2]),("gate",net.head[-1].weight.grad[-2]),
            ("pointer",net.head[-1].weight.grad[-1]))})
    print("verified",checked,gradients)
    opt = torch.optim.AdamW(net.parameters(),lr=PEAK,betas=(.9,.95),weight_decay=.01,fused=True)
    torch.cuda.reset_peak_memory_stats()
    records = []
    for i,arm in enumerate(ARMS*5):
        torch.cuda.synchronize()
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        arr = training_batch(bank["train"],*next(draws)[1:])
        output = update(net,arm,arr)
        opt.step()
        torch.cuda.synchronize()
        seconds = time.monotonic()-tic
        check(torch.isfinite(output).all(), "nonfinite preflight")
        records.append(dict(arm=arm,seconds=seconds,**values(output)))
    probe = development(net,reader,bank,diagnostic.cuda(),seed,"paired",
                        {k:v.detach().clone() for k,v in net.named_parameters()})
    check(probe["reserved"]["source_empty"] == 128, "wrong reserved diagnostics")
    seconds = sum(r["seconds"] for r in records[2:])/(len(records)-2)
    report = dict(status="pass",identity=ident,seconds=seconds,estimated_update_hours=seconds*STEPS/3600,
                  peak_bytes=torch.cuda.max_memory_allocated(),parameters=sum(v.numel() for v in net.parameters()),
                  replay=checked,gradients=gradients,timing=records,probe=probe,
                  train_groups=list(map(len,groups)),diagnostic_ids=diagnostic.tolist())
    save_json(run/"audit.json",report)
    print("accepted",seconds,report["estimated_update_hours"],report["peak_bytes"])


def train(data,run,cache,readers,seed,audit_dir,arm):
    check(arm in ARMS, "unknown arm")
    ident = identity(cache,seed)
    path = audit_dir/"audit.json"
    audit = json.loads(path.read_text())
    check(audit["status"] == "pass" and audit["identity"] == ident, "unmatched audit")
    bank,groups,diagnostic,reader,net = load(data,cache,readers,seed)
    check(audit["diagnostic_ids"] == diagnostic.tolist(), "diagnostics changed")
    params = list(net.parameters())
    ema = {k:p.detach().clone() for k,p in net.named_parameters()}
    check(set(ema) == set(net.state_dict()), "persistent non-EMA state")
    opt = torch.optim.AdamW(params,lr=PEAK,betas=(.9,.95),weight_decay=.01,fused=True)
    cfg = dict(identity=ident,seed=seed,arm=arm,steps=STEPS,rounds=ROUNDS,batch=BATCH,ema=EMA,
               warmup=WARM,peak_lr=PEAK,parameters=sum(p.numel() for p in params),
               audit=audit_dir.name,audit_sha=digest(path),reserved=RESERVED,
               train_groups=list(map(len,groups)),diagnostic_ids=diagnostic.tolist())
    save_json(run/"config.json",cfg)
    print("training",seed,arm,cfg["parameters"],cfg["train_groups"])
    schedule = hashlib.sha256()
    seen = torch.zeros(len(bank["train"]["x"]),dtype=torch.long)
    diagnostic = diagnostic.cuda()
    torch.cuda.reset_peak_memory_stats()
    timer = time.monotonic()
    metrics, history = [],{}
    for t,ids,order,mask,g in plan(groups,seed):
        schedule.update(ids.numpy().tobytes()+order.numpy().tobytes()+mask.numpy().tobytes()+bytes([g]))
        seen.index_add_(0,ids,torch.ones_like(ids))
        batch = training_batch(bank["train"],ids,order,mask,g)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(t)
        stats = update(net,arm,batch)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()),params,1.-EMA)
        metrics.append(stats)
        if t in (1,10,250) or t%100 == 0:
            row = dict(step=t,updates=len(metrics),draws=t*BATCH,unique=int((seen>0).sum()),
                       max_reuse=int(seen.max()),**values(torch.stack(metrics).mean(0)))
            if t in CHECKS:
                history[t] = development(net,reader,bank,diagnostic,seed,arm,ema)
                row.update(history[t])
            row.update(seconds=round(time.monotonic()-timer,3),peak_bytes=torch.cuda.max_memory_allocated())
            text = json.dumps(row,allow_nan=False)
            with (run/"train.jsonl").open("a") as f:
                print(text,file=f)
            print(text)
            metrics.clear()
        if t in CHECKS:
            fitted = run/f"ema_{t}.pt"
            torch.save(dict(ema=ema,step=t,seed=seed,arm=arm,config=cfg,
                            schedule_sha=schedule.hexdigest()),run/"saving.tmp")
            (run/"saving.tmp").replace(fitted)
    done = dict(arm=arm,seed=seed,config=cfg,steps=STEPS,schedule_sha=schedule.hexdigest(),
                unique=int((seen>0).sum()),ema_sha=digest(fitted),seconds=time.monotonic()-timer,
                development=history)
    save_json(run/"done.json",done)
    print("complete",done["ema_sha"])


def main(data,run,cache,readers,task,seed,*args):
    check(seed in CACHES and cache.name == CACHES[seed] and not (data/"test.csv").exists(),
          "use registered training data only")
    start(run,seed)
    if task == "audit" and not args:
        audit(data,run,cache,readers,seed)
    elif task == "train" and len(args)==2 and args[0].isdecimal():
        train(data,run,cache,readers,seed,run.parent/args[0],args[1])
    else:
        raise ValueError("use audit SEED or train SEED AUDIT_ID ARM")


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:5]),sys.argv[5],int(sys.argv[6]),*sys.argv[7:])
