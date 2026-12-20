"""Ordinary private-reader budgets. Score only the candidates visible at the stop."""
import math
import time
import torch
from torch.nn import functional as F

if __package__:
    from .reader import Decision, representatives
else:
    from reader import Decision, representatives

PRIMARY = ((2,42),(2,84),(4,42),(2,168),(4,84),(8,42),(4,168),(8,84),(8,168))
WIDE = ((8,168),(16,84),(32,42))
READS = {42:(0,),84:(0,1),168:(0,1,2)}


def indices(width,k,t):
    if k>width or k<1 or t not in READS:
        raise ValueError("unavailable budget")
    return [width*clock+i for clock in READS[t] for i in range(k)]


def visible(m,x,y,energy,k,t):
    """Same private head and features, explicit clock labels and no dummy rows."""
    b,c,l = y.shape
    if (m.arm!="private" or c!=k*len(READS[t]) or energy.shape!=(b,c) or x.shape!=(b,l)
            or l!=math.prod(m.shape)):
        raise ValueError("expected an aligned visible bank and a private reader")
    raw,one = m.symbols[x.long()],m.symbols[y.long()]
    counts = one.sum(2)-raw.sum(1,keepdim=True)
    a,broadcast = m.context(one,k,"private")
    h = torch.cat((raw[:,None].expand_as(one),one,a,broadcast),-1)
    h = m.stem(h.reshape(b*c,*m.shape,-1).movedim(-1,1))
    local = m.local(m.blocks(h)).flatten(2).float()
    pooled = torch.cat((local.mean(2),local.amax(2),local.amin(2)),1).reshape(b,c,-1)
    labels = m.clock[:len(READS[t]),None].expand(-1,k,-1).reshape(1,c,3).expand(b,c,-1)
    e = (energy.float()-600)/40
    features = torch.cat((pooled,labels,e[...,None],counts/math.sqrt(l)),-1)
    logit = m.confidence(features).squeeze(-1).float()
    extent = (counts*m.frequency).sum(-1)
    score = logit+extent-F.softplus(m.cost)*e
    return Decision(score,logit,extent,representatives(y,energy))


def choose(m,x,y,e,k,t):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        d = visible(m,x,y,e,k,t)
    return d.choose(),torch.isfinite(d.score).all()


def evaluate_bank(m,x,y,e,width,batch):
    cases = PRIMARY if width==8 else WIDE
    if (width,batch) not in ((8,16),(32,4)):
        raise ValueError("unexpected draw")
    results = {}
    check = []
    for k,t in cases:
        columns = torch.tensor(indices(width,k,t),device=x.device)
        winners = []
        for i in range(0,len(x),batch):
            sl = slice(i,i+batch)
            a = y[sl].index_select(1,columns)
            b = e[sl].index_select(1,columns)
            pick,ok = choose(m,x[sl],a,b,k,t)
            check.append(ok)
            winners.append(columns[pick])
        results[f"{k}_{t}"] = torch.cat(winners).byte().cpu().numpy()
    if not bool(torch.stack(check).all()):
        raise ValueError("nonfinite choice")
    return results


def generate(base,x,k,t,seed):
    """Plain continuation in the paired solver's packing. Stop as soon as possible."""
    from backbone import step, fresh, energy
    n = len(x)
    inp = base.input_embeddings(x).repeat(k,1,1)
    half = inp[:k*n//2]
    torch.cuda.manual_seed(seed)
    z = fresh(base,inp)
    readings = []
    for seg in range(1,1+t//42):
        torch.cuda.manual_seed(seed+seg)
        for _ in range(30):
            z = step(base,z,inp)
        a,b = z.chunk(2)
        for _ in range(12):
            ea,eb = [.4*torch.randn_like(v.unflatten(0,(k//2,n))).flatten(0,1) for v in (a,b)]
            a,b = step(base,a,half,ea),step(base,b,half,eb)
        z = torch.cat((a,b))
        if seg==3:
            continue
        def read(w):
            e = energy(base,w,half).reshape(k//2,n)
            grid = base.decode(w).argmax(-1).unflatten(0,(k//2,n)).byte()
            return e,grid
        def stack(u,v):
            return torch.stack((u,v),dim=1).flatten(0,1).transpose(0,1).contiguous()
        (ea,ga),(eb,gb) = read(a),read(b)
        readings.append((stack(ea,eb),stack(ga,gb)))
    return tuple(torch.cat(series,1) for series in zip(*readings,strict=True))


def speed(data,dev,model,seed):
    """Check 8x168 parity on development before measuring compact standalone runs."""
    from branches import load_base, prime
    from collect import simulate
    base = load_base(data,seed).cuda().eval()
    # The released attention kernel validates derivatives before inference.
    with torch.enable_grad():
        prime(base)
    x = dev[:16]
    e,y,_ = simulate(base,x,68900+seed)
    g,h = generate(base,x,8,168,68900+seed)
    if not torch.equal(g,e) or not torch.equal(h,y):
        raise ValueError("native packing replay")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        ordinary = model(x,y,e)
        probe = visible(model,x,y,e,8,168)
    if not torch.equal(ordinary.score,probe.score) or not torch.equal(ordinary.keep,probe.keep):
        raise ValueError("private score mismatch")
    stats = {}
    for batch,cases in ((16,PRIMARY),(4,WIDE)):
        rows = torch.arange(batch,device=dev.device)
        for k,t in cases:
            def timed(i,learned):
                sample = dev[batch*i:batch*(i+1)]
                e,y = generate(base,sample,k,t,7812000+seed+100*i)
                index = choose(model,sample,y,e,k,t)[0] if learned else e.argmin(1)
                return y[rows,index]
            for learned in (False,True):
                timed(0,learned)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            times = {"energy":[],"private":[]}
            for i in range(6):
                for learned in ((True,False) if i%2 else (False,True)):
                    start = time.perf_counter()
                    timed(i,learned)
                    torch.cuda.synchronize()
                    times["private" if learned else "energy"].append(time.perf_counter()-start)
            stats[f"{batch}_{k}_{t}"] = dict(batch=batch,steps=k*t,nominees=k*len(READS[t]),
                  extra_peak=torch.cuda.max_memory_allocated()-resident,seconds=times)
            print("timed",seed,batch,k,t)
    return stats
