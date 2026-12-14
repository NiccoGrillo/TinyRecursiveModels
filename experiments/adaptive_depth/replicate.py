"""Locked sixteen-step comparison. Both execution modes use the same label-free policy."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256
from .live import take,put
from .roll import HERE,N,observe,prefix,trial,trial_input
from .schedule import choose_pool
from .score import native

LANES = {"cycle":(0,1),"sites":(0,2),"other":(3,4),"sham":(5,5),"early":(0,1)}
ARMS = ("serial","every",*LANES)
DEPTH = 126
STAGES = 15
NATIVE = 16


def arguments():
    p = argparse.ArgumentParser()
    for name in ("weights","config","data","fresh","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",type=int,required=True)
    a = p.parse_args()
    a.batch = N
    a.device = "cuda"
    assert 0<=a.mode<4 and torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return a


def route(arm,initial,stop,advance,probe):
    """The callbacks return scores only. Each is invoked after reserving its cost."""
    assert arm in ARMS and initial.shape==stop.shape==(N,)
    depth = np.zeros(N,int)
    work = np.full(N,6,int)
    saved = np.zeros(N,int)
    offers = np.zeros(N,int)
    best = initial.copy()
    current = initial.copy()
    active = ~stop
    after = np.zeros(N,bool)
    remain = np.array([640])
    quantum = 1 if arm=="every" else 4
    dispatch = 6
    for _ in range(120//quantum):
        chosen = choose_pool(active,current,remain,quantum)
        if not chosen.any():
            break
        pair = chosen & ~after & (arm in LANES)
        if arm=="early":
            pair &= depth==0
        work[chosen] += quantum
        # All members in a repeated schedule are at the same phase.
        assert not (pair.any() and (chosen&~pair).any())
        ids = np.flatnonzero(chosen)
        if pair.any():
            stages = depth[ids]//4
            assert np.all(stages<STAGES) and (depth[ids]%4==0).all()
            offers[ids] |= 1<<stages
            conf = probe(ids,stages,LANES[arm])
            assert conf.shape==(len(ids),2)
            for lane in (0,1):
                improves = conf[:,lane]>best[ids]
                winners = ids[improves]
                saved[winners] = 121+6*stages[improves]+LANES[arm][lane]
                best[winners] = conf[improves,lane]
            dispatch += 2
        else:
            conf = advance(ids,depth[ids],quantum)
            assert conf.shape==(len(ids),quantum)
            for k in range(quantum):
                depth[ids] += 1
                current[ids] = conf[:,k]
                winners = ids[current[ids]>best[ids]]
                saved[winners] = depth[winners]
                best[winners] = current[winners]
            dispatch += quantum
        after[chosen] = pair[chosen]
        active[chosen] = (best[chosen]<.98)&(work[chosen]<DEPTH)
    assert (work<=DEPTH).all() and work.sum()+remain.item()==N*NATIVE and remain.item()>=0
    assert np.array_equal(work,6+depth+4*np.array([int(m).bit_count() for m in offers]))
    return work,depth+6,offers,saved,dispatch


def fixed(obs,arm):
    stop,score,pc = obs
    def advance(i,d,q):
        return score[i[:,None],d[:,None]+np.arange(1,q+1)]
    def probe(i,k,lanes):
        return pc[i,k][:,list(lanes)]
    return route(arm,score[:,0],stop,advance,probe)


@torch.inference_mode()
def bank(model,x,y):
    b,_,_,s,p,c,g,stop = prefix(model,x)
    probs,grids = [c],[g]
    child_scores,child_grids = [],[]
    for d in range(120):
        if d%4==0 and d//4<STAGES:
            trials = [observe(trial(model,s,b,p,k)[1],b["inputs"]) for k in (0,1,2,3,4,-1)]
            child_scores.extend(r[1] for r in trials)
            child_grids.extend(r[2] for r in trials)
        s,z = model.step(s,b)
        p,c,g = observe(z,b["inputs"])
        probs.append(c)
        grids.append(g)
        if d%4==1 and d//4<STAGES:
            assert torch.equal(child_grids[-1],g) and torch.equal(child_scores[-1],c)
    scores = torch.stack(probs,1).cpu().numpy()
    pc = torch.stack(child_scores,1).view(N,STAGES,6).cpu().numpy()
    assert np.isfinite(scores).all() and np.isfinite(pc).all()
    # All saved indices are selected before reading accuracy.
    obs = stop.cpu().numpy(),scores,pc
    runs = {a:fixed(obs,a) for a in ARMS}
    truth = torch.as_tensor(y,device="cuda")
    counts = (torch.stack(grids+child_grids,1)==truth[:,None]).sum(-1).cpu().numpy()
    results = {a:np.stack((counts[np.arange(N),r[3]],*r[:4]),axis=1) for a,r in runs.items()}
    return results,counts[:,:121],obs[0]

@torch.inference_mode()
def compact(model,x,arm):
    b,_,_,s,p,c,g,stop = prefix(model,x)
    # Store only candidates actually seen. Unvisited grid indices are never returned.
    records = torch.empty((N,121+6*STAGES,81),dtype=g.dtype,device=g.device)
    records[:,0] = g
    def advance(i,d,q):
        rows = torch.as_tensor(i,device=g.device)
        main = take(s,rows)
        obs = {k:v[rows] for k,v in b.items()}
        offsets = torch.as_tensor(d,device=g.device)
        scores = []
        for j in range(q):
            main,z = model.step(main,obs)
            now,value,out = observe(z,obs["inputs"])
            records[rows,offsets+j+1] = out
            scores.append(value)
        p[rows] = now
        put(s,rows,main)
        return torch.stack(scores,1).cpu().numpy()

    def probe(i,k,lanes):
        rows = torch.as_tensor(i,device=g.device)
        copies = rows.repeat_interleave(2)
        obs = {name:v[copies] for name,v in b.items()}
        inp = b["inputs"][rows]
        choices = [inp if u==5 else trial_input(inp,p[rows],u) for u in lanes]
        proposals = torch.stack(choices,1).flatten(0,1)
        child,_ = model.step(take(s,copies),dict(obs,inputs=proposals))
        _,z = model.step(child,obs)
        _,score,out = observe(z,obs["inputs"])
        offset = 121+6*torch.as_tensor(k,device=g.device)
        for j,u in enumerate(lanes):
            if j and lanes[0]==u:
                assert torch.equal(out[::2],out[1::2]) and torch.equal(score[::2],score[1::2])
            records[rows,offset+u] = out[j::2]
        return score.view(-1,2).cpu().numpy()

    w,d,offers,winner,calls = route(arm,c.cpu().numpy(),stop.cpu().numpy(),advance,probe)
    answer = records[torch.arange(N,device=g.device),torch.as_tensor(winner,device=g.device)]
    return answer.cpu().numpy(),w,d,offers,winner,calls


def main():
    args = arguments()
    model,base = setup(args)
    assert model.config.halt_max_steps==NATIVE and not model.model.training
    assert sha256(args.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    manifest = json.loads((HERE/"replication.json").read_text())
    assert sha256(args.fresh)==manifest["held_sha"] and manifest["adaptive"]==sha256(HERE/"cohort.json")
    with np.load(args.fresh,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==manifest["ids"] and len(set(ids))==4096
        other = json.loads((HERE/"cohort.json").read_text())["ids"]
        assert not set(ids)&set(other+base["train_ids"].tolist()+base["cal_ids"].tolist())
        sl = slice(args.mode*1024,(args.mode+1)*1024)
        ids,x,y = ids[sl],io["x"][sl],io["y"][sl]
    meta = dict(shard=args.mode,ids=ids,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
         sources={k:sha256(HERE/k) for k in ("REPLICATION.md","replication.json","replicate.py",
             "replicate_data.py","replicate.slurm","live.py","score.py","schedule.py","roll.py")},
         checkpoint=sha256(args.weights),config=sha256(args.config),fresh=sha256(args.fresh))
    bench = {a:[] for a in ARMS}
    track,exits = [],[]
    start = perf_counter()
    for i in range(0,len(x),N):
        policies,counts,stop = bank(model,x[i:i+N],y[i:i+N])
        track.append(counts)
        exits.extend(stop.tolist())
        for a,z in policies.items():
            bench[a].extend(z.tolist())
        if (i+N)%256==0:
            print("fixed",i+N,round(perf_counter()-start,1),flush=True)
    ref = np.concatenate(track)
    warm = base["cal_x"][:N]
    meta.update(fixed=bench,exit=exits,track=ref.tolist(),fixed_seconds=perf_counter()-start)
    meta["native"] = native(model,x,NATIVE,warm,y,ref)
    clock = {a:[] for a in ARMS}
    dispatch = {a:[] for a in ARMS}
    runs = {a:[] for a in ARMS}
    gen = np.random.default_rng(16+args.mode)
    for a in ARMS:
        compact(model,warm,a)
    for i in range(0,len(x),N):
        for a in gen.permutation(ARMS):
            torch.cuda.synchronize()
            then = perf_counter()
            g,w,d,o,k,n = compact(model,x[i:i+N],a)
            torch.cuda.synchronize()
            clock[a].append(1000*(perf_counter()-then))
            dispatch[a].append(n)
            runs[a].extend(np.stack(((g==y[i:i+N]).sum(1),w,d,o,k),1).tolist())
        if (i+N)%256==0:
            print("compact",i+N,round(perf_counter()-start,1),flush=True)
    meta.update(live=runs,ms=clock,calls=dispatch,peak_cuda=torch.cuda.max_memory_allocated(),
                total_seconds=perf_counter()-start)
    file = args.out/"replication.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",args.mode,sha256(file),flush=True)


if __name__=="__main__":
    main()
