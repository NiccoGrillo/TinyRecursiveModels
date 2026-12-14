"""Post hoc single-lane reduction. No trained head or solver access."""
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256
from .live import take,put
from .roll import HERE,N,observe,prefix,trial,trial_input
from .schedule import choose_pool
from .replicate import arguments

POLICIES = ("pair","top4","second4","alternate4","top2","second2","alternate2")


def allocate(arm,initial,stop,advance,probe):
    """Scores only. All survivors in a round share the same scheduled action."""
    assert arm in POLICIES
    two = arm=="pair"
    spacing = 4 if two else int(arm[-1])
    remain = np.array([640])
    active = ~stop
    current = initial.copy()
    best = initial.copy()
    work = np.full(N,6,int)
    depth = np.full(N,6,int)
    tries = np.zeros(N,int)
    index = np.zeros(N,int)
    calls = 6
    for j in range(30):
        lanes = (0,1) if two else ((j%2,) if arm.startswith("alternate") else (int(arm.startswith("second")),))
        for test,cost in ((True,2*len(lanes)),(False,spacing)):
            select = choose_pool(active,current,remain,cost)
            if not select.any():
                assert work.sum()+remain.item()==1024 and (work<=126).all()
                assert np.array_equal(work,depth+tries*(4 if two else 2))
                return work,depth,tries,index,calls
            ids = np.flatnonzero(select)
            work[ids] += cost
            d = j*spacing
            assert np.all(depth[ids]==d+6)
            if test:
                values = probe(ids,d,lanes)
                tries[ids] += 1
                keys = [121+d+l for l in lanes]
                calls += 2
            else:
                values = advance(ids,d,cost)
                depth[ids] += cost
                current[ids] = values[:,-1]
                keys = list(range(d+1,d+cost+1))
                calls += cost
            assert values.shape==(len(ids),len(keys))
            for k,key in enumerate(keys):
                better = values[:,k]>best[ids]
                wins = ids[better]
                best[wins] = values[better,k]
                index[wins] = key
            active &= select  # only scheduled survivors can enter the following phase
            active[select] = (best[select]<.98)&(work[select]<126)
    assert not active.any() or remain.item()==0
    assert work.sum()+remain.item()==1024 and (work<=126).all()
    assert np.array_equal(work,depth+tries*(4 if two else 2))
    return work,depth,tries,index,calls


def fixed(arm,score,stop):
    return allocate(arm,score[:,0],stop,
        lambda ids,d,q:score[ids,d+1:d+q+1],
        lambda ids,d,lanes:score[ids][:,[121+d+l for l in lanes]])


@torch.inference_mode()
def bank(model,x,y):
    b,_,_,s,p,c,g,stop = prefix(model,x)
    probs,grids = [c],[g]
    child_scores,child_grids = [],[]
    for d in range(80):
        if d%2==0:
            for k in (0,1):
                _,z = trial(model,s,b,p,k)
                _,conf,grid = observe(z,b["inputs"])
                child_scores.append(conf)
                child_grids.append(grid)
        s,z = model.step(s,b)
        p,c,g = observe(z,b["inputs"])
        probs.append(c)
        grids.append(g)
    sc = torch.stack(probs,1).cpu().numpy()
    pc = torch.stack(child_scores,1).cpu().numpy()
    score = np.full((N,201),np.nan,dtype=sc.dtype)
    score[:,:81],score[:,121:] = sc,pc
    runs = {a:fixed(a,score,stop.cpu().numpy()) for a in POLICIES}
    # Each selected index is fixed before scoring.
    truth = torch.as_tensor(y,device="cuda")
    counts = (torch.stack(grids+child_grids,1)==truth[:,None]).sum(-1).cpu().numpy()
    storage = np.zeros_like(score,dtype=int)
    storage[:,:81],storage[:,121:] = counts[:,:81],counts[:,81:]
    result = {}
    for a,r in runs.items():
        assert np.isfinite(score[np.arange(N),r[3]]).all()
        ans = storage[np.arange(N),r[3]]
        result[a] = np.stack((ans,*r[:4]),axis=1)
    hits = counts[:,81:].reshape(N,40,2)==81
    return result,hits,counts[:,:81]


@torch.inference_mode()
def compact(model,x,arm):
    b,_,_,s,p,c,g,stop = prefix(model,x)
    records = torch.empty((N,201,81),dtype=g.dtype,device=g.device)
    records[:,0] = g

    def advance(i,d,q):
        rows = torch.as_tensor(i,device=g.device)
        main = take(s,rows)
        obs = {k:v[rows] for k,v in b.items()}
        scores = []
        for j in range(q):
            main,z = model.step(main,obs)
            now,value,out = observe(z,obs["inputs"])
            records[rows,d+j+1] = out
            scores.append(value)
        p[rows] = now
        put(s,rows,main)
        return torch.stack(scores,1).cpu().numpy()

    def probe(i,d,lanes):
        rows = torch.as_tensor(i,device=g.device)
        copies = rows.repeat_interleave(len(lanes))
        obs = {name:v[copies] for name,v in b.items()}
        choices = [trial_input(b["inputs"][rows],p[rows],u) for u in lanes]
        proposals = torch.stack(choices,1).flatten(0,1)
        child,_ = model.step(take(s,copies),dict(obs,inputs=proposals))
        _,z = model.step(child,obs)
        _,score,out = observe(z,obs["inputs"])
        for j,u in enumerate(lanes):
            records[rows,121+d+u] = out[j::len(lanes)]
        return score.view(-1,len(lanes)).cpu().numpy()

    w,d,tries,index,calls = allocate(arm,c.cpu().numpy(),stop.cpu().numpy(),advance,probe)
    answer = records[torch.arange(N,device=g.device),torch.as_tensor(index,device=g.device)]
    return answer.cpu().numpy(),w,d,tries,index,calls

def main():
    args = arguments()
    model,base = setup(args)
    assert model.config.halt_max_steps==16 and not model.model.training
    assert sha256(args.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    manifest = json.loads((HERE/"replication.json").read_text())
    assert sha256(args.fresh)==manifest["held_sha"]
    with np.load(args.fresh,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==manifest["ids"]
        sl = slice(args.mode*1024,(args.mode+1)*1024)
        ids,x,y = ids[sl],io["x"][sl],io["y"][sl]
    meta = dict(shard=args.mode,ids=ids,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
         sources={k:sha256(HERE/k) for k in ("LANES.md","replication.json","replicate.py",
             "lanes.py","lanes.slurm","live.py","score.py","schedule.py","roll.py")},
         checkpoint=sha256(args.weights),config=sha256(args.config),fresh=sha256(args.fresh))
    bench = {a:[] for a in POLICIES}
    successes,track = [],[]
    start = perf_counter()
    for i in range(0,len(x),N):
        policies,hits,counts = bank(model,x[i:i+N],y[i:i+N])
        successes.extend(hits.astype(int).tolist())
        track.append(sha256_bytes(counts.astype(np.uint8).tobytes()))
        for a,z in policies.items():
            bench[a].extend(z.tolist())
        if (i+N)%256==0:
            print("fixed",i+N,round(perf_counter()-start,1),flush=True)
    meta.update(fixed=bench,hits=successes,track=track,fixed_seconds=perf_counter()-start)
    clock = {a:[] for a in POLICIES}
    dispatch = {a:[] for a in POLICIES}
    runs = {a:[] for a in POLICIES}
    gen = np.random.default_rng(116+args.mode)
    for a in POLICIES:
        compact(model,base["cal_x"][:N],a)
    for i in range(0,len(x),N):
        for a in gen.permutation(POLICIES):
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
    file = args.out/"lanes.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",args.mode,sha256(file),flush=True)


def sha256_bytes(value):
    from hashlib import sha256 as sha
    return sha(value).hexdigest()


if __name__=="__main__":
    main()
