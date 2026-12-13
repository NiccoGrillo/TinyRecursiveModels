"""Label-free compact execution. Return saved grids, action counts and actual dispatches."""
from time import perf_counter
import numpy as np
import torch

from experiments.decision_stability.model import State
from .roll import N, infos, observe, prefix, trial_input
from .fit import EXIT, SEEDS
from .schedule import choose_pool, preference

LIVE = ["serial","short","every","early","delay","cycle"] + [f"learn-{s}" for s in SEEDS]


def take(state,i):
    return State(state.z_H[i],state.z_L[i])


def put(dest,i,state):
    dest.z_H[i] = state.z_H
    dest.z_L[i] = state.z_L


@torch.inference_mode()
def run(model,x,arm,models):
    assert len(x)==N and arm in LIVE
    b,old,q,s,p,c,g,complete = prefix(model,x)
    active = ~complete.cpu().numpy()
    depth = np.zeros(N,dtype=int)
    spent = np.zeros(N,dtype=int)
    used = np.zeros(N,dtype=int)
    prior = np.zeros(N,dtype=bool)
    remain = np.array([192])
    index = np.zeros(N,dtype=int)
    quantum = 1 if arm=="every" else (2 if arm=="short" else 4)
    threshold = c.clone()
    steps = 6
    for _ in range(24//quantum):
        chosen = choose_pool(active,c.cpu().numpy(),remain,quantum)
        if not chosen.any():
            break
        estimate = None
        if arm.startswith("learn"):
            idx = np.flatnonzero(chosen & ~prior)
            estimate = np.zeros((N,2))
            if len(idx):
                rows = torch.as_tensor(idx,device="cuda")
                f = infos(model,take(s,rows),take(old,rows),p[rows],q[rows],b["inputs"][rows],6)
                f[:,-1] = torch.as_tensor((depth[idx]+6)/30,dtype=f.dtype,device="cuda")
                estimate[idx] = models[int(arm.split("-")[-1])](f.cpu()).numpy()
        probes = chosen & preference(arm,depth,prior,estimate)
        go = chosen & ~probes
        if probes.any():
            r = np.flatnonzero(probes)
            rows = torch.as_tensor(r,device="cuda")
            new = torch.stack([trial_input(b["inputs"][rows],p[rows],j) for j in (0,1)],1)
            copies = rows.repeat_interleave(2)
            original = {k:v[copies] for k,v in b.items()}
            child,_ = model.step(take(s,copies),dict(original,inputs=new.flatten(0,1)))
            _,z = model.step(child,original)
            _,scores,out = observe(z,original["inputs"])
            conf,k = scores.view(-1,2).max(1)
            better = conf>threshold[rows]
            output = out.view(-1,2,81)[torch.arange(len(r),device="cuda"),k]
            g[rows] = torch.where(better[:,None],output,g[rows])
            threshold[rows] = torch.maximum(threshold[rows],conf)
            index[r] = np.where(better.cpu().numpy(),25+5*(depth[r]//4)+k.cpu().numpy(),index[r])
            used[r] |= 1<<(depth[r]//4)
            steps += 2
        if go.any():
            r = np.flatnonzero(go)
            rows = torch.as_tensor(r,device="cuda")
            main = take(s,rows)
            inputs = {k:v[rows] for k,v in b.items()}
            for j in range(1,quantum+1):
                main,z = model.step(main,inputs)
                now,conf,out = observe(z,inputs["inputs"])
                better = conf>threshold[rows]
                g[rows] = torch.where(better[:,None],out,g[rows])
                threshold[rows] = torch.maximum(threshold[rows],conf)
                index[r] = np.where(better.cpu().numpy(),depth[r]+j,index[r])
                if j==2 and quantum==4:
                    put(old,rows,main)
                    q[rows] = now
            p[rows],c[rows] = now,conf
            put(s,rows,main)
            depth[r] += quantum
            steps += quantum
        prior[chosen] = probes[chosen]
        spent[chosen] += quantum
        active[chosen] = (threshold.cpu().numpy()[chosen]<EXIT)&(spent[chosen]<24)
    assert sum(spent)<=192 and int(spent.max())<=24
    return g.cpu().numpy(),spent+6,depth+6,used,index,steps


def measure(model,models,x,y,warm):
    rng = np.random.default_rng(1812)
    result = {k:[] for k in LIVE}
    timing = {k:[] for k in LIVE}
    calls = {k:[] for k in LIVE}
    for arm in LIVE:
        run(model,warm,arm,models)
    for t in range(0,len(x),N):
        part = slice(t,t+N)
        for arm in rng.permutation(LIVE):
            torch.cuda.synchronize()
            start = perf_counter()
            g,w,d,offers,index,steps = run(model,x[part],arm,models)
            torch.cuda.synchronize()
            timing[arm].append(1000*(perf_counter()-start))
            calls[arm].append(steps)
            result[arm].append(np.stack(((g==y[part]).sum(1),w,d,offers,index),1))
        if (t+N)%512==0:
            print("live",t+N,flush=True)
    return {k:np.concatenate(v).tolist() for k,v in result.items()},timing,calls
