"""Frozen solution histories for training. Run only on an Isambard compute node."""
import json
import os
from pathlib import Path
import sys
import time

import torch

from backbone import TRAIN, checked, energy, fresh, setup, step, training
from descent import d4, log_stablemax
from predict import digest, load_solver

CLOCK = (7,14,21,42,63,84,126,168)
SERIAL = '9632856'
CARRY = '1b563129de09000c2f79ccc5c52196e573db1bf86284c56ae4cb38710716682c'
HERE = Path(__file__).resolve().parent


def start(data, run, seed, test=False):
    if not run.name.isdecimal() or os.environ.get('SLURM_JOB_ID') != run.name:
        raise RuntimeError('Isambard Slurm required')
    if not test and (data/'maze/test.csv').exists():
        raise ValueError('Never stage test data before training is finished')
    setup(run, seed)
    if 'GH200' not in torch.cuda.get_device_name():
        raise ValueError('Expected GH200')
    return {f.name:digest(f) for f in HERE.iterdir() if f.suffix in ('.md','.py','.slurm')}


def dump(run, name, obj):
    (run/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def timer():
    torch.cuda.synchronize()
    return time.perf_counter()


def solver_for(data, run, model):
    if model not in ('released',SERIAL):
        raise ValueError('Unknown solver')
    if model == SERIAL:
        checked(run.parent/SERIAL/'ema_8000.pt', CARRY)
    return load_solver(data, run, model, 'full')


@torch.no_grad()
def observe(base, ids, seed):
    torch.cuda.manual_seed(seed)
    x = base.input_embeddings(ids)
    z = fresh(base, x)
    probs, votes = [], []
    for t in range(1, CLOCK[-1]+1):
        z = step(base,z,x)
        if t in CLOCK:
            logits = base.decode(z).float()
            probs.append(log_stablemax(logits, -1).exp().half())
            votes.append(logits.argmax(-1).byte())
    return torch.stack(probs,dim=1), torch.stack(votes,dim=1), energy(base,z,x).view(-1)


@torch.no_grad()
def parity(solver, ids):
    # The eight intermediate reads must not change the original trajectory.
    p, v, e = observe(solver.base,ids,7710)
    torch.cuda.manual_seed(7710)
    x = solver.base.input_embeddings(ids)
    z = fresh(solver.base,x)
    for _ in range(4):
        z, logits, _, _, _ = solver(ids,z)
    if not torch.equal(logits.argmax(-1),v[:,-1]) or not torch.equal(energy(solver.base,z,x).view(-1),e):
        raise ValueError('Trajectory differs from serial policy')
    if not torch.equal(log_stablemax(logits.float(),-1).exp().half(),p[:,-1]):
        raise ValueError('Decoder differs from serial policy')


@torch.no_grad()
def train_traces(data, run, model):
    seed = 89191 if model == 'released' else 36131
    code = start(data,run,seed)
    solver, meta = solver_for(data,run,model)
    x, y = training(data)
    parity(solver,x[:100])
    idx = d4(torch.arange(900,device='cuda').view(1,900))
    undo = idx.argsort(-1)
    if not torch.equal(d4(x[:1]).gather(1,undo),x[:1].expand(8,-1)):
        raise ValueError('Map mismatch')
    elapsed = timer()
    # Ten native starts. Two per nonidentity frame. Store in native order.
    # No caller gets the transformation ID as an input feature.
    answers, probabilities = [], []
    for i in range(0,len(x),100):
        p_, v_ = [], []
        for f in range(24):
            u = max(0,(f-8)//2)
            transformed = x[i:i+100].index_select(1,idx[u])
            p,v,_ = observe(solver.base,transformed,seed+100*i+f)
            if not torch.isfinite(p).all() or (p.sum(-1).float()-1).abs().max() > .002:
                raise FloatingPointError('Bad probabilities')
            p_.append(p.index_select(2,undo[u]))
            v_.append(v.index_select(2,undo[u]))
        probabilities.append(torch.stack(p_,1))
        answers.append(torch.stack(v_,1))
        print(model,i+100,timer()-elapsed,flush=True)
    p,v = torch.cat(probabilities),torch.cat(answers)
    seconds = timer()-elapsed
    # Training labels are used only in diagnostics below. The private cache
    # contains neither the questions nor the answers from the dataset.
    ok = (v == y[:,None,None]).all(-1)
    frequency = ok.float().mean(0)
    stats = dict(clean=frequency[:10].mean(0).tolist(), other=frequency[10:].mean(0).tolist(),
                 any_exact=ok.any(1).float().mean(0).tolist(),
                 all_exact=ok.all(1).float().mean(0).tolist(),
                 nonconstant_pools=(v[:,:,-1] != v[:,0:1,-1]).any(-1).any(-1).sum().item())
    path = run/'cache.pt'
    torch.save(dict(probs=p.cpu(),votes=v.cpu()),path)
    meta.update(job=run.name,solver=model,code=code,seed_trace=seed,train_sha=TRAIN,clock=CLOCK,
                shape=list(p.shape),seconds=seconds,cache_sha=digest(path),
                peak_bytes=torch.cuda.max_memory_allocated(),stats=stats)
    dump(run,'trace.json',meta)
    print(model,stats,flush=True)


if __name__ == '__main__':
    data,run,model = sys.argv[1:]
    train_traces(Path(data),Path(run),model)
