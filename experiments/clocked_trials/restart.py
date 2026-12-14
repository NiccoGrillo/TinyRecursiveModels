"""Gated answer resampling on the public upstream TRM adapter."""
import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for
from experiments.adaptive_depth.roll import N,prefix
from experiments.adaptive_depth.live import take
from experiments.adaptive_depth.schedule import choose_pool


def block(model,b,state,steps=16):
    for _ in range(steps):
        state,z,(halt,_) = model.inner(state,b)
    return z.argmax(-1),halt.float(),state


def direction(model,b,noise):
    s = model.initial(b)
    value = noise/noise.norm(dim=-1,keepdim=True).clamp_min(1.e-9)
    value = (value*model.inner.H_init.float().norm()).to(s.z_H.dtype)
    start = model.inner.puzzle_emb_len
    assert s.z_H.shape[1]==start+81
    mask = b["inputs"]==1
    s.z_H[:,start:] = torch.where(mask[...,None],value,s.z_H[:,start:])
    return s


def select(logits):
    """First accepted row in the wave. Otherwise highest score, ties earlier."""
    accepted = logits>=0
    return torch.where(accepted.any(1),accepted.int().argmax(1),logits.argmax(1))


@torch.inference_mode()
def run(model,x,kind,seed,pool,log):
    # Shared random stream indexed by physical pool and logical retry. A change in the
    # active count cannot shift another row's direction or later retry.
    pooled = kind=="pooled"
    wave = 8 if kind=="wide" else 1
    assert kind in ("gar","wide","pooled")
    gen = torch.Generator(device="cuda").manual_seed(100003*seed+pool)
    work = np.zeros(N,int)
    budget = np.array([1024])
    if pooled:
        b,_,_,s,_,_,grid,stop = prefix(model,x)
        work[:] = 6
        calls = 6
        budget -= work.sum()
        log.publish(grid,work,calls)
        ids = np.flatnonzero(~stop.cpu().numpy())
        if not len(ids):
            return
        rows = torch.as_tensor(ids,device="cuda")
        part = {k:v[rows] for k,v in b.items()}
        g,q,_ = block(model,part,take(s,rows),10)
        grid[rows] = g
        halt = torch.full((N,),float("inf"),device="cuda")
        halt[rows] = q
        work[ids] += 10
        budget -= 10*len(ids)
        calls += 10
    else:
        b = batch_for(x,"cuda")
        grid,halt,_ = block(model,b,model.initial(b))
        work[:] = 16
        calls = 16
    log.publish(grid,work,calls)
    hazard = halt.cpu().numpy()
    log.info["reopen"] = (hazard<0).astype(int).tolist()
    # Gate values are also evaluated offline against the standard first grid.
    log.info["initial_gate_score"] = [round(float(v),5) if np.isfinite(v) else None for v in hazard]
    log.info["native_row"] = len(log.rows)-1
    for _ in range(0,6 if pooled else 16,wave):
        live = hazard<0
        if pooled:
            live = choose_pool(live,hazard,budget,16)
        ids = np.flatnonzero(live)
        if not len(ids):
            break
        rows = torch.as_tensor(ids,device="cuda")
        copies = rows.repeat_interleave(wave)
        obs = {k:v[copies] for k,v in b.items()}
        draws = [torch.randn((N,81,model.config.hidden_size),device="cuda",generator=gen,
                              dtype=torch.float32)[rows] for _ in range(wave)]
        noise = torch.stack(draws,1).flatten(0,1)
        state = direction(model,obs,noise)
        g,q,_ = block(model,obs,state)
        q = q.view(-1,wave)
        k = select(q)
        idx = torch.arange(len(ids),device="cuda")
        value = q[idx,k]
        answer = g.view(-1,wave,81)[idx,k]
        better = value>halt[rows]
        grid[rows] = torch.where(better[:,None],answer,grid[rows])
        halt[rows] = torch.maximum(value,halt[rows])
        calls += 16
        work[ids] += 16*wave
        elapsed = log.publish(grid,work,calls)
        hazard = halt.cpu().numpy()
        if kind=="wide" and elapsed>2000:
            break
    if pooled:
        assert work.sum()<=1024 and work.max()<=126
    else:
        assert work.max()<=272
