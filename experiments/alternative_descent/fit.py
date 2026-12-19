"""Continued whole-model training. Every file read for examples is train.csv."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

from audit import prime, new_state
from backbone import released, training, setup, WEIGHTS, TRAIN
from descent import Solver, objective, ARMS, d4, PREFIX, GRADED

STEPS, BATCH = 8000, 24
EMA = 0.995
WARM = 300
LR = (1e-5, 6e-4)


def schedule(k):
    return min(k/WARM, 1.) * (0.15+0.85*0.5*(1+math.cos(math.pi*max(0,k-WARM)/(STEPS-WARM))))


def plan(seed):
    # All arms consume exactly the same ordered rows and segment lengths.
    rnd = random.Random(seed+119)
    g = torch.Generator().manual_seed(seed+223)
    left = 0
    for k in range(1, STEPS+1):
        renew = left == 0
        if renew:
            left = rnd.choice((1, 1, 2, 2, 3))
            ids = torch.randperm(8000, generator=g)[:BATCH]
            prefix = rnd.randint(5, PREFIX) if rnd.random() < 0.8 else PREFIX
        else:
            prefix = PREFIX
        left -= 1
        yield k, renew, ids, prefix


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(data, run, arm, seed):
    assert arm in ARMS and seed in (17, 53)
    setup(run, seed)
    model = Solver(released(data), arm).cuda()
    prime(model)
    train_x, train_y = [d4(v) for v in training(data)]
    groups = [dict(params=model.base.parameters(), lr=LR[0])]
    if arm != 'serial':
        groups.append(dict(params=model.exchange.parameters(), lr=LR[1]))
    opt = torch.optim.AdamW(groups, betas=(0.9,0.95), weight_decay=.01, fused=True)
    params = list(model.parameters())
    named = dict(model.named_parameters())
    ema = {k:p.detach().clone() for k,p in named.items()}
    plan_hash = hashlib.sha256()
    cfg = dict(arm=arm, seed=seed, steps=STEPS, batch=BATCH, peak_lr=LR, ema=EMA,
               warmup=WARM, parameters=sum(p.numel() for p in params),
               base=model.base.config.model_dump(), train_source=TRAIN, release=WEIGHTS,
               code={f.name:digest(f) for f in [*Path.cwd().glob('*.py'), Path('run.slurm'), Path('LOCK.md')]})
    (run/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    print(arm, seed, cfg['parameters'])
    start = time.monotonic()
    metrics, episodes, work = [], 0, 0
    model.train()
    for k, renew, idx, prefix in plan(seed):
        plan_hash.update(bytes((int(renew),prefix))+idx.numpy().tobytes())
        # Pair the fresh-state and prefix noise across architectures even after
        # a serial model has drawn more independent noises in its graded tail.
        torch.cuda.manual_seed(seed*100000 + k)
        if renew:
            ids = idx.cuda()
            x, y = train_x[ids], train_y[ids]
            with torch.no_grad():
                z = new_state(model.base, x)
            episodes += BATCH
        opt.zero_grad(set_to_none=True)
        for group, peak in zip(opt.param_groups, LR):
            group['lr'] = peak*schedule(k)
        out = model(x,z,prefix=prefix)
        loss, stats = objective(out,y)
        z = out[0].detach()
        with torch.no_grad():
            if out[2]:
                t = out[2][-1]
                extra = [t.mask.sum(1).mean(), t.write_rms.mean(),
                         (t.released[1].argmax(-1)!=t.released[2].argmax(-1)).float().mean(),
                         t.gates[0].mean()]
            else:
                extra = [stats.new_zeros(()) for _ in range(4)]
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), params, 1.0-EMA)
        work += BATCH*(prefix+GRADED)
        metrics.append(torch.cat((stats,torch.stack([grad,*extra]))))
        del out, loss, extra
        if arm != 'serial':
            del t
        if k in (1,10) or k%100 == 0:
            names = ('loss','nll','exact','ramp','convergence','guide','grad','mass','write','disagree','neutral')
            mean = dict(zip(names, torch.stack(metrics).mean(0).cpu().tolist()))
            row = dict(step=k, rounds=len(metrics), seconds=time.monotonic()-start, episodes=episodes,
                       depth_work=work, peak_bytes=torch.cuda.max_memory_allocated(), **mean)
            line = json.dumps(row, allow_nan=False)
            with (run/'train.jsonl').open('a') as f:
                print(line, file=f)
            print(line)
            metrics.clear()
        if k%1000 == 0:
            state = dict(ema=ema, step=k, arm=arm, seed=seed, work=work, episodes=episodes,
                         config=cfg, schedule_sha=plan_hash.hexdigest())
            torch.save(state, run/'saving.tmp')
            os.replace(run/'saving.tmp', run/f'ema_{k}.pt')
    final = run/f'ema_{STEPS}.pt'
    done = dict(arm=arm, seed=seed, steps=STEPS, seconds=time.monotonic()-start, work=work,
                episodes=episodes, schedule_sha=plan_hash.hexdigest(), ema_sha=digest(final))
    (run/'done.json').write_text(json.dumps(done, indent=2)+'\n')
    print('complete',done)


if __name__ == '__main__':
    data, run, arm, seed = sys.argv[1:]
    fit(Path(data),Path(run),arm,int(seed))
