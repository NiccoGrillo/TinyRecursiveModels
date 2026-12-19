"""Train only the common verifier or a recurrent synthesis network on frozen traces."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch

from backbone import TRAIN, checked, training
from capture import CARRY, CLOCK, SERIAL, dump, start, timer
from predict import digest
from ranker import Ranker, rank_loss
from reader import Reader, reader_loss

STEPS, BATCH, BASE_LR, WARM, EMA = 6000, 12, 0.0004, 250, 0.99
MODES = ('rank','time','last','blind')
SEEDS = (31,79)


def read_cache(job, solver):
    meta = json.loads((job/'trace.json').read_text())
    if (meta['solver'] != solver or meta['job'] != job.name or meta['train_sha'] != TRAIN
            or tuple(meta['clock']) != CLOCK or (solver == SERIAL and meta['ema_sha'] != CARRY)):
        raise ValueError('Unexpected frozen trace')
    path = checked(job/'cache.pt', meta['cache_sha'])
    cache = torch.load(path, map_location='cpu',weights_only=True)
    p,v = cache['probs'], cache['votes']
    if (tuple(p.shape) != (1000,24,8,900,6) or v.shape != p.shape[:-1]
            or v.dtype != torch.uint8 or p.dtype != torch.float16):
        raise ValueError('Bad cache shape')
    return p.cuda(),v.cuda(),meta['cache_sha']


def uniform(generator, *shape):
    return torch.rand(*shape,generator=generator)


def plan(seed):
    # All learners use paired puzzle, orientation, truncation and teacher draws.
    g = torch.Generator().manual_seed(seed+131)
    for k in range(1,STEPS+1):
        ids = torch.randperm(1000,generator=g)[:BATCH]
        # Five distinct starts per solver, including a common wrong orientation
        # on some boards. No cached start can vote twice in the same set.
        level = torch.randint(0,6,(BATCH,1),generator=g)
        keep = uniform(g,BATCH,10) < torch.tensor([.0,.10,.35,.80,1.,.10])[level]
        group = torch.randint(0,7,(BATCH,1,1),generator=g)
        prefer = (torch.arange(14)[None,None,:]//2 == group) & (level[:,:,None] == 5)
        orient = (uniform(g,BATCH,2,14) - 2*prefer).argsort(2)[:,:,:5].reshape(BATCH,10)
        ordinary = uniform(g,BATCH,2,10).argsort(2)[:,:,:5].reshape(BATCH,10)
        frame = torch.where(keep,ordinary,orient+10)
        index = frame + (torch.arange(10)[None,:] >= 5).long()*24
        index[:,:9] = index[:,:9].gather(1,uniform(g,BATCH,9).argsort(1))
        # Unseen future states are censored by repeating the latest observation.
        end = torch.randint(1,7,(BATCH,1),generator=g)
        stop = torch.where(uniform(g,BATCH,1)<.25, end, 7)
        frames = torch.minimum(torch.arange(8)[None,:],stop)
        yield k, torch.cat([ids[:,None],index,frames],1)


def sample(cache_p,cache_v,spec,rank):
    boards, lanes, frames = spec[:,0],spec[:,1:11],spec[:,11:]
    if rank:
        return boards,None,cache_v[boards[:,None],lanes,frames[:,-1:]].long()
    key = boards[:,None,None],lanes[:,None,:9],frames[:,:,None]
    return boards,cache_p[key].float(),cache_v[key].long()


def lr(k):
    return BASE_LR*min(k/WARM,1.)*(.1+.9*(1+math.cos(math.pi*max(k-WARM,0)/(STEPS-WARM)))/2)


def batch(model,mode,x,y,p,v):
    # Only the loss and diagnostics receive the labels.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if mode == 'rank':
            score, error = model(x,v)
            choice = v[torch.arange(len(x),device=x.device),score.argmax(-1)]
            loss = rank_loss(score,error,v,y)
            candidates = v
        else:
            logits = model(x,p,v,mode)
            choice = logits[:,-1].argmax(-1)
            loss = reader_loss(logits,y,v)
            candidates = v[:,-1]
    with torch.no_grad():
        pool = (candidates == y[:,None]).all(-1)
        chosen = (choice == y).all(-1)
        stats = torch.stack([loss.detach(),chosen.float().mean(),pool.any(-1).float().mean(),
                             pool.all(-1).float().mean(),(chosen & ~pool.any(-1)).float().mean(),
                             (choice==y).float().mean()])
    return loss,stats


def main(data,run,mode,seed,serial,release):
    if mode not in MODES or seed not in SEEDS:
        raise ValueError('Unknown mode or seed')
    code = start(data,run,seed)
    x,y = training(data)
    rank = mode == 'rank'
    left = read_cache(run.parent/serial,SERIAL)
    right = read_cache(run.parent/release,'released')
    cache_p = None if rank else torch.cat([left[0],right[0]],dim=1)
    cache_v = torch.cat([left[1],right[1]],dim=1)
    cfg = dict(job=run.name,steps=STEPS,batch=BATCH,seed=seed,mode=mode,code=code,
               train_sha=TRAIN,cache={serial:left[2],release:right[2]},lr=BASE_LR,warmup=WARM,ema=EMA)
    del left,right
    torch.manual_seed(seed)
    model = (Ranker() if rank else Reader()).cuda().train()
    params = list(model.parameters())
    named = dict(model.named_parameters())
    shadow = {k:p.detach().clone() for k,p in named.items()}
    cfg['parameters'] = sum(p.numel() for p in params)
    dump(run,'config.json',cfg)
    opt = torch.optim.AdamW(params,lr=BASE_LR,betas=(.9,.95),weight_decay=.01,fused=True)
    h = hashlib.sha256()
    metrics = []
    torch.cuda.reset_peak_memory_stats()
    tick = timer()
    for k, spec in plan(seed):
        h.update(spec.numpy().tobytes())
        ids, p, v = sample(cache_p,cache_v,spec.cuda(),rank)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = lr(k)
        loss,stats = batch(model,mode,x[ids],y[ids],p,v)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(shadow.values()),params,1-EMA)
        metrics.append(torch.cat([stats,grad[None]]))
        if k in (1,10) or k%100==0:
            names = ('loss','exact','available','unanimous_exact','rescue','tokens','grad')
            row = dict(step=k, rounds=len(metrics), **dict(zip(names,torch.stack(metrics).mean(0).tolist())),
                       seconds=timer()-tick, peak_bytes=torch.cuda.max_memory_allocated())
            line = json.dumps(row,allow_nan=False)
            with (run/'train.jsonl').open('a') as f:
                print(line,file=f)
            print(line,flush=True)
            metrics.clear()
        if k%1000==0:
            state = {**model.state_dict(),**shadow}
            torch.save(dict(model=state,cfg=cfg,step=k,schedule_sha=h.hexdigest()),run/'ema.tmp')
            (run/'ema.tmp').replace(run/'ema.pt')
    summary = dict(steps=k,seconds=timer()-tick,schedule_sha=h.hexdigest(),ema_sha=digest(run/'ema.pt'))
    dump(run,'done.json',summary)
    print(summary,flush=True)


if __name__ == '__main__':
    data,run,mode,seed,serial,release = sys.argv[1:]
    main(Path(data),Path(run),mode,int(seed),serial,release)
