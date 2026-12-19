"""Training-file-only trace audit and isolated checks of the learnable modules."""
from pathlib import Path
import sys

import torch

from backbone import training
from capture import SERIAL, dump, start, timer
from train_reader import read_cache, sample, plan, batch, BATCH, Ranker, Reader
from reader import audit_reader
from ranker import audit_ranker


def run_checks(data,run,serial,release):
    code = start(data,run,199)
    ranker = audit_ranker()
    reader = audit_reader()
    print('preflight',ranker,reader,flush=True)
    x,y = training(data)
    l,r = read_cache(run.parent/serial,SERIAL),read_cache(run.parent/release,'released')
    p = torch.cat((l[0],r[0]),1)
    v = torch.cat((l[1],r[1]),1)
    del l,r
    # Training labels are used to quantify how often ranking or generation
    # is learnable. No learned parameters are updated in this job.
    totals = torch.zeros(3,device='cuda',dtype=torch.long)
    counts = torch.zeros(11,device='cuda',dtype=torch.long)
    for k,spec in plan(31):
        if (spec[:,1:11].sort(1).values.diff(dim=1) == 0).any():
            raise ValueError('Repeated cached vote')
        ids,_,c = sample(None,v,spec.cuda(),True)
        exact = (c == y[ids,None]).all(-1)
        counts += torch.bincount(exact.sum(-1),minlength=11)
        totals += torch.stack([exact.all(-1).sum(), (~exact.any(-1)).sum(),
                               (exact.any(-1) & ~exact.all(-1)).sum()])
        if k==500:
            break
    if (totals == 0).any() or totals.sum() != 500*BATCH:
        raise ValueError(f'No useful supervision {totals.tolist()}')
    timing = {}
    for mode in ('rank','time','last','blind'):
        model = (Ranker() if mode == 'rank' else Reader()).cuda().train()
        torch.cuda.reset_peak_memory_stats()
        for k,spec in plan(31):
            ids,probs,votes = sample(p,v,spec.cuda(),mode=='rank')
            if mode != 'rank':
                _,_,all_votes = sample(p,v,spec.cuda(),True)
                if not torch.equal(all_votes[:,:9],votes[:,-1]):
                    raise ValueError('Shifted horizons')
            model.zero_grad(set_to_none=True)
            loss,stats = batch(model,mode,x[ids],y[ids],probs,votes)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if k == 3:
                mark = timer()
            if k == 13:
                break
        timing[mode] = dict(seconds_for_ten=timer()-mark,stats=stats.tolist(),grad=float(norm),
                            peak_bytes=torch.cuda.max_memory_allocated())
        if not (norm>0):
            raise ValueError(mode)
        del model
    result = dict(code=code,ranker=ranker,reader=reader,trace_jobs=[serial,release],
                  correct_counts=counts.tolist(),all_none_mixed=totals.tolist(),timing=timing)
    dump(run,'audit.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    data,run,serial,release = sys.argv[1:]
    run_checks(Path(data),Path(run),serial,release)
