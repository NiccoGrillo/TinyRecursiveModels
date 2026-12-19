"""Descriptive transitions on fixed candidates only, with row-level witnesses."""
import json
from pathlib import Path
import numpy as np

from .report import read_jobs, choices

HERE = Path(__file__).parent
ROOT = HERE/'evidence'


def describe(data, source, before, after):
    idx = np.arange(len(before))
    strict, exact = (data[key][:,source].astype(int) for key in ('strict','exact'))
    flags = strict + exact
    old, new = flags[idx,before], flags[idx,after]
    selected = before!=after
    def grid(mask):
        return np.bincount((3*old+new)[mask],minlength=9).reshape(3,3).tolist()

    examples = {}
    for key, m in [('gain',(old==0)&(new>0)),('loss',(new==0)&(old>0)),
                   ('other_to_exact',(old==1)&(new==2)),('exact_to_other',(old==2)&(new==1))]:
        if not m.any():
            continue
        i = int(np.flatnonzero(m)[0])
        examples[key] = dict(row=i, previous=int(before[i]), replacement=int(after[i]),
                             statuses=flags[i].tolist(), energy=data['energy'][i,source].tolist(),
                             confidence=data['confidence'][i,source].tolist())
    return dict(observations=len(old),changed_start=int(selected.sum()),all=grid(np.ones_like(selected)),
                changed=grid(selected),first=examples)


def diagnostic(data):
    picked = choices(data['energy'],data['confidence'])
    result = {}
    for i, seed in enumerate((17,53)):
        for name,source,before,after in [
                ('release_rescored',0,picked['release'][:,0],picked['release_by_plain'][:,i]),
                ('continued_rescored',i+1,picked['native'][:,i],picked['plain_by_release'][:,i]),
                ('continued_other',i+1,picked['native'][:,i],picked['plain_by_other'][:,i]),
                ('continued_confidence',i+1,picked['native'][:,i],picked['plain_by_confidence'][:,i])]:
            result[f'{name}_{seed}'] = describe(data,source,before,after)
    result['release_confidence'] = describe(data,0,picked['release'][:,0],picked['release_by_confidence'][:,0])
    for g, label in enumerate(('release','17','53')):
        # Additional retrospective comparison. Fix the source and compare fits
        # of the same continuation recipe, irrespective of the native scorer.
        low = data['energy'][:,g].argmin(-1)
        result[f'fit17_vs_fit53_on_{label}'] = describe(data,g,low[:,2],low[:,1])
    # After the fixed tests, stratify within generator by the count of valid routes.
    # A bin compares policies on the same states. Across generators its members differ.
    strata = {}
    for g, label in enumerate(('release','17','53')):
        flags = data['strict'][:,g]
        wins = np.take_along_axis(flags, data['energy'][:,g].argmin(-1), axis=1)
        strata[label] = []
        for n in range(6):
            subset = flags.sum(1)==n
            strata[label].append(dict(valid=n, count=int(subset.sum()),
                                      hits_by_energy=wins[subset].sum(0).tolist()))
    return dict(strict_by_count=strata, notes=[
        'Rows use native energy and columns the alternative except for fit17_vs_fit53, where rows use fit 53 and columns fit 17.',
        'Class order 0 fails strict, 1 strict but nonreference, 2 reference exact.',
        'Switching starts need not change decoded tokens. Changed restricts to different indices.',
        'Examples show the first zero-based row of each transition and zero-based start indices.',
        'Energy rows follow release, continuation 17 and continuation 53. Compare within each row.',
        'Descriptive only. No outcome of any selection is fed back to any model.'], contrasts=result)


if __name__ == '__main__':
    data, _, _ = read_jobs(ROOT/'jobs')
    (ROOT/'switches.json').write_text(json.dumps(diagnostic(data),indent=2,allow_nan=False)+'\n')
