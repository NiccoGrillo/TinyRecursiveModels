"""Descriptive comparisons prompted by the live repeat result, after the locked replay."""
import argparse
import json

import numpy as np

from .report import SEED, WAVES, RESAMPLES, contrast, direct, grid, POOLS, ARMS
from .verify import ROOT, load


def witness(waves):
    # First release-to-final reversal on a common miss with seed 101.
    examples = {}
    for w in waves:
        choices = w['plain']['policies']
        repeat = choices['repeat-101']
        before, late = repeat['late'],repeat['late74']
        for j,i in enumerate(late['ids'] if late else []):
            first = before['ids'].index(i)
            if late['prior'][j] or any(before['exact'][first]):
                continue
            row = {}
            for k in ARMS:
                p = choices[k+'-101']
                end = p['late74']
                row[k] = dict(released=end['exact'][j],post=end['post'][j],
                              work=p['work'][i],final=p['correct'][i])
            for s, good, bad in [('repeat_gain','repeat','normal'),('repeat_loss','normal','repeat')]:
                if s in examples:
                    continue
                a,b = row[good],row[bad]
                if (any(a['released']) and a['post'] and a['final']
                        and not any(b['released']) and not b['post'] and not b['final']):
                    examples[s] = dict(index=1024*w['wave']+i,at66=before['exact'][first],arms=row)
    return examples


def describe(waves):
    draws = np.random.default_rng(SEED).integers(0,WAVES,(RESAMPLES,WAVES))
    data = {p+'/'+a:grid(waves,p,a) for p in POOLS for a in ('repeat','normal')}
    out = {}
    for p, q in [('plain','plain'),('balanced','balanced'),('balanced','plain')]:
        k, ref = p+'/repeat',q+'/normal'
        a, b = data[k],data[ref]
        v = contrast(a['final'],b['final'],draws)
        if p==q:
            v['mechanism'] = direct(a,b,draws)
            both = (a['prior']==0) & (a['hit']==1) & (b['hit']==1)
            v['both_correct_releases_on_wrong_archive'] = both.sum((1,2)).tolist()
            for source, d in [('repeat',a),('ordinary',b)]:
                here = (d['prior']==0) & (d['hit']==1)
                v[source+'_correct_releases_on_wrong_archive'] = here.sum((1,2)).tolist()
        out[k+'-'+ref] = v
    return dict(notes='Retrospective. These contrasts do not change the locked primary or robustness rule.',
                examples=witness(waves), contrasts=out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    result = describe(load()[0])
    path = ROOT/'repeats.json'
    if a.write:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if json.loads(path.read_text())!=result:
        raise ValueError('stale comparison')
    print(result['examples'])
    for k,v in result['contrasts'].items():
        print(k,v['pp'],v['ci'],v['wins'],v['losses'])
