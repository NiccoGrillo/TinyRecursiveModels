"""Descriptive headroom for an ideal late choice, before any more work is funded.

This uses labels offline. It cannot be deployed and does not model later budget transfers.
"""
import argparse
from collections import Counter
from itertools import combinations
import json

from .coverage_audit import HERE, SEEDS, waves


def reach():
    arms = ('liveA', 'liveB', 'savedA', 'savedB', 'ordinaryA', 'ordinaryB')
    pairs = {str(seed):Counter() for seed in SEEDS}
    freq = {seed: Counter() for seed in SEEDS}
    for _, q in waves('parked_trial'):
        for seed in SEEDS:
            options = [q['policies'][f'{name}-{seed}'] for name in ('live','keep','paired')]
            heads = [x['late'] for x in options]
            if all(x is None for x in heads):
                continue
            live, saved, ordinary = heads
            for alt, x in zip(options[1:],heads[1:]):
                if (any(x[k]!=live[k] for k in ('prior','ids')) or
                        any(alt[k]!=options[0][k] for k in ('proposal','early','early_hit'))):
                    raise ValueError('incompatible prefixes')
            if live['edit'] != saved['edit']:
                raise ValueError('mismatched assignment')
            c = freq[seed]
            for i, row in enumerate(live['ids']):
                if any(v['work'][row]<66 for v in options):
                    raise ValueError('unfunded late trial')
                pre = live['prior'][i]
                if not pre:
                    immediate = [hit for v in heads for hit in v['exact'][i]]
                    for j,k in combinations(range(6),2):
                        pairs[str(seed)][arms[j]+'+'+arms[k]] += max(immediate[j],immediate[k])
                a, b, d = (v['post'][i] for v in heads)
                c['recipients'] += 1
                c['pre_correct'] += pre
                c['live'] += a
                c['saved'] += b
                c['ordinary'] += d
                c['any'] += max(a,b,d)
                c['extra_saved_only'] += int(b and not a and not d)
                c['extra_ordinary_only'] += int(d and not a and not b)
                c['extra_both'] += int(b and d and not a)
                c['extra_with_prior_correct'] += int(pre and not a and (b or d))
                c['extra_still_missing_at_live_exit'] += int(not a and (b or d)
                                                              and not options[0]['correct'][row])
    for c in freq.values():
        extra = c['any']-c['live']
        if extra != sum(c[k] for k in ('extra_saved_only','extra_ordinary_only','extra_both')):
            raise ValueError('double-counted alternatives')
        c['additional_immediate'] = extra
        c['additional_pp_over_all_puzzles'] = extra*100/81920
    return dict(rows=81920, fixed_pairs=pairs, by_seed={str(seed):v for seed,v in freq.items()},
                notes=[
                    'All three policies share the same prefix including which rows reached work 62.',
                    'Compare the selected archive immediately after the four-step trial at work 66.',
                    'live and saved use the same old five-clue plan, ordinary uses a one-cell pair.',
                    'Fixed pairs count either immediate release correct before selection, on wrong',
                    'archives only. Mixing across states could require extra memory and dispatches.',
                    'Any is an oracle over exactly these three actions, including possible repeat guesses.',
                    'No later work or spillovers are simulated. No final performance ceiling follows.',
                    'The same 81,920 puzzles recur at each seed. Do not treat repeats as independent.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    obj = reach()
    path = HERE/'evidence'/'late_choices.json'
    if a.write:
        path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    if json.loads(path.read_text()) != obj:
        raise ValueError('stale late choices')
    print(obj['by_seed'])
