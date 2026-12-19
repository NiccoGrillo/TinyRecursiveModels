"""Exploratory accounting for the value of the second half of a solve."""
import argparse
import json
from pathlib import Path

import numpy as np
from . import report


def transition(first, last):
    return dict(observations=first.size, gained=int((~first & last).sum()),
                lost=int((first & ~last).sum()), retained=int((first & last).sum()),
                absent=int((~first & ~last).sum()))


def selected_at_ten(run, metric):
    def pool(field):
        x = run.data[field][:,0,report.FIRST:]
        return x.transpose(1,0,2).reshape(len(x[0]),-1)
    w = pool('energy').argmin(-1)
    return pool(metric)[np.arange(len(w)), w]


def analyze(root):
    jobs = report.load_jobs(root,'original')
    by_arm, pending, data = {}, [], {}
    for arm, seeds in report.SEEDS.items():
        runs = [jobs[arm,s,'full'] for s in seeds]
        v = {}
        for metric in ('exact','strict'):
            first,last = [np.stack([r.data[metric][:,i,report.FIRST:] for r in runs]) for i in range(2)]
            selected,deep = [np.stack([r.selected(metric,b)[:,report.FIRST:] for r in runs])
                             for b in (168,336)]
            ten = np.stack([selected_at_ten(r,metric) for r in runs])[:,None]
            any_first,any_last = first.any(-1),last.any(-1)
            v[metric] = dict(start=transition(first,last),pool=transition(any_first,any_last),
                             chosen=transition(selected,deep),
                             missing_in_both_draws=[int((~a.any(0)).sum()) for a in any_first],
                             pooled_ten_percent=100*float(ten.mean()),
                             deep_minus_short=report.compare(deep,selected,pending),
                             ten_minus_deep=report.compare(ten,deep,pending))
            data[arm,metric] = any_last
        by_arm[arm] = v
    gaps = {m:report.compare(data['opposed',m],data['serial',m],pending) for m in ('exact','strict')}
    vec,results = zip(*pending)
    for result,ci in zip(results,report.intervals(np.column_stack(vec))):
        result['ci95_pp']=ci.tolist()
    return dict(exploratory=True, arms=by_arm,opposed_minus_serial_available=gaps,
                notes=['At matched starts, exactness can change within a trajectory, within a set of five '
                       'and after selection. Counts pool draws and fits. Intervals use puzzles as the unit.',
                       'The ten-start diagnostic pools the two recorded draws at 168 descents and chooses '
                       'the raw minimum of all ten terminal energies for each fit. Compare to the mean of '
                       'the two five-start draws at 336. This comparison spends five extra energy reads. '
                       'The combined selector was chosen after seeing scores. No new solve or timing.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jobs',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(analyze(args.jobs), indent=2, allow_nan=False)+'\n')
