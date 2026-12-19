"""Exploratory ceilings for two independent five-start banks at 168 steps.

python -m experiments.alternative_descent.mixed_pool JOBS --out mixed_pool.json
Reads only recorded outcomes. Never rank energies from different checkpoints.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import report


BUDGET, BOOT_SEED, RESAMPLES = 168, 201212, 20000


def intervals(vectors, count=RESAMPLES):
    """Each row is a puzzle after averaging the two draw assignments."""
    rng = np.random.default_rng(BOOT_SEED)
    n, m = vectors.shape
    means = np.empty((count, m))
    for i in range(0, count, 128):
        size = min(count-i, 128)
        index = rng.integers(n, size=(size, n))
        means[i:i+size] = vectors[index].mean(axis=1)
    return 100 * np.quantile(means, [.025, .975], axis=0).T


def bank(run, metric):
    """Return availability, five-way winners and one homogeneous ten-way winner."""
    b = report.BUDGETS.index(BUDGET)
    values, energy = [run.data[field][:, b, report.FIRST:] for field in (metric, 'energy')]
    if values.shape != (2, report.ROWS-report.FIRST, report.STARTS):
        raise ValueError('Two draws of five starts are required')
    if (run.data['exact'][:, b, report.FIRST:] & ~run.data['strict'][:, b, report.FIRST:]).any():
        raise ValueError('Exact answers must also be strict shortest paths')
    winner = run.selected(metric, BUDGET)[:, report.FIRST:]
    # One puzzle per row, first draw then second. Tied energies keep first.
    pooled, costs = [np.concatenate((a[0], a[1]), axis=-1) for a in (values, energy)]
    selected = pooled[np.arange(len(pooled)), costs.argmin(axis=-1)]
    return values.any(-1), winner, selected


def counts(values):
    return dict(solved=values.sum(axis=-1).tolist(), percent=100 * float(values.mean()))


def compare(mixed, reference, pending):
    delta = mixed.astype(np.int8) - reference.astype(np.int8)
    effect = delta.mean(axis=0)
    result = dict(delta_pp=100 * float(effect.mean()),
                  gains=(delta > 0).sum(axis=-1).tolist(), losses=(delta < 0).sum(axis=-1).tolist())
    pending.append((effect, result))
    return result


def endpoint(serial, released, metric, pending):
    available, winners, selected = zip(*(bank(run, metric) for run in (serial, released)))
    # Each mixed bank uses each random stream exactly once. Swap the assignment
    # of streams to models on the second pass. Do not combine their outcomes.
    mixed = available[0] | available[1][::-1]
    two = winners[0] | winners[1][::-1]
    if (two & ~mixed).any():
        raise ValueError('Winner outside the bank')
    result = dict(mixed=dict(available=counts(mixed), either_five_way_winner=counts(two),
                             selected=None), mixed_minus_homogeneous_available={})
    for i, arm in enumerate(('serial', 'released')):
        pool = available[i].any(axis=0)
        result[arm] = dict(available=counts(pool), selected=counts(selected[i]),
                           available_five=counts(available[i]), selected_five=counts(winners[i]))
        result['mixed_minus_homogeneous_available'][arm] = compare(mixed, pool, pending)
    return result


def example(runs, row):
    b = report.BUDGETS.index(BUDGET)
    def trace(run, d):
        def mask(field):
            return ''.join(str(int(v)) for v in run.data[field][d, b, row])
        return dict(draw=report.DRAWS[d], exact=mask('exact'), strict=mask('strict'),
                    energy=[round(float(v), 4) for v in run.data['energy'][d, b, row]],
                    winner=int(run.data['winner'][d, b, row]))
    return dict(row=row, **{arm: [trace(run, d) for d in range(2)] for arm,run in runs.items()})


def analyze(root):
    jobs = report.load_jobs(root, 'original')
    runs = dict(serial=jobs['serial', 17, 'full'], released=jobs['released', 0, 'full'])
    pending = []
    metrics = {m: endpoint(**runs, metric=m, pending=pending) for m in ('exact', 'strict')}
    vectors, entries = zip(*pending)
    for entry, limits in zip(entries, intervals(np.column_stack(vectors))):
        entry['ci95_pp'] = limits.tolist()
    return dict(exploratory=True, recipe='original', first_row=report.FIRST,
                puzzles=report.ROWS-report.FIRST, steps_per_start=BUDGET,
                starts_per_bank=report.STARTS, charged_steps=2*report.STARTS*BUDGET,
                test_sha=runs['released'].meta['test_sha'],
                runs={arm: {k:r.meta[k] for k in ('job','model','ema_sha','outcomes_sha')}
                      for arm,r in runs.items()},
                assignments=[dict(serial=d, released=report.DRAWS[1-i]) for i,d in enumerate(report.DRAWS)],
                bootstrap=dict(unit='puzzle', seed=BOOT_SEED, resamples=RESAMPLES,
                               method='paired percentile, conditional on weights and draws'),
                notes=[
                    'Post hoc on the 808 official mazes. No additional inference, new data or timing.',
                    'Homogeneous uses both draws from one checkpoint. Mixed takes a different draw '
                    'from each checkpoint. Lists of mixed counts use the two assignments in order. '
                    'Average the assignments per maze before resampling. They share the same 808 mazes.',
                    'Available is an oracle ceiling before selection. Either five-way winner is another '
                    'oracle ceiling after each checkpoint selects locally. Neither chooses a mixed answer.',
                    'Selected uses the first minimum energy within a single checkpoint. Energies have '
                    'different scales. A common verifier and its measured cost remain untested.',
                    'Examples were chosen after inspection. Rows and starts are zero-based, with the '
                    'CSV header excluded. Bit strings follow start order. Winners precede energy rounding.',
                ], metrics=metrics, examples=[example(runs, row) for row in (621, 241, 401)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jobs', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.jobs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for metric, scores in result['metrics'].items():
        print(metric, 'mixed availability', scores['mixed']['available'])


if __name__ == '__main__':
    main()
