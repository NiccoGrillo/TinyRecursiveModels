"""Describe changes in selected routes and exact candidate availability.

python -m experiments.maze_transfer.transitions JOBS_DIR UNIQUE --out file.json

The locked primary stays in report.py. All comparisons here are descriptive.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import report


ROUTES = ('not_strict', 'other_shortest', 'exact')
CANDIDATES = ('absent', 'passed_over', 'selected')


def states(jobs, recipe):
    """Keep (fit, draw, maze) order after first-minimum-energy selection."""
    def field(name):
        return np.stack([jobs[recipe, seed][name] for seed in report.SEEDS[recipe]])

    exact, strict, available = field('exact'), field('strict'), field('exact_available')
    if (exact & (~strict | ~available)).any():
        raise ValueError('Selected exact route must be strict and available')
    if not np.array_equal(field('exact_passed_over'), available & ~exact):
        raise ValueError('Inconsistent passed-over flag')
    # State 2 is the same exact event in both tables.
    return (strict.astype(np.int8) + exact, available.astype(np.int8) + exact)


def table(before, after, labels):
    """Raw matched counts, with reference rows and comparison columns."""
    counts = np.bincount((3 * before + after).ravel(), minlength=9).reshape(3, 3)
    return {row: dict(zip(labels, cells)) for row, cells in zip(labels, counts.tolist())}


def compare(reference, treatment, pending):
    # Only the single release is reused across both matched fits. Repeating
    # a release observation does not create independent bootstrap samples.
    r0, r1 = np.broadcast_arrays(reference[0], treatment[0])
    a0, a1 = np.broadcast_arrays(reference[1], treatment[1])

    def change(before, after):
        return after.astype(np.int8) - before.astype(np.int8)

    def net_exact_from(earlier):
        return change((r1 == earlier) & (r0 == 2), (r0 == earlier) & (r1 == 2))

    effects = dict(exact=change(r0 == 2, r1 == 2),
                   strict=change(r0 > 0, r1 > 0),
                   other_shortest=change(r0 == 1, r1 == 1),
                   available=change(a0 > 0, a1 > 0),
                   passed_over=change(a0 == 1, a1 == 1),
                   net_not_strict_to_exact=net_exact_from(0),
                   net_other_shortest_to_exact=net_exact_from(1))
    for equivalent in (effects['strict'] - effects['other_shortest'],
                       effects['available'] - effects['passed_over'],
                       effects['net_not_strict_to_exact'] + effects['net_other_shortest_to_exact']):
        if not np.array_equal(equivalent, effects['exact']):
            raise ValueError('Exact change decomposition failed')
    changes = {}
    for key, delta in effects.items():
        # Average over draws and fits before resampling entire mazes.
        per_maze = delta.mean(axis=(0, 1))
        entry = dict(delta_pp=100 * float(per_maze.mean()),
                     gains=int((delta > 0).sum()), losses=int((delta < 0).sum()))
        if pending is not None:
            pending.append((per_maze, entry))
        changes[key] = entry
    return dict(pairs=r0.size, selected_routes=table(r0, r1, ROUTES),
                exact_candidates=table(a0, a1, CANDIDATES), changes=changes)


def summarize(jobs):
    values = {arm: states(jobs, arm) for arm in report.SEEDS}
    pending, results = [], {}
    for arm, ref in report.PAIRS:
        before, after = values[ref], values[arm]
        pooled = compare(before, after, pending)
        fits = {}
        for i, seed in enumerate(report.SEEDS[arm]):
            j = 0 if ref == 'released' else report.SEEDS[ref].index(seed)
            fits[str(seed)] = compare(tuple(v[j:j+1] for v in before),
                                      tuple(v[i:i+1] for v in after), None)
        results[f'{arm}_minus_{ref}'] = dict(pooled=pooled, fits=fits)
    vectors, entries = zip(*pending)
    for entry, limits in zip(entries, report.intervals(np.column_stack(vectors))):
        entry['ci95_pp'] = limits.tolist()
    return results


def analyze(root, flags):
    jobs, unique, runs, source = report.read_jobs(root, flags)
    return dict(descriptive=True, source=source, unique_routes=int(unique.sum()),
                outcomes_sha={r['job']: r['outcomes_sha'] for r in runs},
                bootstrap=dict(unit='maze', seed=report.BOOT_SEED, resamples=report.RESAMPLES,
                               method='paired percentile, conditional on fits and draws'),
                notes=[
                    'Each table uses reference rows and comparison columns. Original uses disrupted '
                    'prefixes. Plain uses the matched ordinary continuation.',
                    'Counts include every fit and draw on each maze. The same release is reused in both '
                    'fit comparisons. Only pooled effects have intervals, resampling whole mazes.',
                    'Other shortest is a strict shortest route differing from the reference answer. '
                    'Not strict includes non-shortest routes and failures to preserve the grid.',
                    'Exact change equals strict change minus other shortest change. It also equals the '
                    'sum of the two net transitions to exact, counting reverse transitions as losses.',
                    'Exact change also equals available change minus passed-over change. A positive '
                    'passed-over change means more missed opportunities. Availability uses labels offline.',
                    'Candidate sets and scores both change across models. These tables cannot isolate '
                    'the causal contribution of the selector or establish which rule a network learned.',
                ], comparisons=summarize(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('unique', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.jobs, args.unique)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, pair in result['comparisons'].items():
        print(name, 'percentage points')
        for key, row in pair['pooled']['changes'].items():
            print(f"  {key} {row['delta_pp']:+.3f} {row['ci95_pp']}")


if __name__ == '__main__':
    main()
