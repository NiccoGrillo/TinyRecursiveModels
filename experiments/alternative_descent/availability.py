"""Exploratory decomposition of the fixed five-start Maze-Hard policy.

python -m experiments.alternative_descent.availability JOBS_DIR --out availability.json
Only final-start outcome flags and the existing energy winner are needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.alternative_descent import report


CRITERIA = ('exact', 'strict')
MISSES = ('other_strict_shortest', 'official_only', 'invalid_or_not_shortest')
STATES = ('absent', 'passed_over', 'selected')


def events(runs, budget):
    """Keep fit, draw and original puzzle separate. Reduce only the start axis."""
    i = report.BUDGETS.index(budget)
    bits = {}
    for metric in CRITERIA:
        available = np.stack([r.data[metric][:, i, report.FIRST:, :].any(axis=-1) for r in runs])
        selected = np.stack([r.selected(metric, budget)[:, report.FIRST:] for r in runs])
        if (selected & ~available).any():
            raise ValueError(f'Selected {metric} endpoint absent from the five starts')
        bits[metric + '_available'] = available
        bits[metric + '_passed_over'] = available & ~selected
        bits[metric + '_selected'] = selected
    official = np.stack([r.selected('shortest', budget)[:, report.FIRST:] for r in runs])
    strict, miss = bits['strict_selected'], ~bits['exact_selected']
    if (strict & ~official).any():
        raise ValueError('Strict routes must pass the official shortest-path check')
    bits['other_strict_shortest'] = miss & strict
    bits['official_only'] = miss & official & ~strict
    bits['invalid_or_not_shortest'] = miss & ~official
    return bits


def counts(bits):
    """Raw frequencies and unconditional rates across fit/draw/puzzle triples."""
    n = bits['exact_selected'].size
    rates = {name: dict(count=int(x.sum()), percent=100 * float(x.mean()),
                        mean_per_draw=float(x.sum(axis=-1).mean())) for name, x in bits.items()}
    # Separate choosing a different shortest route despite an exact candidate
    # from drawing five endpoints that never reproduce the benchmark label.
    exact = bits['exact_available']
    cross = {k: dict(exact_available=int((bits[k] & exact).sum()),
                     exact_absent=int((bits[k] & ~exact).sum())) for k in MISSES}
    conditional = {}
    for key in CRITERIA:
        available = rates[key + '_available']['count']
        passed = rates[key + '_passed_over']['count']
        conditional[key] = 100 * passed / available if available else None
    return dict(observations=n, rates=rates, passed_over_given_available_percent=conditional,
                selected_misses_by_exact_availability=cross)


def transitions(reference, arm, metric):
    """Rows are released states and columns are continuation states."""
    def states(bits):
        return (~bits[metric + '_available'], bits[metric + '_passed_over'], bits[metric + '_selected'])
    return {r: {c: int((a & b).sum()) for c, b in zip(STATES, states(arm))}
            for r, a in zip(STATES, states(reference))}


def differences(bits, reference, pending):
    """Use one release draw per matched draw and repeat it for each fit."""
    results = {}
    for name, x in bits.items():
        delta = x.astype(np.int8) - reference[name].astype(np.int8)
        per_puzzle = delta.mean(axis=(0, 1))
        outcome = dict(delta_pp=100 * float(per_puzzle.mean()),
                       arm_only=int((delta == 1).sum()), released_only=int((delta == -1).sum()))
        pending.append((per_puzzle, outcome))
        results[name] = outcome
    return dict(changes=results,
                transitions={k: transitions(reference, bits, k) for k in CRITERIA})


def summarize(bits, reference, pending):
    result = counts(bits)
    if reference is not None:
        result['minus_released'] = differences(bits, reference, pending)
    return result


def analyze(root):
    jobs = report.load_jobs(root, 'original')
    pending, budgets = [], {}
    for budget in report.BUDGETS:
        all_bits = {arm: events([jobs[arm, s, 'full'] for s in seeds], budget)
                    for arm, seeds in report.SEEDS.items()}
        arms = {}
        for arm, bits in all_bits.items():
            reference = None if arm == 'released' else all_bits['released']
            fits = {}
            for i, seed in enumerate(report.SEEDS[arm]):
                group = {k: v[i:i+1] for k, v in bits.items()}
                fits[str(seed)] = summarize(group, reference, pending)
            arms[arm] = dict(pooled=summarize(bits, reference, pending), fits=fits)
        budgets[str(budget)] = dict(charged_steps=budget*report.STARTS, arms=arms)
    vectors, entries = zip(*pending)
    for entry, limits in zip(entries, report.intervals(np.column_stack(vectors))):
        entry['ci95_pp'] = limits.tolist()
    return dict(exploratory=True, recipe='original', first_row=report.FIRST,
                puzzles=report.ROWS-report.FIRST, starts=report.STARTS, draw_seeds=report.DRAWS,
                test_sha=jobs['released', 0, 'full'].meta['test_sha'],
                outcomes_sha={run.meta['job']: run.meta['outcomes_sha']
                              for (_, _, mode), run in jobs.items() if mode == 'full'},
                bootstrap=dict(unit='puzzle', seed=report.BOOT_SEED, resamples=report.RESAMPLES,
                               method='paired percentile, conditional on fits and draws'),
                notes=[
                    'Available means at least one of the five paid endpoints met the criterion. '
                    'This diagnostic uses answers after inference and cannot serve as a selection rule.',
                    'Selected uses the logged minimum-energy winner. Selected equals available minus passed over.',
                    'Rates use all observations. Conditional percentages use only observations with a qualifying endpoint.',
                    'Official only means the official shortest-path test passed but the strict grid check failed.',
                    'Every change is continuation minus released in percentage points. More passed over means more misses.',
                    'Transition counts use release rows and continuation columns. The release repeats once per fit.',
                    'Average draws and fits within each puzzle before resampling. Changes in the endpoint sets '
                    'also change the choices faced by the selector, so this accounting cannot isolate its causal effect.',
                ], budgets=budgets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.jobs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('budget arm metric available_pct passed_over_pct selected_pct')
    for budget, data in result['budgets'].items():
        for arm, summary in data['arms'].items():
            rates = summary['pooled']['rates']
            for metric in CRITERIA:
                print(budget, arm, metric, *(f"{rates[metric+'_'+k]['percent']:.3f}"
                                            for k in ('available', 'passed_over', 'selected')))


if __name__ == '__main__':
    main()
