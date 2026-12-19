"""Post-hoc pre-merge and endpoint availability on the official 808 mazes.

python -m experiments.alternative_descent.final_pool JOBS --out summary.json
No solver calls. all_wrong is one bit per start for the last triplet alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.alternative_descent import report


def paired(a, b):
    """Two Boolean outcomes observed on the very same fit/draw/maze triples."""
    if a.shape != b.shape or a.dtype != bool or b.dtype != bool:
        raise ValueError('Expected paired Boolean outcomes of identical shape')
    return dict(neither=int((~a & ~b).sum()), first_only=int((a & ~b).sum()),
                second_only=int((~a & b).sum()), both=int((a & b).sum()))


def starts(run, budget, field):
    return run.data[field][:, report.BUDGETS.index(budget), report.FIRST:]


def pools(run, budget):
    # The full set of 15 lane answers is absent only when every start has
    # all three lanes wrong. An exact endpoint can come from another start.
    wrong = starts(run, budget, 'all_wrong')
    if not np.isin(wrong, [0, 1]).all():
        raise ValueError('Pre-merge flags require a branching run')
    return dict(pre=(wrong == 0).any(-1),
                final=starts(run, budget, 'exact').any(-1),
                selected=run.selected('exact', budget)[:, report.FIRST:])


def summarize(pre, final, selected, replay=None):
    if (selected & ~final).any():
        raise ValueError('Cannot select an unavailable exact answer')
    union = pre | final
    result = dict(observations=pre.size, pre=int(pre.sum()), final=int(final.sum()),
                  union=int(union.sum()), union_percent=100 * float(union.mean()),
                  pre_vs_final=paired(pre, final),
                  selected_without_pre=int((selected & ~pre).sum()))
    if replay is not None:
        # Fixed subset is defined by the intact run, never the replay.
        result['intact_vs_self_selected_when_intact_pre_absent'] = paired(
            selected[~pre], replay[~pre])
    return result


def availability(runs, budget, replays=None):
    items = [pools(run, budget) for run in runs]
    fits = {}
    if replays is not None:
        if len(replays) != len(runs):
            raise ValueError('Need a matched self replay for every fit')
        for item, replay in zip(items, replays):
            item['replay'] = replay.selected('exact', budget)[:, report.FIRST:]
    for run, item in zip(runs, items):
        counts = summarize(**item)
        if replays is not None:
            mask = ~item['pre'] & (item['selected'] != item['replay'])
            counts['discordant_without_pre'] = [
                dict(draw=report.DRAWS[d], row=int(i)+report.FIRST,
                     exact_policy='intact' if item['selected'][d, i] else 'self')
                for d, i in np.argwhere(mask)]
        fits[str(run.meta['seed'])] = counts
    stack = {name: np.stack([r[name] for r in items]) for name in items[0]}
    return dict(pooled=summarize(**stack), fits=fits)


def release_vs_serial(release, serial, budget):
    a, b = [starts(r, budget, 'exact') for r in (release, serial)]
    x, y = [r.selected('exact', budget)[:, report.FIRST:] for r in (release, serial)]
    both = a.any(-1) & b.any(-1)
    same = (a == b).all(-1)
    return dict(selected=paired(x, y), selected_when_both_available=paired(x[both], y[both]),
                selected_when_exact_masks_match=paired(x[same], y[same]))


def selection_case(release, serial, row, budget, draw):
    d, b = report.DRAWS.index(draw), report.BUDGETS.index(budget)
    def record(run):
        def mask(field):
            return ''.join(str(int(v)) for v in run.data[field][d, b, row])
        w = int(run.data['winner'][d, b, row])
        return dict(job=run.meta['job'], exact=mask('exact'), strict=mask('strict'),
                    winner=w, energy=round(float(run.data['energy'][d, b, row, w]), 4))
    return dict(row=row, budget=budget, draw=draw,
                released=record(release), serial=record(serial))


def branch_case(runs, row):
    """Counts over both draws and five starts, with selection reported by draw."""
    def record(run):
        i = report.BUDGETS.index(336)
        def count(field):
            return int(run.data[field][:, i, row].sum())
        wrong = run.data['all_wrong'][:, i, row]
        return dict(job=run.meta['job'], exact=count('exact'), strict=count('strict'),
                    starts_with_exact_pre=None if (wrong == -1).all() else int((wrong == 0).sum()),
                    selected=run.selected('exact', 336)[:, row].astype(int).tolist())
    return dict(row=row, budget=336, starts_per_run=len(report.DRAWS)*report.STARTS,
                runs={label: record(r) for label, r in runs.items()})


def analyze(root):
    jobs = report.load_jobs(root, 'original')
    if any(('opposed', s, 'self') not in jobs for s in report.SEEDS['opposed']):
        raise ValueError('Both opposed self replays required')
    def runs(arm, mode='full'):
        return [jobs[arm, s, mode] for s in report.SEEDS[arm]]
    release, serial = runs('released')[0], runs('serial')[0]
    opposed, width, neutral = runs('opposed'), runs('width'), runs('opposed', 'self')
    used = dict(released=release, serial17=serial)
    for label, group in [('opposed', opposed), ('width', width), ('self', neutral)]:
        used.update({f"{label}{r.meta['seed']}": r for r in group})

    budgets = {}
    for budget in report.BUDGETS:
        serial_pool = starts(serial, budget, 'exact').any(-1)
        budgets[str(budget)] = dict(
            serial=dict(observations=serial_pool.size, final=int(serial_pool.sum()),
                        final_percent=100 * float(serial_pool.mean())),
            opposed=availability(opposed, budget, neutral), width=availability(width, budget),
            release_vs_serial=release_vs_serial(release, serial, budget))
    # This union reuses the same five trajectories at both logged budgets.
    # No union across different models, seeds, or draw streams.
    archives = []
    for run in opposed:
        events = [pools(run, b) for b in report.BUDGETS]
        archives.append(np.logical_or.reduce([x['pre'] | x['final'] for x in events]))
    archive = np.stack(archives)
    return dict(exploratory=True, recipe='original', first_row=report.FIRST,
                puzzles=report.ROWS-report.FIRST, draw_seeds=report.DRAWS,
                test_sha=release.meta['test_sha'],
                outcomes_sha={r.meta['job']: r.meta['outcomes_sha'] for r in used.values()},
                notes=[
                    'Each observation is one maze, draw and fit. Only 808 distinct mazes contribute.',
                    'Pre means at least one exact answer among the last three lanes of any of five starts. '
                    'Final means any of five exact endpoints after merging and recovery. Union means either.',
                    'Selection uses the first minimum-energy endpoint. Availability is an oracle diagnostic. '
                    'The last triplets already depend on earlier writes. These counts cannot isolate their effects.',
                    'Two-by-two tables follow key order. First only in pre_vs_final means a lost pool. '
                    'Second only means a rescue. The self replay selects its own winner. '
                    'The subset without an exact pre-merge answer is defined by the intact model. '
                    'Differences within that subset cannot estimate the average causal effect of messages.',
                    'Illustrations were picked after inspection. Rows and starts are zero-based. '
                    'Bit strings run from start 0 to 4. Matching scores do not imply identical candidate paths. '
                    'Compare energy only within each run. Branch selected flags follow draw_seeds.',
                ], budgets=budgets,
                opposed_union_across_both_budgets=dict(observations=archive.size,
                    available=int(archive.sum()), percent=100 * float(archive.mean())),
                selection_examples=[selection_case(release, serial, row, b, 12341)
                                    for b, row in [(168, 817), (168, 897), (336, 817), (336, 314)]],
                branch_examples=[branch_case(used, row) for row in (609, 660, 255)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.jobs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for budget, data in result['budgets'].items():
        print(budget, 'opposed', data['opposed']['pooled'])


if __name__ == '__main__':
    main()
