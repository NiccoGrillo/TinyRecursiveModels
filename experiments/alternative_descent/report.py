"""Replay LOCK.md from predict.json and outcomes.npz in per-job directories.

python -m experiments.alternative_descent.report JOBS --recipe original --out result.json
The D4 replay uses --recipe d4. Both can share one tree and one released run.
This module reads no labels, grids or weights and imports no solver code.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


DRAWS = [12341, 57251]
BUDGETS = [168, 336]
ROWS, STARTS, FIRST = 1000, 5, 192
SEEDS = {'released': (0,), 'serial': (17,), 'width': (17, 53), 'opposed': (17, 53)}
CONTROLS = ('released', 'serial', 'width')
MODES = ('self', 'remove_a', 'remove_b', 'displace')
RESAMPLES, BOOT_SEED = 20000, 19261


@dataclass
class Run:
    meta: dict
    data: dict

    def selected(self, field, budget, starts=STARTS, winner=None):
        i = BUDGETS.index(budget)
        values = self.data[field][:, i]
        if starts == 1:
            return values[..., 0]
        if winner is None:
            winner = self.data['winner'][:, i]
        return np.take_along_axis(values, winner[..., None], axis=-1)[..., 0]


def load_arrays(directory, meta):
    path = directory / 'outcomes.npz'
    if not path.exists():
        path = directory / 'predictions.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta[path.stem + '_sha']:
        raise ValueError(f'{path} SHA-256 mismatch')
    shape = (len(DRAWS), len(BUDGETS), ROWS, STARTS)
    bits = ('exact', 'shortest', 'strict')
    with np.load(path, allow_pickle=False) as archive:
        data = {field: archive[field] for field in (*bits, 'energy', 'all_wrong', 'winner')}
    for field, a in data.items():
        if a.shape != (shape[:-1] if field == 'winner' else shape):
            raise ValueError(f'{path}: wrong shape for {field}')
        if field in bits:
            if not np.isin(a, (0, 1)).all():
                raise ValueError(f'{path}: invalid bits for {field}')
            data[field] = a.astype(bool)
    flags = (0, 1) if meta['arm'] in ('opposed', 'width') else (-1,)
    if not np.isin(data['all_wrong'], flags).all():
        raise ValueError(f'{path}: invalid all_wrong flags')
    if (data['strict'] & ~data['shortest']).any():
        raise ValueError(f'{path}: strict route must pass shortest')
    energy, winner = data['energy'], data['winner']
    if energy.dtype.kind != 'f' or not np.isfinite(energy).all():
        raise ValueError(f'{path}: invalid energy')
    if winner.dtype.kind not in 'iu' or not np.array_equal(winner, energy.argmin(axis=-1)):
        raise ValueError(f'{path}: winner is not the first minimum-energy start')
    return data


def load_jobs(root, recipe):
    jobs = {}
    for path in sorted(Path(root).rglob('predict.json')):
        meta = json.loads(path.read_text())
        arm, seed, mode = key = (meta['arm'], meta['seed'], meta['mode'])
        if arm != 'released' and meta['recipe'] != recipe:
            continue
        modes = ('full', *MODES) if arm in ('opposed', 'width') else ('full',)
        if seed not in SEEDS.get(arm, ()) or mode not in modes:
            raise ValueError(f'{path}: unexpected run {key}')
        if arm == 'released' and meta['recipe'] != 'released':
            raise ValueError(f'{path}: invalid release')
        if key in jobs:
            raise ValueError(f'{path}: duplicate run {key}')
        if meta['draw_seeds'] != DRAWS or meta['budgets'] != BUDGETS:
            raise ValueError(f'{path}: different draws or budgets')
        if (meta['starts'], meta['rows'], meta['batch']) != (STARTS, ROWS, 20):
            raise ValueError(f'{path}: unexpected starts, rows or batch size')
        times = np.asarray(meta['seconds_by_budget'], dtype=float)
        if times.shape != (2,) or not np.isfinite(times).all() or (times <= 0).any():
            raise ValueError(f'{path}: invalid budget timings')
        costs = np.asarray([meta['core_seconds'], meta['selector_seconds']], dtype=float)
        if (costs.shape != (2, 2, 2) or (costs < 0).any() or
                not np.allclose(times, costs.sum(axis=(0, 1)))):
            raise ValueError(f'{path}: inconsistent timing breakdown')
        jobs[key] = Run(meta, load_arrays(path.parent, meta))
    missing = [(a, s) for a, seeds in SEEDS.items() for s in seeds if (a, s, 'full') not in jobs]
    if missing:
        raise ValueError(f'Missing full runs for {recipe}: {missing}')
    reference = jobs['released', 0, 'full'].meta
    for (arm, seed, mode), run in jobs.items():
        m = run.meta
        for field in ('test_sha', 'train_sha', 'scorer_sha', 'release_sha', 'rng'):
            if m[field] != reference[field]:
                raise ValueError(f'Different {field} across jobs')
        for name in ('predict.py', 'descent.py', 'backbone.py'):
            if not m['code'].get(name) or m['code'][name] != reference['code'].get(name):
                raise ValueError(f'Different {name} across jobs')
        if arm != 'released':
            full = jobs['opposed', seed, 'full'].meta
            if not m['schedule_sha'] or m['schedule_sha'] != full['schedule_sha']:
                raise ValueError(f'Mismatched training schedule at seed {seed}')
            if mode != 'full' and m['ema_sha'] != jobs[arm, seed, 'full'].meta['ema_sha']:
                raise ValueError(f'Mismatched intervention weights at seed {seed}')
    return jobs


def intervals(vectors, count=RESAMPLES):
    """Paired bootstrap of columns of puzzle effects, using shared resamples.

    Count occurrences in each draw to avoid a resamples x puzzles x contrasts
    array. Multiplication by the occurrence matrix is the sampled column sum.
    """
    rng = np.random.default_rng(BOOT_SEED)
    n, columns = vectors.shape
    sampled = np.empty((count, columns))
    for start in range(0, count, 512):
        k = min(512, count - start)
        idx = rng.integers(n, size=(k, n))
        idx += n * np.arange(k)[:, None]
        frequencies = np.bincount(idx.ravel(), minlength=k*n).reshape(k, n)
        sampled[start:start+k] = np.einsum('ij,jk->ik', frequencies.astype(float), vectors)
    return 100 * np.quantile(sampled / n, [.025, .975], axis=0).T


def compare(a, b, pending):
    """Fit x draw x puzzle. A one-fit reference broadcasts across matched fits."""
    delta = a.astype(np.int8) - b.astype(np.int8)
    effect = delta.mean(axis=(0, 1))
    result = dict(delta_pp=100 * float(effect.mean()),
                  gains=int((delta == 1).sum()), losses=int((delta == -1).sum()),
                  net=int(delta.sum()), pairs=delta.size)
    pending.append((effect, result))
    return result


def contrast(a, b, seeds, refs, pending):
    result = compare(a, b, pending)
    fits = []
    for i, seed in enumerate(seeds):
        j = i if len(refs) > 1 else 0
        d = a[i].astype(np.int8) - b[j].astype(np.int8)
        fit = compare(a[i:i+1], b[j:j+1], pending)
        fit.update(seed=seed, reference_seed=refs[j],
                   percent=100 * float(a[i].mean()), reference_percent=100 * float(b[j].mean()),
                   gains_by_draw=(d == 1).sum(axis=1).tolist(),
                   losses_by_draw=(d == -1).sum(axis=1).tolist())
        fits.append(fit)
    result['fits'] = fits
    return result


def endpoint(jobs, pending, metric='exact', budget=336, starts=STARTS, first=FIRST):
    values, scores = {}, {}
    for arm, seeds in SEEDS.items():
        x = np.stack([jobs[arm, s, 'full'].selected(metric, budget, starts)[:, first:] for s in seeds])
        values[arm] = x
        scores[arm] = dict(percent=100 * float(x.mean()), mean_solved=float(x.sum(-1).mean()),
                           solved_by_draw={str(s): v.sum(-1).tolist() for s, v in zip(seeds, x)})
    def pair(arm, ref):
        return contrast(values[arm], values[ref], SEEDS[arm], SEEDS[ref], pending)
    return dict(metric=metric, budget=budget, starts=starts, first_row=first, puzzles=ROWS-first,
                arms=scores, opposed_minus={r: pair('opposed', r) for r in CONTROLS},
                additional={'width_minus_released': pair('width', 'released'),
                            'width_minus_serial': pair('width', 'serial'),
                            'serial_minus_released': pair('serial', 'released')})


def wrong_counts(wrong, full, replay):
    """Descriptive counts in a subset defined by the intact model's lanes."""
    rescue = full & ~replay
    harm = ~full & replay
    rescued, harmed = int((wrong & rescue).sum()), int((wrong & harm).sum())
    return dict(pairs=wrong.size, all_wrong=int(wrong.sum()),
                gains=int(rescue.sum()), losses=int(harm.sum()),
                full_solved_after_all_wrong=int((wrong & full).sum()),
                gains_after_all_wrong=rescued, losses_after_all_wrong=harmed,
                net_after_all_wrong=rescued-harmed)


def reliance(full, neutral, budget):
    # Distinguish policy effects (each arm selects its own start), a replay at
    # the intact winner and the unconditional same-start trajectory comparison.
    i = BUDGETS.index(budget)
    chosen = full.data['winner'][:, i]
    wrong = full.selected('all_wrong', budget)[:, FIRST:] == 1
    x = full.selected('exact', budget)[:, FIRST:]
    y = neutral.selected('exact', budget)[:, FIRST:]
    matched = neutral.selected('exact', budget, winner=chosen)[:, FIRST:]
    both_fail = wrong & x & ~matched & ~y
    def examples(mask):
        return [dict(draw=DRAWS[d], row=FIRST+int(p), start=int(chosen[d, FIRST+p]))
                for d, p in np.argwhere(mask)[:5]]
    return dict(selected=wrong_counts(wrong, x, y),
                fixed_full_winner=wrong_counts(wrong, x, matched),
                all_starts=wrong_counts(full.data['all_wrong'][:, i, FIRST:] == 1,
                                        full.data['exact'][:, i, FIRST:], neutral.data['exact'][:, i, FIRST:]),
                winner_changes=int((chosen[:, FIRST:] != neutral.data['winner'][:, i, FIRST:]).sum()),
                gains_after_all_wrong_with_both_replays_failing=int(both_fail.sum()),
                first_examples=examples(both_fail), first_policy_losses=examples(~x & y))


def interventions(jobs, pending, arm='opposed'):
    results, missing = {}, []
    for mode in MODES:
        seeds = [s for s in SEEDS[arm] if (arm, s, mode) in jobs]
        missing.extend([mode, s] for s in SEEDS[arm] if s not in seeds)
        if not seeds:
            continue
        results[mode] = {}
        for budget in BUDGETS:
            x, y = [np.stack([jobs[arm, s, m].selected('exact', budget)[:, FIRST:]
                              for s in seeds]) for m in ('full', mode)]
            paired = contrast(x, y, seeds, seeds, pending)
            paired.update(full_percent=100 * float(x.mean()), replay_percent=100 * float(y.mean()),
                          replay_solved_by_draw=y.sum(axis=2).tolist())
            if mode == 'self':
                paired['prewrite_by_seed'] = {
                    str(s): reliance(jobs[arm, s, 'full'], jobs[arm, s, mode], budget)
                    for s in seeds}
            results[mode][str(budget)] = paired
    return dict(full_minus_replay=results, missing=missing)


def timing(run):
    m = run.meta
    branch = m['arm'] in ('opposed', 'width')
    points = []
    for i, (budget, seconds) in enumerate(zip(BUDGETS, m['seconds_by_budget'])):
        passes = budget // 42
        point = dict(budget=budget, charged_steps=budget*STARTS, endpoint_energies=STARTS,
                     sequential_steps_per_start=passes*(34 if branch else 42),
                     exchanges=2*passes*STARTS if branch else 0,
                     core_seconds=sum(row[i] for row in m['core_seconds']),
                     selector_seconds=sum(row[i] for row in m['selector_seconds']),
                     seconds=seconds, ms_per_puzzle=1000 * seconds/(ROWS*len(DRAWS)),
                     exact_percent=100 * float(run.selected('exact', budget)[:, FIRST:].mean()))
        if branch:
            wrong = run.selected('all_wrong', budget)[:, FIRST:] == 1
            point.update(all_wrong=int(wrong.sum()),
                         solved_after_all_wrong=int((wrong & run.selected('exact', budget)[:, FIRST:]).sum()))
        points.append(point)
    return dict(job=m['job'], arm=m['arm'], seed=m['seed'], mode=m['mode'], model=m['model'],
                elapsed_seconds=m['elapsed_seconds'], warmup_seconds=m['warmup_seconds'],
                ema_sha=m['ema_sha'], outcomes_sha=m['outcomes_sha'], peak_bytes=m['peak_bytes'],
                five_start_points=points)


def report(root, recipe='original'):
    jobs = load_jobs(root, recipe)
    pending = []
    primary = endpoint(jobs, pending)
    secondary = dict(retrospective=endpoint(jobs, pending, first=0),
                     single=endpoint(jobs, pending, starts=1),
                     half=endpoint(jobs, pending, budget=168),
                     shortest=endpoint(jobs, pending, metric='shortest'),
                     strict=endpoint(jobs, pending, metric='strict'))
    ablations = interventions(jobs, pending)
    if any(arm == 'width' and mode != 'full' for arm, _, mode in jobs):
        ablations['width'] = interventions(jobs, pending, 'width')
    for n in (ROWS-FIRST, ROWS):
        vectors, targets = zip(*[(x, target) for x, target in pending if len(x) == n])
        for target, bounds in zip(targets, intervals(np.column_stack(vectors))):
            target['ci95_pp'] = bounds.tolist()
    primary['positive_lower_bounds'] = all(c['ci95_pp'][0] > 0 for c in primary['opposed_minus'].values())
    source = jobs['released', 0, 'full'].meta
    return dict(recipe=recipe, decisive=recipe == 'original', draw_seeds=DRAWS,
                test_sha=source['test_sha'], scorer_sha=source['scorer_sha'], code=source['code'],
                rng=source['rng'], batch=source['batch'],
                bootstrap=dict(unit='puzzle', seed=BOOT_SEED, resamples=RESAMPLES,
                               method='paired percentile, conditional on fits and draws'),
                notes=[
                    'Counts pool aligned fit/draw pairs. One-fit references repeat for each opposing fit.',
                    'Intervals average draws and fits within puzzle. Only the original primary is decisive.',
                    'Single start uses index zero. Timings cover 1,000 rows and both draws. Timed accuracy uses 808.',
                    'Times are measured batch throughput. Each point includes its own endpoint selector.',
                    'All wrong refers to the three candidate answers before the second write of the final pass.',
                    'Self changes all writes. These counts do not identify a causal effect of the last write.',
                ],
                primary=primary, secondary=secondary, interventions=ablations,
                runs=[timing(jobs[key]) for key in sorted(jobs)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--recipe', choices=('original', 'd4'), default='original')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = report(args.jobs, args.recipe)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(args.recipe, {arm: x['percent'] for arm, x in result['primary']['arms'].items()})
    for name, effect in result['primary']['opposed_minus'].items():
        print('opposed minus', name, effect['delta_pp'], effect['ci95_pp'])
    print('positive lower bounds', result['primary']['positive_lower_bounds'])


if __name__ == '__main__':
    main()
