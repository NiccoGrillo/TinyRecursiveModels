"""Paired transfer evaluation from the five logged endpoint archives.

python -m experiments.maze_transfer.report JOBS_DIR UNIQUE --out report.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


N, STARTS, BUDGET, BATCH = 12800, 5, 168, 20
DRAWS = [61303, 77641]
SEEDS = {'released': (0,), 'original': (17, 53), 'plain': (17, 53)}
PAIRS = (('original', 'released'), ('original', 'plain'), ('plain', 'released'))
RESAMPLES, BOOT_SEED = 20000, 201212


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_flags(path):
    rows = path.read_bytes().splitlines()
    if len(rows) != N or not set(rows) <= {b'0', b'1'}:
        raise ValueError(f'{path}: expected one binary uniqueness flag per maze')
    return np.array([v == b'1' for v in rows])


def outcomes(path, meta, unique):
    if digest(path) != meta['outcomes_sha']:
        raise ValueError(f'{path}: outcome digest mismatch')
    shape = (len(DRAWS), 1, N, STARTS)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {}
        for field in ('energy', 'winner', 'exact', 'strict', 'shortest'):
            a = archive[field]
            if a.shape != (shape[:-1] if field == 'winner' else shape):
                raise ValueError(f'{path}: invalid {field} shape')
            if field in ('exact', 'strict', 'shortest'):
                if not np.isin(a, [0, 1]).all():
                    raise ValueError(f'{path}: invalid {field} flags')
                a = a.astype(bool)
            arrays[field] = a[:, 0]
    energy, winner = arrays['energy'], arrays['winner']
    if energy.dtype.kind != 'f' or not np.isfinite(energy).all():
        raise ValueError(f'{path}: invalid energy')
    if winner.dtype.kind not in 'iu' or not np.array_equal(winner, energy.argmin(-1)):
        raise ValueError(f'{path}: winner must be first minimum energy')
    exact, strict = arrays['exact'], arrays['strict']
    if ((exact & ~strict) | (strict & ~arrays['shortest'])).any():
        raise ValueError(f'{path}: inconsistent route scores')
    if not np.array_equal(exact[:, unique], strict[:, unique]):
        raise ValueError(f'{path}: different strict and exact scores for a unique shortest route')

    def pool(a):
        return a.transpose(1, 0, 2).reshape(N, len(DRAWS)*STARTS)

    ten = pool(energy).argmin(-1)
    result = {}
    for metric in ('exact', 'strict', 'shortest'):
        values = arrays[metric]
        selected = np.take_along_axis(values, winner[..., None], axis=-1)[..., 0]
        result[metric] = selected
        if metric != 'shortest':
            result[metric + '_single'] = values[..., 0]
            result[metric + '_available'] = values.any(-1)
            result[metric + '_passed_over'] = values.any(-1) & ~selected
            result[metric + '_ten'] = pool(values)[np.arange(N), ten][None, :]
            result[metric + '_all_starts'] = pool(values).T
    return result


def timing(m):
    seconds = np.asarray(m['seconds_by_budget'], dtype=float)
    costs = np.asarray([m['core_seconds'], m['selector_seconds']], dtype=float)
    elapsed = np.asarray([m['elapsed_seconds'], m['warmup_seconds']], dtype=float)
    if (seconds.shape != (1,) or costs.shape != (2, len(DRAWS), 1)
            or not np.isfinite(costs).all() or (costs <= 0).any()
            or not np.isfinite(elapsed).all() or (elapsed < 0).any()
            or not np.allclose(seconds, costs.sum(axis=(0, 1)))
            or seconds[0] > elapsed[0] or m['peak_bytes'] <= 0):
        raise ValueError(f"{m['job']}: inconsistent timings or peak memory")
    keys = ('job', 'recipe', 'seed', 'model', 'ema_sha', 'schedule_sha', 'outcomes_sha',
            'elapsed_seconds', 'warmup_seconds', 'peak_bytes')
    return dict({k: m[k] for k in keys}, core_seconds=float(costs[0].sum()),
                selector_seconds=float(costs[1].sum()), seconds=float(seconds[0]),
                ms_per_maze=float(1000*seconds[0]/(N*len(DRAWS))))


def read_jobs(root, flags):
    unique = read_flags(flags)
    required = dict(draw_seeds=DRAWS, budgets=[BUDGET], batch=BATCH, starts=STARTS,
                    rows=N, mode='full', unique_sha=digest(flags))
    jobs, runs, schedules, source = {}, [], {}, None
    for path in sorted(root.rglob('predict.json')):
        m = json.loads(path.read_text())
        recipe, seed = key = (m['recipe'], m['seed'])
        if key in jobs or seed not in SEEDS.get(recipe, ()):
            raise ValueError(f'{path}: duplicate or unexpected job {key}')
        if m['arm'] != ('released' if recipe == 'released' else 'serial'):
            raise ValueError(f'{path}: wrong arm')
        for field, expected in required.items():
            if m[field] != expected:
                raise ValueError(f'{path}: wrong {field}')
        fields = ('test_sha', 'train_sha', 'release_sha', 'scorer_sha', 'rng', 'code')
        common = {k: m[k] for k in fields}
        if source is not None and common != source:
            raise ValueError(f'{path}: different data, release, scorer, noise or code')
        source = common
        if recipe != 'released':
            schedule = m['schedule_sha']
            if not schedule or schedules.setdefault(seed, schedule) != schedule:
                raise ValueError(f'{path}: training schedules differ at seed {seed}')
        elif m['ema_sha'] != m['release_sha']:
            raise ValueError(f'{path}: incorrect release weights')
        runs.append(timing(m))
        jobs[key] = outcomes(path.parent/'outcomes.npz', m, unique)
    missing = [(a, s) for a, seeds in SEEDS.items() for s in seeds if (a, s) not in jobs]
    if missing:
        raise ValueError(f'Missing transfer runs {missing}')
    return jobs, unique, runs, {**source, **required}


def intervals(vectors, count=RESAMPLES):
    """Ordinary puzzle bootstrap with one common resample for every column."""
    n, cols = vectors.shape
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((count, cols))
    for i in range(0, count, 256):
        size = min(count-i, 256)
        idx = rng.integers(n, size=(size, n))
        idx += n*np.arange(size)[:, None]
        weights = np.bincount(idx.ravel(), minlength=size*n).reshape(size, n)
        draws[i:i+size] = np.einsum('ij,jk->ik', weights.astype(float), vectors)
    return (100*np.quantile(draws/n, [.025, .975], axis=0)).T


def pair(delta, pending):
    # Each row contributes one effect, averaging repeated draws and then fits.
    effect = delta.mean(axis=(0, 1))
    result = dict(delta_pp=100 * float(effect.mean()), pairs=delta.size,
                  gains=int((delta > 0).sum()), losses=int((delta < 0).sum()))
    pending.append((effect, result))
    return result


def endpoint(jobs, metric, mask, pending):
    values, arms, comparisons = {}, {}, {}
    for arm, seeds in SEEDS.items():
        x = np.stack([jobs[arm, s][metric][:, mask] for s in seeds])
        values[arm] = x
        arms[arm] = dict(percent=100 * float(x.mean()), mean_solved=float(x.sum(-1).mean()),
                         solved_by_draw={str(s): v.sum(-1).tolist() for s, v in zip(seeds, x)})
    for arm, ref in PAIRS:
        # A single release run is shared, never independently resampled by fit.
        delta = values[arm].astype(np.int8) - values[ref].astype(np.int8)
        pooled = pair(delta, pending)
        fits = []
        for i, seed in enumerate(SEEDS[arm]):
            fit = pair(delta[i:i+1], pending)
            fit.update(seed=seed, reference_seed=0 if ref == 'released' else seed,
                       gains_by_draw=(delta[i] > 0).sum(-1).tolist(),
                       losses_by_draw=(delta[i] < 0).sum(-1).tolist())
            fits.append(fit)
        pooled['fits'] = fits
        comparisons[f'{arm}_minus_{ref}'] = pooled
    return dict(puzzles=int(mask.sum()), arms=arms, comparisons=comparisons)


def summarize(jobs, mask, metrics):
    if not mask.any():
        return None
    pending = []
    summary = {k: endpoint(jobs, k, mask, pending) for k in metrics}
    vectors, entries = zip(*pending)
    for entry, limits in zip(entries, intervals(np.column_stack(vectors))):
        entry['ci95_pp'] = limits.tolist()
    return summary


def decision(comparisons):
    def passes(key):
        c = comparisons[key]
        return c['ci95_pp'][0] > 0 and all(f['delta_pp'] > 0 for f in c['fits'])
    first = passes('original_minus_released')
    return dict(replication_passed=first, prefix_tested=first,
                prefix_passed=passes('original_minus_plain') if first else None)


def report(root, flags):
    jobs, unique, runs, source = read_jobs(root, flags)
    full = summarize(jobs, np.ones(N, dtype=bool), jobs['released', 0].keys())
    primary = full.pop('exact')
    strata = {}
    for k, mask in [('unique', unique), ('ties', ~unique)]:
        strata[k] = (dict(exact=primary, strict=full['strict']) if mask.all()
                     else summarize(jobs, mask, ('exact', 'strict')))
    return dict(source=source, runs=runs, charged_steps=BUDGET*STARTS, endpoint_energies=STARTS,
                bootstrap=dict(unit='maze', seed=BOOT_SEED, resamples=RESAMPLES,
                               method='paired percentile, conditional on fits and draws'),
                decision=decision(primary['comparisons']), primary=primary, secondary=full, strata=strata,
                notes=[
                    'Original uses transformed prefixes. Plain uses the same continuation without them.',
                    'Each gate requires a positive lower bound and positive estimates for both fits. '
                    'Only success against the release opens the comparison against plain.',
                    'Gains and losses count increases and decreases in the named flag. '
                    'An increase in passed-over answers is unfavorable. Availability is an offline diagnostic.',
                    'Single uses start zero. All starts averages individual attempts, with five starts per draw. '
                    'Ten pools both draws and uses one minimum-energy selection, for descriptive use only.',
                    'Times include the five-way selector and cover all puzzles in both draws.',
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('unique', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = report(args.jobs, args.unique)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Exact percent', {a: x['percent'] for a, x in result['primary']['arms'].items()})
    for name, effect in result['primary']['comparisons'].items():
        print(name, effect['delta_pp'], effect['ci95_pp'])
    print(result['decision'])


if __name__ == '__main__':
    main()
