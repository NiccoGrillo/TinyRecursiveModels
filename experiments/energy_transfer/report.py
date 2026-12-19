"""Replay the fixed-candidate Maze-Hard energy crossover in LOCK.md.

python -m experiments.energy_transfer.report EVIDENCE/jobs --out result.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


N, SHARDS, STARTS = 5000, 5, 5
SEEDS = (0, 17, 53)
METRICS = ('strict', 'exact', 'shortest')
RESAMPLES, BOOT_SEED = 20000, 681921

# Each (generator, scorer) pair indexes the seed list. None selects by the
# generator's output confidence. The two-fit arms always follow seed 17, 53.
ARMS = {
    'release': ((0, 0),),
    'native': ((1, 1), (2, 2)),
    'release_by_plain': ((0, 1), (0, 2)),
    'plain_by_release': ((1, 0), (2, 0)),
    'plain_by_other': ((1, 2), (2, 1)),
    'release_by_confidence': ((0, None),),
    'plain_by_confidence': ((1, None), (2, None)),
}
PAIRS = (
    ('native', 'release'),
    ('release_by_plain', 'release'),
    ('plain_by_release', 'release'),
    ('native', 'plain_by_release'),
    ('native', 'release_by_plain'),
    ('plain_by_other', 'release'),
    ('native', 'plain_by_other'),
    ('plain_by_other', 'plain_by_release'),
    ('release_by_confidence', 'release'),
    ('plain_by_confidence', 'native'),
    ('plain_by_confidence', 'release_by_confidence'),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_groups(path, expected):
    if digest(path) != expected:
        raise ValueError(f'{path}: archive digest mismatch')
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in (*METRICS, 'energy', 'confidence'):
            shape = (N, 3, 3, STARTS) if key == 'energy' else (N, 3, STARTS)
            dtype = np.uint8 if key in METRICS else np.float32
            if key not in archive:
                raise ValueError(f'{path}: missing {key}')
            x = archive[key]
            if x.shape != shape or x.dtype != dtype:
                raise ValueError(f'{path}: wrong shape or dtype for {key}')
            if key in METRICS:
                if (x > 1).any():
                    raise ValueError(f'{path}: nonbinary {key}')
                x = x.astype(bool)
            elif not np.isfinite(x).all():
                raise ValueError(f'{path}: nonfinite {key}')
            arrays[key] = x
    if ((arrays['exact'] & ~arrays['strict']) | (arrays['strict'] & ~arrays['shortest'])).any():
        raise ValueError(f'{path}: inconsistent route flags')
    return arrays


def read_jobs(root):
    records, runs, source = {}, {}, None
    for path in sorted(Path(root).rglob('score.json')):
        meta = json.loads(path.read_text())
        shard = meta.get('shard')
        if type(shard) is not int or shard not in range(SHARDS) or shard in records:
            raise ValueError(f'{path}: unexpected or duplicate shard')
        if meta.get('job') != path.parent.name or meta['job'] in [r['job'] for r in runs.values()]:
            raise ValueError(f'{path}: unexpected or duplicate job')
        if (type(meta.get('rows')) is not int or meta['rows'] != N
                or type(meta.get('first')) is not int or meta['first'] != N*shard
                or meta.get('seeds') != list(SEEDS)):
            raise ValueError(f'{path}: wrong layout range or seeds')
        common = {k: meta.get(k) for k in ('test_sha', 'train_sha', 'code', 'seeds', 'ema_sha')}
        ema = common['ema_sha']
        if (not all(common.values()) or not isinstance(common['code'], (dict, str))
                or not all(isinstance(common[k], str) for k in ('test_sha', 'train_sha'))
                or not isinstance(ema, list) or len(ema) != len(SEEDS)
                or not all(isinstance(s, str) and s for s in ema) or len(set(ema)) != len(ema)):
            raise ValueError(f'{path}: missing or invalid provenance')
        if source is not None and common != source:
            raise ValueError(f'{path}: changed data, code or weights across shards')
        source = common
        records[shard] = read_groups(path.parent/'groups.npz', meta.get('groups_sha'))
        runs[shard] = {k: meta[k] for k in ('job', 'shard', 'first', 'rows', 'groups_sha')}
    if len(records) != SHARDS:
        raise ValueError(f'Expected {SHARDS} complete score jobs')
    arrays = {k: np.concatenate([records[i][k] for i in range(SHARDS)]) for k in records[0]}
    return arrays, [runs[i] for i in range(SHARDS)], source


def choices(energy, confidence):
    """Choose starts once, before consulting any route flags. Ties go to the first."""
    low, high = energy.argmin(-1), confidence.argmax(-1)
    return {
        name: np.column_stack([high[:, g] if s is None else low[:, g, s] for g, s in pairs])
        for name, pairs in ARMS.items()
    }


def describe(selected, pool):
    available = pool.any(-1)
    missed = available & ~selected
    per_start = 100*pool.reshape(-1, STARTS).mean(0)
    return dict(observations=selected.size, solved=int(selected.sum()),
                percent=100*float(selected.mean()), mean_solved=float(selected.sum(0).mean()),
                available=int(available.sum()), available_percent=100*float(available.mean()),
                passed_over=int(missed.sum()), passed_over_percent=100*float(missed.mean()),
                per_start_percent=per_start.tolist(), first_percent=float(per_start[0]),
                single_percent=100*float(pool.mean()))


def intervals(vectors, count):
    """Shared paired percentile intervals, one row per distinct layout."""
    n, cols = vectors.shape
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((count, cols))
    # Compress repeated joint effects only after assigning the original layout
    # indices. This preserves the random sequence of a direct layout bootstrap.
    profiles, keys = np.unique(vectors, axis=0, return_inverse=True)
    keys, m = keys.reshape(-1), len(profiles)
    for i in range(0, count, 128):
        size = min(count-i, 128)
        bins = keys[rng.integers(n, size=(size, n))]
        bins += m*np.arange(size)[:, None]
        weights = np.bincount(bins.ravel(), minlength=size*m).reshape(size, m)
        draws[i:i+size] = np.einsum('ij,jk->ik', weights.astype(float), profiles)
    return (100*np.quantile(draws/n, [.025, .975], axis=0)).T


def compare(arm, reference, pending):
    # A single release column broadcasts against both fits. Keep the two
    # observations together, including the case where opposite changes cancel.
    delta = arm.astype(np.int8) - reference.astype(np.int8)

    def paired(d):
        layout = d.reshape(len(d), -1).mean(1)
        row = dict(delta_pp=100*float(layout.mean()), pairs=d.size,
                   gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                   layouts=len(d), layout_gains=int((layout > 0).sum()),
                   layout_losses=int((layout < 0).sum()))
        pending.append((layout, row))
        return row

    result = paired(delta)
    result['fits'] = []
    for i in range(delta.shape[1]):
        seed = SEEDS[i+1] if delta.shape[1] == 2 else 0
        fit = paired(delta[:, i])
        fit.update(seed=seed, reference_seed=seed if reference.shape[1] == 2 else 0)
        result['fits'].append(fit)
    return result


def endpoint(flags, selected, pending):
    answers, pools, arms = {}, {}, {}
    for name, pairs in ARMS.items():
        # A scorer swap changes only the chosen index within this generator.
        pool = flags[:, [g for g, s in pairs], :]
        answer = np.take_along_axis(pool, selected[name][..., None], axis=-1)[..., 0]
        answers[name], pools[name] = answer, pool
        arms[name] = describe(answer, pool)
        arms[name]['fits'] = [
            dict(describe(answer[:, i:i+1], pool[:, i:i+1]), seed=SEEDS[i+1] if len(pairs) == 2 else 0,
                 generator_seed=SEEDS[g], scorer_seed=None if s is None else SEEDS[s])
            for i, (g, s) in enumerate(pairs)
        ]
    comparisons = {f'{a}_minus_{b}': compare(answers[a], answers[b], pending) for a, b in PAIRS}

    # The native difference equals the availability difference minus the
    # passed-over difference. Additional diagnostics use the same resamples.
    def diagnostics(name):
        pool = pools[name]
        available = pool.any(-1)
        return dict(available=available, passed_over=available & ~answers[name],
                    first=pool[..., 0], single=pool)

    native, release = diagnostics('native'), diagnostics('release')
    diagnostics_delta = {k: compare(native[k], release[k], pending) for k in native}
    return dict(layouts=len(flags), arms=arms, comparisons=comparisons,
                native_minus_release_diagnostics=diagnostics_delta)


def decision(comparisons):
    def passes(key):
        c = comparisons[key]
        return c['ci95_pp'][0] > 0 and all(f['delta_pp'] > 0 for f in c['fits'])

    first = passes('native_minus_release')
    return dict(replication_passed=first, transfer_tested=first,
                transfer_passed=passes('release_by_plain_minus_release') if first else None)


def report(root):
    arrays, runs, source = read_jobs(root)
    selected = choices(arrays['energy'], arrays['confidence'])
    pending = []
    metrics = {m: endpoint(arrays[m], selected, pending) for m in METRICS}
    vectors, entries = zip(*pending)
    for row, limits in zip(entries, intervals(np.column_stack(vectors), RESAMPLES)):
        row['ci95_pp'] = limits.tolist()
    strict = metrics.pop('strict')
    return dict(source=source, runs=runs, primary_metric='strict', primary=strict, secondary=metrics,
                decision=decision(strict['comparisons']),
                bootstrap=dict(unit='layout', seed=BOOT_SEED, resamples=RESAMPLES,
                               method='paired percentile, conditional on fits and starts'),
                notes=[
                    'Each arm uses the first minimum of one scorer on five fixed candidates. '
                    'Confidence controls use the first maximum of generator confidence.',
                    'Replication and then transfer require a positive strict lower bound and '
                    'positive point gains for both fits. All other comparisons are descriptive.',
                    'Counts pool fit-layout observations. Single comparisons include all five starts. '
                    'Layout counts and intervals use the within-layout average and one shared release.',
                    'Availability indicates at least one valid candidate. Passed over means available '
                    'but unselected. Both rates use all observations. First uses start zero.',
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = report(args.jobs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Strict percent', {a: x['percent'] for a, x in result['primary']['arms'].items()})
    for name, c in result['primary']['comparisons'].items():
        print(name, c['delta_pp'], c['ci95_pp'])
    print(result['decision'])


if __name__ == '__main__':
    main()
