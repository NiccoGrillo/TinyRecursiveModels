"""Replay both draws of the locked reader study with paired puzzle intervals.

python -m experiments.trajectory_reader.report EVIDENCE/jobs --out result.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


N, DRAWS, SEEDS = 4000, (71317, 151931), (31, 79)
RESAMPLES, BOOT_SEED = 20000, 271921
METRICS = ('exact', 'strict', 'shortest')
READERS = ('time', 'last', 'blind', 'shuffle')
TENTHS = (*READERS, 'mixed')
NINE = [0, 1, 2, 3, 4, 10, 11, 12, 13]
RIVALS = ('mixed', 'serial', 'release', 'serial_energy', 'release_energy', 'last', 'blind')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_groups(path, expected):
    if digest(path) != expected:
        raise ValueError(f'{path}: archive digest mismatch')
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        def array(key, shape, dtype):
            if key not in archive:
                raise ValueError(f'{path}: missing {key}')
            a = archive[key]
            if a.shape != shape or a.dtype != dtype:
                raise ValueError(f'{path}: incorrect shape or dtype for {key}')
            if dtype == np.uint8:
                if (a > 1).any():
                    raise ValueError(f'{path}: nonbinary flag in {key}')
                a = a.astype(bool)
            elif not np.isfinite(a).all():
                raise ValueError(f'{path}: nonfinite score in {key}')
            arrays[key] = a
            return a

        array('energy', (N, 20), np.float32)
        for name in (*TENTHS, 'serial', 'release', 'nine'):
            array(name+'_scores', (len(SEEDS), N, 9 if name == 'nine' else 10), np.float32)
        for prefix in ('', *(name+'_' for name in READERS)):
            shape = (len(SEEDS), N) if prefix else (N, 20)
            exact, strict, shortest = (array(prefix+k, shape, np.uint8) for k in METRICS)
            if ((exact & ~strict) | (strict & ~shortest)).any():
                raise ValueError(f'{path}: inconsistent route flags for {prefix or "frozen"}')
    return arrays


def read_jobs(root):
    records, runs, source = {}, {}, None
    for path in sorted(root.rglob('score.json')):
        meta = json.loads(path.read_text())
        d = meta['draw']
        if d not in DRAWS or d in records or meta['job'] != path.parent.name:
            raise ValueError(f'{path}: unexpected draw or job')
        if meta['seeds'] != list(SEEDS) or meta['rows'] != N:
            raise ValueError(f'{path}: wrong fits or puzzle count')
        common = {k:meta[k] for k in ('test_sha', 'fits', 'code', 'train_sha', 'scorer_sha') if k in meta}
        sources = (common.get('fits'), common.get('code'))
        if not common.get('test_sha') or not all(isinstance(s, dict) and s for s in sources):
            raise ValueError(f'{path}: missing test or model provenance')
        if source is not None and common != source:
            raise ValueError(f'{path}: test data, code or fits changed between draws')
        source = common
        runs[d] = {k:meta[k] for k in ('job', 'draw', 'groups_sha')}
        records[d] = read_groups(path.parent/'groups.npz', meta['groups_sha'])
    if len(records) != len(DRAWS) or len({r['job'] for r in runs.values()}) != len(DRAWS):
        raise ValueError('Two distinct score jobs required')
    # Every array has order (fit, draw, puzzle, ...). Frozen values have one
    # fit, broadcast only for comparisons with a learned policy.
    arrays = {}
    for key in records[DRAWS[0]]:
        raw = [records[d][key] for d in DRAWS]
        arrays[key] = np.stack(raw)[None] if key in (*METRICS, 'energy') else np.stack(raw, 1)
    return arrays, [runs[d] for d in DRAWS], source


def policies(a, metric):
    frozen = a[metric]
    nine = frozen[..., NINE]
    answers, available, added, chosen = {}, {}, {}, {}

    def record(name, pool, idx):
        answers[name] = np.take_along_axis(pool, idx[..., None], axis=-1)[..., 0]
        available[name] = np.broadcast_to(pool.any(-1), idx.shape)

    for name, start in [('serial', 0), ('release', 10)]:
        for size in (5, 10):
            sl = slice(start, start+size)
            record(name+'_energy'+('5' if size == 5 else ''), frozen[..., sl],
                   a['energy'][..., sl].argmin(-1))
        record(name, frozen[..., start:start+10], a[name+'_scores'].argmax(-1))
    record('nine', nine, a['nine_scores'].argmax(-1))
    for name in TENTHS:
        scores = a[name+'_scores']
        full = scores.argmax(-1)
        extra = frozen[..., 14] if name == 'mixed' else a[name+'_'+metric]
        base = np.broadcast_to(nine, scores.shape[:-1]+(9,))
        added[name] = np.broadcast_to(extra, full.shape)
        chosen[name] = full == 9
        record(name, np.concatenate([base, added[name][..., None]], axis=-1), full)
        # Keep the tenth candidate's effect on all nine scores, but forbid it
        # from being returned. 'nine' separately removes that vote entirely.
        record(name+'_forbidden', nine, scores[..., :9].argmax(-1))
    return answers, available, added, chosen


def intervals(vectors, count=RESAMPLES):
    """The same paired puzzle resamples for every endpoint, including fits."""
    n, cols = vectors.shape
    rng = np.random.default_rng(BOOT_SEED)
    values = np.empty((count, cols))
    # Repeated effect profiles can share a row in the matrix product. Draw
    # original puzzle indices first so even bootstrap quantiles are unchanged.
    profiles, keys = np.unique(vectors, axis=0, return_inverse=True)
    keys = keys.reshape(-1)
    m = len(profiles)
    for i in range(0, count, 256):
        size = min(count-i, 256)
        ix = rng.integers(n, size=(size, n))
        bins = keys[ix] + m*np.arange(size)[:, None]
        weights = np.bincount(bins.ravel(), minlength=m*size).reshape(size, m)
        values[i:i+size] = np.einsum('ij,jk->ik', weights.astype(float), profiles)
    return (100*np.quantile(values/n, [.025, .975], axis=0)).T


def contrast(arm, reference, pending):
    delta = arm.astype(np.int8) - reference.astype(np.int8)

    def paired(d):
        effect = d.mean(axis=1).mean(axis=0)
        row = dict(delta_pp=100*float(effect.mean()), pairs=d.size,
                   gains=int((d > 0).sum()), losses=int((d < 0).sum()))
        pending.append((effect, row))
        return row

    result = paired(delta)
    result['fits'] = []
    for i, d in enumerate(delta):
        fit = paired(d[None])
        fit.update(seed=SEEDS[i] if len(arm) > 1 else 0,
                   reference_seed=SEEDS[i] if len(reference) > 1 else 0,
                   gains_by_draw=(d > 0).sum(-1).tolist(), losses_by_draw=(d < 0).sum(-1).tolist())
        result['fits'].append(fit)
    return result


def describe(answers, available):
    return dict(percent=100*float(answers.mean()), mean_solved=float(answers.sum(-1).mean()),
                solved_by_draw={str(SEEDS[i] if len(answers) > 1 else 0):a.sum(-1).tolist()
                                for i, a in enumerate(answers)},
                available_percent=100*float(available.mean()),
                passed_over_percent=100*float((available & ~answers).mean()))


def tenth_counts(name, answers, available, added, chosen, strict_nine):
    """Count direct rescues, losses to replacement and pure votes separately."""
    absent = ~available['nine']
    tenth = chosen[name]
    extra = added[name]
    success = answers[name]
    new_selection = absent & success
    forbidden = answers[name+'_forbidden']
    if (new_selection & ~(tenth & extra)).any():
        raise ValueError('A successful selection lacks a correct candidate')
    counts = dict(observations=absent.size, tenth_correct=int(extra.sum()), tenth_selected=int(tenth.sum()),
                  absent=int(absent.sum()), supplied_when_absent=int((absent & extra).sum()),
                  selected_when_absent=int(new_selection.sum()),
                  rescued_mazes=int(new_selection.any(axis=(0, 1)).sum()),
                  rescued_by_fit_draw=new_selection.sum(-1).tolist(),
                  selected_without_strict_in_nine=int((new_selection & ~strict_nine).sum()),
                  gained_when_available=int((success & ~forbidden & ~absent).sum()),
                  lost_to_tenth=int((~success & forbidden).sum()),
                  lost_when_nine_alone_correct=int((~success & answers['nine']).sum()))
    # Include bounded, reproducible witnesses. All rows remain recoverable
    # from groups.npz, including cases observed in multiple fits and draws.
    counts['first_rescues'] = [dict(seed=SEEDS[i], draw=DRAWS[d], row=int(j))
                               for i, d, j in np.argwhere(new_selection)[:3]]
    return counts


def endpoint(a, metric, strict_nine, pending):
    answers, available, added, chosen = policies(a, metric)
    arms = {name:describe(y, available[name]) for name, y in answers.items()}
    result = dict(puzzles=N, arms=arms)
    if metric == 'shortest':
        return result

    # Seven locked contrasts, followed by descriptive controls.
    pairs = [('time', name) for name in (*RIVALS, 'shuffle', 'serial_energy5', 'release_energy5')]
    pairs += [('mixed', name) for name in ('serial', 'release', 'serial_energy', 'release_energy')]
    pairs += [('serial','serial_energy'), ('release','release_energy')]
    for name in TENTHS:
        forbidden = name+'_forbidden'
        pairs.extend([(name, forbidden), (forbidden,'nine'), (name,'nine')])
    result['comparisons'] = {f'{x}_minus_{y}':contrast(answers[x], answers[y], pending) for x,y in pairs}
    result['tenth'] = {name:tenth_counts(name, answers, available, added, chosen, strict_nine)
                       for name in TENTHS}
    # Both policies see exactly the same nine. Keep the denominator fixed
    # when partitioning the primary difference into two additive components.
    result['time_minus_mixed'] = {
        label:contrast(answers['time'] & mask, answers['mixed'] & mask, pending)
        for label, mask in [('nine_absent', ~available['nine']), ('nine_present', available['nine'])]}
    return result


def decide(comparisons):
    def passes(rival):
        c = comparisons['time_minus_'+rival]
        return c['ci95_pp'][0] > 0 and all(f['delta_pp'] > 0 for f in c['fits'])
    gates = {rival:passes(rival) for rival in RIVALS}
    return dict(passed=all(gates.values()), gates=gates)


def report(root):
    a, runs, source = read_jobs(root)
    strict_nine = a['strict'][..., NINE].any(-1)
    pending = []
    summary = {k:endpoint(a, k, strict_nine, pending) for k in METRICS}
    vectors, entries = zip(*pending)
    for entry, limits in zip(entries, intervals(np.column_stack(vectors))):
        entry['ci95_pp'] = limits.tolist()
    primary = summary.pop('exact')
    return dict(source=source, runs=runs, seeds=list(SEEDS), draw_seeds=list(DRAWS),
                bootstrap=dict(unit='maze', seed=BOOT_SEED, resamples=RESAMPLES,
                               method='paired percentile, conditional on fits and draws'),
                decision=decide(primary['comparisons']), primary=primary, secondary=summary,
                notes=[
                    'Serial denotes continued EBR at training seed 17. Release is the frozen upstream EMA. '
                    'Both energy policies use ten starts unless marked 5. Their fit key is 0.',
                    'Time must beat all seven named rivals on exact grids. All other contrasts are descriptive. '
                    'A passed gate requires a positive lower bound and both fit differences positive.',
                    'Gains and losses are paired observations over fits and draws. Energy selections recur '
                    'unchanged across learner fits. Only the layouts are independent resampling units.',
                    'If every change is zero, the bootstrap interval collapses and cannot establish equivalence.',
                    'Nine keeps five continued attempts and four released attempts. Mixed adds the fifth '
                    'released attempt. Shuffle disrupts lane correspondence in the time reader.',
                    'Forbidden retains the tenth vote but chooses among the original nine. Nine scores '
                    'those same attempts alone. Lost to tenth counts errors replacing a correct forbidden pick.',
                    'Absent means none of nine was correct. Rescued mazes count distinct rows rescued at '
                    'least once. Example rows are zero-based. Time minus mixed components use all layouts '
                    'as denominator and sum to the overall effect. Candidate availability uses labels offline.',
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = report(args.jobs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('Exact percent', {a:round(v['percent'], 3) for a,v in result['primary']['arms'].items()})
    for name in RIVALS:
        effect = result['primary']['comparisons']['time_minus_'+name]
        print('time minus', name, effect['delta_pp'], effect['ci95_pp'])
    print(result['decision'])


if __name__ == '__main__':
    main()
