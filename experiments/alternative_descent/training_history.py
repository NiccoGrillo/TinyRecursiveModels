"""Verify and summarize live training segments without loading a model.

From the repository root, run
    python3 -m experiments.alternative_descent.training_history --initial-only
or omit --initial-only to require both complete sets of five fits. Add
--out PATH for the machine-readable history. The default input is
../ph-energy/retrieved/<Slurm job ID>/.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re


HERE = Path(__file__).resolve().parent
RETRIEVED = HERE.parents[2] / 'ph-energy' / 'retrieved'
STEPS, BATCH = 8000, 24
LOG_STEPS = (1, 10, *range(100, STEPS + 1, 100))
ARMS = {('serial', 17), ('opposed', 17), ('opposed', 53), ('width', 17), ('width', 53)}
STRATA = ('native', 'transformed', 'carry')
FILES = ('config.json', 'environment.json', 'done.json', 'train.jsonl')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def clock(seed):
    """Replay the Python-side reset lengths and prefix draws in fit.plan.

    The separate PyTorch permutation stream is checked by matching reported
    schedule hashes across arms and protocols, without regenerating indices.
    """
    rng = random.Random(seed + 119)
    left = resets = work = 0
    for k in range(1, STEPS + 1):
        prefix = 27
        if not left:
            left = rng.choice((1, 1, 2, 2, 3))
            if rng.random() < 0.8:
                prefix = rng.randint(5, 27)
            resets += BATCH
        left -= 1
        work += (prefix + 15) * BATCH
        if k in LOG_STEPS:
            yield k, resets, work


def validate_rows(rows, seed, recovery):
    check(len(rows) == len(LOG_STEPS), 'missing or extra log records')
    step = resets = seconds = peak = 0
    for r, (end, episodes, work) in zip(rows, clock(seed)):
        check((r['step'], r['rounds']) == (end, end-step), f'log gap at step {end}')
        check((r['episodes'], r['depth_work']) == (episodes, work), f'work mismatch at step {end}')
        check(all(math.isfinite(x) and x >= 0 for key, x in r.items() if key != 'strata'),
              f'invalid metric at step {end}')
        check(r['seconds'] > seconds and r['peak_bytes'] >= peak and r['peak_bytes'] > 0,
              f'invalid time or peak memory at step {end}')
        total_loss = r['nll'] + .5*r['ramp'] + .02*r['convergence'] + .2*r['guide']
        check(math.isclose(r['loss'], total_loss, abs_tol=1e-7, rel_tol=2e-6),
              f'loss decomposition mismatch at step {end}')
        n = r['rounds']*BATCH
        solves = round(n*r['exact'])
        check(0 <= solves <= n and abs(n*r['exact']-solves) < .005,
              f'invalid exact count at step {end}')
        check(('strata' in r) == recovery, f'unexpected strata schema at step {end}')
        if recovery:
            strata = r['strata']
            check(len(strata) == 3 and all(type(a) is int and type(b) is int and 0 <= a <= b
                                           for a, b in strata), f'invalid stratum counts at step {end}')
            fresh = episodes-resets
            check(sum(a for a, _ in strata) == solves and sum(b for _, b in strata) == n
                  and strata[1][1] <= fresh//3 and strata[2][1] == n-fresh,
                  f'inconsistent strata at step {end}')
        step, resets, seconds, peak = end, episodes, r['seconds'], r['peak_bytes']


def summarize(rows):
    # fit.py logs means over 1, 9 and 90 updates in the first 100, then
    # complete 100-update windows. Each update grades exactly 24 segments.
    updates = sum(r['rounds'] for r in rows)
    solves = sum(round(r['exact'] * r['rounds'] * BATCH) for r in rows)
    summary = dict(start=rows[0]['step'] - rows[0]['rounds'] + 1, end=rows[-1]['step'],
                   nll=sum(r['rounds']*r['nll'] for r in rows)/updates,
                   exact=solves/(BATCH*updates), solves=solves, segments=BATCH*updates)
    if 'strata' in rows[0]:
        summary['strata'] = {name: [sum(r['strata'][i][j] for r in rows) for j in (0, 1)]
                             for i, name in enumerate(STRATA)}
    return summary


def read_job(folder, common, fit, recovery):
    raw = {name: (folder/name).read_bytes() for name in FILES}
    config, env, done = (json.loads(raw[f]) for f in FILES[:3])
    check(config == {**common, **fit}, 'config differs from manifest')
    check(env.pop('seed') == fit['seed'] and 'GH200' in env['gpu'], 'environment mismatch')
    check((done['arm'], done['seed'], done['steps']) == (fit['arm'], fit['seed'], STEPS),
          'incomplete or misidentified fit')
    for key in ('schedule_sha', 'ema_sha'):
        check(re.fullmatch('[a-f0-9]{64}', done[key]), f'invalid {key}')
    rows = [json.loads(line) for line in raw['train.jsonl'].splitlines()]
    validate_rows(rows, fit['seed'], recovery)
    final = rows[-1]
    check((done['episodes'], done['work']) == (final['episodes'], final['depth_work']),
          'done record differs from final counters')
    check(final['seconds'] <= done['seconds'] <= 3*3600, 'invalid training duration')
    curve = [summarize(rows[:3])] + [summarize([r]) for r in rows[3:]]
    summary = dict(early=curve[0], middle=curve[39], late=curve[-1], all=summarize(rows))
    job = dict(**done, parameters=fit['parameters'], peak_bytes=final['peak_bytes'],
               sha256={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
               summary=summary, curve=curve)
    return job, env


def manifest(path, recovery):
    spec = json.loads(path.read_bytes())
    common = spec['common']
    check((common['steps'], common['batch']) == (STEPS, BATCH), 'unexpected training dimensions')
    check(len(spec['fits']) == 5 and {(v['arm'], v['seed']) for v in spec['fits'].values()} == ARMS,
          'missing or duplicate arm and seed')
    for v in spec['fits'].values():
        check(v['parameters'] == (1773064 if v['arm'] == 'serial' else 1910476),
              'unexpected parameter count')
    check(all(j.isdecimal() for j in spec['fits']), 'invalid Slurm ID')
    if recovery:
        check((common['curriculum'], common['prefix_transform_rows']) == ('original_targets_v1', 8),
              'wrong recovery curriculum')
    else:
        check('curriculum' not in common, 'wrong initial curriculum')
    return spec


def paired_changes(protocols):
    """Descriptive differences at matching schedule points, conditional on each fit."""
    initial = {(job['arm'], job['seed']): jid for jid, job in protocols['initial']['jobs'].items()}
    changes = []
    for jid, job in protocols.get('recovery', {}).get('jobs', {}).items():
        before = initial[job['arm'], job['seed']]
        orig = protocols['initial']['jobs'][before]['summary']
        delta = {window: dict(nll=value['nll'] - orig[window]['nll'],
                              exact_points=100 * (value['exact'] - orig[window]['exact']))
                 for window, value in job['summary'].items()}
        changes.append(dict(arm=job['arm'], seed=job['seed'], initial=before, recovery=jid,
                            recovery_minus_initial=delta))
    return changes


def history(root=RETRIEVED, initial_only=False, evidence=HERE/'evidence'):
    protocols, schedules, strata_counts = {}, {}, {}
    seen_jobs, seen_ema = set(), set()
    environment = None
    first = manifest(evidence/'manifest.json', False)
    sets = {'initial': first}
    if not initial_only:
        second = manifest(evidence/'recovery.json', True)
        expected = first['common']
        code = second['common']['code']
        expected_code = {**expected['code'], 'fit.py': code['fit.py'], 'RECOVERY.md': code['RECOVERY.md']}
        check(second['common'] == dict(expected, code=expected_code, curriculum='original_targets_v1',
                                       prefix_transform_rows=8), 'shared training settings changed')
        check(all(first[k] == second[k] for k in ('upstream_commit', 'upstream_sha', 'container')),
              'upstream or container changed')
        sets['recovery'] = second
    for name, spec in sets.items():
        jobs = {}
        for jid, fit in spec['fits'].items():
            try:
                job, env = read_job(root/jid, spec['common'], fit, name == 'recovery')
            except (OSError, KeyError, TypeError, ValueError) as err:
                raise ValueError(f'{name} job {jid}: {err}') from err
            check(jid not in seen_jobs and job['ema_sha'] not in seen_ema, f'duplicate job or EMA {jid}')
            seen_jobs.add(jid)
            seen_ema.add(job['ema_sha'])
            if environment is None:
                environment = env
            check(environment == env, f'runtime changed for {jid}')
            seed = job['seed']
            check(schedules.setdefault(seed, job['schedule_sha']) == job['schedule_sha'],
                  f'unpaired schedule for {jid}')
            if name == 'recovery':
                counts = [[v[1] for v in w['strata'].values()] for w in job['curve']]
                check(strata_counts.setdefault(seed, counts) == counts, f'unpaired strata for {jid}')
            jobs[jid] = job
        protocols[name] = dict(archive_sha=spec['archive_sha'], jobs=jobs,
                               work=sum(v['work'] for v in jobs.values()),
                               seconds=sum(v['seconds'] for v in jobs.values()))
    check(len(set(schedules.values())) == 2, 'seed schedules coincide')
    return dict(scope='Live training segments. No evaluation or EMA scores.',
                units='NLL in nats per cell, exact as a fraction. Strata contain [solves, segments].',
                clock='Seconds inside fit, including checkpoint writes. Excludes setup and queueing.',
                work='Descent steps on individual boards including all lanes.',
                hashes='Schedule and EMA digests from done.json. No checkpoint is opened here.',
                environment=environment, protocols=protocols, paired_changes=paired_changes(protocols))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=RETRIEVED)
    p.add_argument('--initial-only', action='store_true', help='Require just the five D4 fits')
    p.add_argument('--out', type=Path, help='Optional path for JSON with all 100-update windows')
    args = p.parse_args()
    result = history(args.root, args.initial_only)
    print(result['scope'])
    print('Each column gives mean cell NLL / exact %. Windows end at updates 100, 4000, 8000.')
    for name, protocol in result['protocols'].items():
        print(f"{name}   {protocol['work']:,} descents    {protocol['seconds']:.1f} training seconds")
        for jid, job in protocol['jobs'].items():
            s = job['summary']
            values = '   '.join(f"{w['nll']:.5f} / {w['exact']*100:6.2f}" for w in
                                (s['early'], s['middle'], s['late']))
            print(f"{jid}  {job['arm']:7} {job['seed']}   {values}   {job['seconds']:.1f}s")
            for label, (a, b) in s['late'].get('strata', {}).items():
                print(f'    {label} {a}/{b}')
    if args.out:
        args.out.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
