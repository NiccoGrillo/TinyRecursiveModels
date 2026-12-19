"""Replay transfer evidence and audit input, training, test and Slurm provenance.

Verification needs only the repository and NumPy. No checkpoints or puzzle files.
"""
import argparse
import json
from pathlib import Path

from ..alternative_descent.training_history import read_job
from ..alternative_descent.verify import accounting, close
from . import launch, report, stage, transitions
from .launch import FITS, REUSE, check, digest, ledger, read

E = stage.EVIDENCE
OLD = stage.OLD/'evidence'
SCORER = '4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585'


def training():
    code = stage.manifest(stage.sources())
    check(read(E/'code.json') == code, 'stale package hashes')
    current = ledger(E/'fit.tsv', FITS)
    check(len(current) == 3 and REUSE not in current, 'three new jobs required')
    source = read(OLD/'recovery.json')
    env = read(OLD/'jobs'/REUSE/'environment.json')
    env.pop('seed')
    models, clock = {}, {}
    for j,(folder,arm,seed) in zip([REUSE,*current], [('native2','serial','17'),*FITS]):
        cfg = dict(source['common'], code=code[folder])
        if folder == 'plain2':
            cfg.update(curriculum='ordinary_prefix_v1', prefix_transform_rows=0)
        fit = dict(arm=arm, seed=int(seed), parameters=1773064)
        base = OLD if j == REUSE else E
        job, current_env = read_job(base/'jobs'/j, cfg, fit, True)
        check(current_env == env, 'training environment')
        job.pop('curve')
        changes = job['summary']['all']['strata']['transformed'][1]
        check((changes>0) == (folder=='native2'), 'unexpected treatment')
        check(j != REUSE or job['ema_sha'] == launch.CARRY, 'reused model changed')
        signature = tuple(job[k] for k in ('episodes','work','schedule_sha'))
        check(clock.setdefault(seed,signature) == signature, 'unpaired schedule')
        job.update(package=folder, recipe='plain' if folder=='plain2' else 'original')
        models[j] = job
    check(len({j['ema_sha'] for j in models.values()}) == 4, 'duplicate fit')
    return models, code, env


def evaluate(models, code, env):
    tasks = [('eval2', j, 'full') for j in ['released',*models]]
    ids = ledger(E/'predict.tsv', tasks)
    check(len(ids) == 5 and not set(ids).intersection(models), 'missing evaluations')
    common = dict(test_sha=stage.TEST, train_sha=launch.TRAIN, release_sha=launch.WEIGHTS,
                  scorer_sha=SCORER, unique_sha=stage.UNIQUE,
                  rng='draw + 100000*(9*block + pass), zero-based blocks, pass 0 for fresh',
                  code={k:h for k,h in code['eval2'].items() if k.endswith('.py')})
    for j, (_,model,_) in zip(ids,tasks):
        path = E/'jobs'/j
        check(read(path/'environment.json') == dict(env,seed=241219), 'prediction environment')
        m = read(path/'predict.json')
        wanted = dict(common, job=j, model=model, mode='full')
        if model == 'released':
            wanted.update(arm='released', recipe='released', seed=0, ema_sha=launch.WEIGHTS, schedule_sha=None)
        else:
            fit = models[model]
            wanted.update(fit_code=code[fit['package']])
            wanted.update({k:fit[k] for k in ('arm','seed','recipe','ema_sha','schedule_sha')})
        check(all(m[k]==v for k,v in wanted.items()), f'evaluation mismatch {j}')
        check(m['outcomes_sha']==digest(path/'outcomes.npz'), f'outcomes mismatch {j}')
    return ids


def allocation(models, ids):
    stages = {j:'training' for j in models if j != REUSE}
    stages.update({j:'prediction' for j in ids})
    for line in (E/'allocation.psv').read_text().splitlines():
        check(int(line.split('|')[7]) == 180, 'unexpected reservation')
    costs = accounting(E/'allocation.psv', stages)
    # Include the parent study for the global peak. Reuse 9632856 exactly once.
    events = []
    for path in (OLD,E):
        for line in (path/'allocation.psv').read_text().splitlines():
            row = line.split('|')
            events += [(row[4],1), (row[6],-1)]
    peak = live = 0
    for _,delta in sorted(events):
        live += delta
        peak = max(live,peak)
    check(peak<=5 and live==0, 'combined peak exceeded')
    costs.update(combined_peak=peak, reused=REUSE,
                 combined_gpu_seconds=read(OLD/'accounting.json')['gpu_seconds']+costs['gpu_seconds'])
    return costs


def replay(write=False):
    models, code, env = training()
    ids = evaluate(models,code,env)
    keys = E/'jobs', E/'unique.txt'
    check(set(p.name for p in keys[0].iterdir() if p.is_dir()) == (set(models)-{REUSE}) | set(ids),
          'unexpected evidence folder')
    result = report.report(*keys)
    checks = {'training':models,'accounting':allocation(models,ids),'report':result,
              'transitions':transitions.analyze(*keys)}
    for name,obj in checks.items():
        path = E/(name+'.json')
        if write:
            path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        else:
            check(close(obj,read(path)),f'stale report {name}')
    print(checks['accounting'])
    print('Exact percent', {a: x['percent'] for a, x in result['primary']['arms'].items()})
    for name, effect in result['primary']['comparisons'].items():
        print(name, effect['delta_pp'], effect['ci95_pp'])
    print(result['decision'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    replay(p.parse_args().write)
