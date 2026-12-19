"""Audit provenance, clocks, combined allocation and paired statistical replay on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from ..alternative_descent.verify import accounting, close, read, require, sha
from ..maze_transfer.stage import predictor, TEST
from .data import READER
from .report import N, SHARDS, report

HERE = Path(__file__).parent
EXP = HERE.parent
ROOT = HERE/'evidence'
JOBS = ROOT/'jobs'
TEST_SHA = 'a9339d06509c36912e9c9c600f3aa0a4952092360fdf57c70dacb38f3e62dd06'
MODELS = ['released', '9634616', '9634617']
SCORER = '4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585'


def allocation():
    current, combined, lines = {}, {}, []
    for line in (ROOT/'jobs.txt').read_text().splitlines():
        job, tag, duration, name, shard = line.split()
        require((tag, duration, name) == ('rank1','120','score') and job.isdecimal()
                and job not in current and int(shard) == len(current), 'submission ledger')
        current[job] = int(shard)
    require(len(current) == SHARDS, 'job count')
    local = accounting(ROOT/'allocation.psv', {j: 'evaluation' for j in current})
    for name in ('alternative_descent','maze_transfer','trajectory_reader','energy_transfer'):
        data = (EXP/name/'evidence'/'allocation.psv').read_text().splitlines()
        for row in data:
            job = row.split('|')[0]
            require(job not in combined, 'reused job ID')
            if name == 'energy_transfer':
                require(int(row.split('|')[7]) == 120, 'time cap')
            combined[job] = name
        lines.extend(data)
    # Check overlapping requests across studies, including work in queue.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'study.psv'
        path.write_text('\n'.join(lines)+'\n')
        total = accounting(path,combined)
    require(total['job_count']==69 and total['gpu_seconds']==71008+local['gpu_seconds'],
            'combined ledger changed')
    return current, local, total


def provenance():
    validation = read(ROOT/'validation.json')
    require(validation['seed']==11289073 and validation['candidate']['sha256']==TEST_SHA
            and validation['candidate']['rows']==N*SHARDS
            and validation['excludes_reader']==READER and validation['excludes_previous']==TEST
            and all(validation[k] for k in ('distinct_d4_walls','disjoint_official_walls',
                                            'disjoint_dev_walls')), 'test file')
    parent = EXP/'alternative_descent'
    base = read(parent/'evidence'/'manifest.json')['common']
    weights = [base['release']]
    for name, seed in zip(MODELS[1:],[17,53]):
        root = EXP/'maze_transfer'/'evidence'/'jobs'/name
        cfg, done = read(root/'config.json'), read(root/'done.json')
        require(cfg['curriculum']=='ordinary_prefix_v1' and cfg['seed']==done['seed']==seed
                and cfg['release']==base['release'] and done['steps']==8000, 'training fit')
        weights.append(done['ema_sha'])
    files = [HERE/'score.py',HERE/'rank.slurm',HERE/'LOCK.md',parent/'descent.py',parent/'backbone.py']
    code = {p.name:sha(p) for p in files}
    code['predict.py'] = hashlib.sha256(predictor()).hexdigest()
    return dict(models=MODELS, seeds=[0,17,53], ema_sha=weights, train_sha=base['train_source'],
                test_sha=TEST_SHA, code=code, scorer_sha=SCORER, batch=20, starts=5,
                draw=147181, work=168, native_parity=True)


def costs(jobs):
    expected = provenance()
    cpu, wall, setup = 0., 0., 0.
    core, selector, confidence = np.zeros(3), np.zeros((3,3)), np.zeros(3)
    for job, shard in jobs.items():
        path = JOBS/job
        info, env = read(path/'score.json'), read(path/'environment.json')
        require(info['job']==job and info['shard']==shard and info['first']==N*shard
                and info['rows']==N and 'GH200' in env['gpu'], 'shard provenance')
        for k, v in expected.items():
            require(info[k]==v, f'mismatch {job} {k}')
        for k, a in [('core_seconds', core), ('selector_seconds', selector),
                     ('confidence_seconds', confidence)]:
            v = np.asarray(info[k])
            require(v.shape==a.shape and np.isfinite(v).all() and (v>0).all(), 'timing')
            a += v
        wall += info['elapsed_seconds']
        cpu += info['grading_seconds']
        setup += info['warmup_seconds']
    scale = 1000/(N*SHARDS)
    require(wall >= core.sum()+selector.sum()+confidence.sum(), 'elapsed time accounting')
    return dict(model_order=MODELS, layouts=N*SHARDS, elapsed_seconds=wall, warmup_seconds=setup,
                grading_seconds=cpu, core_ms=(core*scale).tolist(),
                energy_ms=((core[:,None]+selector)*scale).tolist(),
                confidence_ms=((core+confidence)*scale).tolist(),
                notes='Synchronized GH200 time per maze. Rows generate. Columns select. '
                      'Core includes decoding. Each policy adds only its own choice costs.')


def replay(write=False):
    jobs, local, total = allocation()
    audit = dict(study=local, combined=total, timings=costs(jobs))
    result = report(JOBS)
    for name, obj in [('accounting',audit),('report',result)]:
        path = ROOT/(name+'.json')
        if write:
            path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        else:
            require(close(obj,read(path)),f'stale {name}')
    print(total, result['decision'])
    return result, audit


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    replay(p.parse_args().write)
