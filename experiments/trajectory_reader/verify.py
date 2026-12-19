"""Verify all three adjacent ledgers, fixed inference and the learned reader reports."""
import argparse
import json
from pathlib import Path
import numpy as np

from ..alternative_descent.verify import close, read, require, sha
from .history import history, ledger, EVIDENCE, TEACHERS, TRAIN, CLOCK, PREDICTION
from .report import DRAWS, N, RIVALS, report
from .diagnostics import diagnostic

HERE = EVIDENCE.parent
TEST = 'a0752c55c81bc4f180d8e0952f85659e67d54c9265292872cc3919ff5ddd4e76'
SCORER = '4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585'


def package(prediction=False):
    base = HERE.parent/'alternative_descent'
    scripts = ['capture.py','reader.py','ranker.py','audit_reader.py','train_reader.py','DATA.md','reader.slurm']
    if prediction:
        scripts += ['test_trace.py','score_reader.py']
    return {**{k:sha(base/k) for k in ('predict.py','backbone.py','descent.py')},
            **{k:sha(HERE/k) for k in scripts}}


def combined():
    used,events = {},[]
    for name in ('alternative_descent','maze_transfer','trajectory_reader'):
        rows = (HERE.parent/name/'evidence/allocation.psv').read_text().splitlines()
        for row in rows:
            j, _, _, seconds, submit, _, end, minutes, resources = row.split('|')
            require(j not in used and int(minutes)<=180 and 'gres/gpu=1' in resources.split(','),
                    'duplicate job or resource bounds')
            events += [(submit,1),(end,-1)]
            used[j] = int(seconds)
    peak = live = 0
    for _,delta in sorted(events):
        live += delta
        peak = max(peak,live)
    require(peak<=5 and live==0,'combined peak')
    return dict(job_count=len(used),peak=peak,gpu_seconds=sum(used.values()),longest_seconds=max(used.values()))


def provenance(hist,training_only=False,include_combined=True):
    code = package()
    test = read(EVIDENCE/'validation.json')
    require(test['candidate']['sha256']==TEST and test['candidate']['rows']==N and
            test['disjoint_dev_walls'] and test['distinct_d4_walls'] and test['disjoint_official_walls'] and
            test['excludes_previous']==read(HERE.parent/'maze_transfer/evidence/validation.json')['candidate']['sha256'],
            'test identity')
    meta_names = dict(capture='trace',audit_reader='audit',train_reader='config',
                      test_trace='test',score_reader='score')
    traces,results,times = {},{},{}
    fits = {j:{k:h[k] for k in ('seed','mode','schedule_sha','ema_sha')} for j,h in hist['fits'].items()}
    env = read(HERE.parent/'alternative_descent/evidence/jobs/9632856/environment.json')
    for j,item in ledger(EVIDENCE/'jobs.txt').items():
        if hist['accounting'] and j in hist['accounting']['failed']:
            continue
        cmd, args = item['command'],item['args']
        pred = cmd in PREDICTION
        if training_only and pred:
            continue
        p = EVIDENCE/'jobs'/j
        meta = read(p/(meta_names[cmd]+'.json'))
        require(meta['code']==(package(True) if pred else code),f'{j} package')
        actual = read(p/'environment.json')
        require(actual==dict(env,seed=actual['seed']),f'{j} environment')
        if not pred:
            continue
        draw = meta['draw']
        require(draw in DRAWS and (meta['job'],meta['rows'],meta['test_sha'],meta['train_sha']) ==
                (j,N,TEST,TRAIN) and actual['seed']==draw, f'{j} prediction inputs')
        if cmd=='test_trace':
            require(args==[str(draw)] and meta['clock']==CLOCK and meta['teacher_sha']==[h for _,h in TEACHERS.values()],
                    f'{j} solver')
            require(set(meta['hashes'])=={f'part_{i}.pt' for i in range(0,N,100)}, 'test chunks')
            traces[j] = draw
        if cmd=='score_reader':
            require(meta['fits']==fits and meta['scorer_sha']==SCORER and set(args[1:])==set(fits),
                    f'{j} trained policies')
            source = meta['test_job']
            require(source==args[0] and traces[source]==draw and
                    meta['test_meta_sha']==sha(EVIDENCE/'jobs'/source/'test.json'), 'test bank')
            results[j] = draw
            timing = meta['timing']
            require(timing['batch']==10 and timing['repeats']==4 and timing['warmup_rounds']==1, 'timing clock')
            points = timing['seconds_and_peak_bytes']
            require(set(points)==set(RIVALS)|{'time','release_energy5','serial_energy5'}, 'timed methods')
            for name,rows in points.items():
                values = np.asarray(rows)
                require(values.shape==(4,2) and (values>0).all() and np.isfinite(values).all(), 'timing')
                times.setdefault(name,[]).extend(rows)
    if training_only:
        return
    require(set(results.values())==set(traces.values())==set(DRAWS), 'missing prediction draws')
    costs = {}
    for name,rows in times.items():
        seconds,peak = np.asarray(rows).T
        costs[name]=dict(ms_per_maze=float(100*seconds.mean()),throughput=float(10/seconds.mean()),
                         batch=10,batches=len(rows),peak_bytes=int(peak.max()),
                         descents=168*(9 if name in ('time','last','blind') else 5 if name.endswith('5') else 10))
    return dict(combined=combined() if include_combined else None,methods=costs,
                note='Fully recomputed policies on the same training inputs, including retrieval and selection. '
                     'One warmup and four timed batches in each of two GH200 jobs. Peak includes resident models.')


def replay(write=False):
    h = history()
    result = {'history':h, 'cost':provenance(h), 'report':report(EVIDENCE/'jobs'),
              'diagnostics':diagnostic(EVIDENCE)}
    for name,content in result.items():
        path = EVIDENCE/(name+'.json')
        if write:
            path.write_text(json.dumps(content,indent=2,allow_nan=False)+'\n')
        else:
            require(close(content, read(path)), name+' stale')
    print(result['cost']['combined'])
    print('Exact percent', {a:round(v['percent'],3) for a,v in result['report']['primary']['arms'].items()})
    print(result['report']['decision'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    replay(p.parse_args().write)
