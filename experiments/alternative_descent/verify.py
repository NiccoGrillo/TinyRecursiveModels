"""Check the evidence without any solver, maze or GPU, then replay all scores."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .report import load_jobs, report
from .score_queue import matrix
from .training_history import history

HERE = Path(__file__).parent
ROOT = HERE/'evidence'
JOBS = ROOT/'jobs'
TEST = '5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def accounting(path, matches):
    rows, events = {}, []
    for line in path.read_text().splitlines():
        jid, state, exitcode, seconds, submit, start, end, minutes, resources = line.split('|')
        require(jid in matches and jid not in rows, f'unexpected job {jid}')
        require('gres/gpu=1' in resources.split(',') and int(minutes)<=600, 'requested GPU limit')
        expected = ('FAILED','1:0') if jid == '9630832' else ('COMPLETED','0:0')
        require((state,exitcode) == expected, f'{jid} has status {state} {exitcode}')
        begin, launched, finish = (datetime.fromisoformat(t) for t in (submit,start,end))
        require(begin <= launched < finish, f'{jid} times unordered')
        require(abs((finish-launched).total_seconds()-int(seconds))<=2, 'elapsed seconds mismatch')
        events += [(begin,1), (finish,-1)]
        rows[jid] = int(seconds)
    require(set(rows)==set(matches), 'ledger incomplete')
    peak = live = 0
    for _, sign in sorted(events):
        live += sign
        peak = max(live,peak)
    require(peak<=5 and live==0,'request cap')
    groups = {name:sum(v for jid,v in rows.items() if matches[jid]==name)
              for name in sorted(set(matches.values()))}
    return dict(job_count=len(rows), gpu_seconds=sum(rows.values()), by_stage=groups,
                max_outstanding=peak, longest_seconds=max(rows.values()))


def check_scores(fits, ledger):
    ids, by_policy = {}, []
    base = read(ROOT/'manifest.json')['common']
    for line in ledger.read_text().splitlines():
        jid, model, mode = line.split()
        require(jid not in ids, 'duplicate prediction job')
        by_policy.append((model,mode))
        j = JOBS/jid
        meta = read(j/'predict.json')
        require((meta['job'],meta['model'],meta['mode'])==(jid,model,mode),'job mismatch')
        for name in ('descent.py','backbone.py','predict.py'):
            require(meta['code'][name]==sha(HERE/name), f'changed source {name}')
        require(meta['test_sha']==TEST and meta['train_sha']==base['train_source']
                and meta['release_sha']==base['release'],'input provenance')
        require('GH200' in read(j/'environment.json')['gpu'], 'hardware')
        require(meta['outcomes_sha']==sha(j/'outcomes.npz'), 'altered outcomes')
        if model=='released':
            require(meta['arm']=='released' and meta['ema_sha']==base['release'], 'release')
        else:
            cfg = read(JOBS/model/'config.json')
            done = read(JOBS/model/'done.json')
            require(meta['recipe']==fits[model] and meta['fit_code']==cfg['code'],'recipe')
            require(all(meta[k]==done[k] for k in ('arm','seed','ema_sha','schedule_sha')), 'checkpoint')
        ids[jid] = 'scoring_' + meta['recipe']
    fresh = list(read(ROOT/'recovery.json')['fits'])
    initial = list(read(ROOT/'manifest.json')['fits'])
    require(by_policy==matrix(fresh,initial),'comparison matrix incomplete')
    return ids


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return bool(np.isclose(a,b,rtol=0,atol=1e-10))
    return a==b


def replay(write=False):
    fits = {jid:name for meta,name in [('manifest','d4'),('recovery','original')]
            for jid in read(ROOT/(meta+'.json'))['fits']}
    hist = history(root=JOBS)
    checks = read(ROOT/'checks.json')
    matches = {**{k:'checks' for k in checks},**fits,**check_scores(fits,ROOT/'jobs.tsv')}
    costs = accounting(ROOT/'allocation.psv', matches)
    require(costs['by_stage']['checks']==sum(j['gpu_seconds'] for j in checks.values()),'check costs')
    objects = {'accounting':costs,'history':hist}
    for recipe in ('original','d4'):
        jobs = load_jobs(JOBS,recipe)
        for v in jobs.values():
            require(not (v.data['exact'] & ~v.data['strict']).any(), 'exact must be a strict path')
        result = report(JOBS,recipe)
        require(not result['interventions']['missing'], 'intervention coverage')
        objects[recipe] = result
        print(recipe, {k: round(v['percent'],3) for k,v in result['primary']['arms'].items()})
    for name,obj in objects.items():
        path = ROOT/(name+'.json')
        if write:
            path.write_text(json.dumps(obj,indent=None if name=='history' else 2,allow_nan=False)+'\n')
        else:
            require(close(obj,read(path)), f'stale report {name}')
    print(costs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    replay(parser.parse_args().write)
