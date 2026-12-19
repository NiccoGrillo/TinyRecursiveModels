"""Audit the archived two-slot evaluation. Model files and raw boards are unnecessary."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np

from ..alternative_descent.verify import accounting, close, read, require, sha
from ..consequence_reader.report import TRM, REPAIR, READER
from .evaluate import LOCK, SINGLE, provenance, order, charges
from .inputs import verify_ids
from .report import ARMS, POOLS, SEEDS, WIDTH, WAVES, RESAMPLES, SEED, report

HERE = Path(__file__).parent
ROOT = HERE/'evidence'
PARENT = HERE.parent/'parked_trial'


def resources(ledger):
    local = accounting(ROOT/'allocation.psv',{j:'evaluation' for j in ledger})
    jobs, records = {}, []
    for k in ('alternative_descent','maze_transfer','trajectory_reader','energy_transfer','dual_retry'):
        for row in (HERE.parent/k/'evidence'/'allocation.psv').read_text().splitlines():
            j = row.split('|')[0]
            require(j not in jobs, 'duplicate job')
            if k=='dual_retry':
                require(int(row.split('|')[7])==120,'unexpected time limit')
            jobs[j]=k
            records.append(row)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'study.psv'
        path.write_text('\n'.join(records)+'\n')
        total = accounting(path,jobs)
    require(total['job_count']==74,'incomplete five-study ledger')
    return dict(study=local,combined=total)


def check(w):
    expected = order(w['wave'])
    require(w['parity'] and w['order']==expected, 'parity or timing order')
    require(list(w['timing'])==[x for x in expected if not x.endswith('/all')], 'timing keys')
    for pool in POOLS:
        q = w[pool]
        perm = np.asarray(q['perm'])
        require(np.array_equal(np.sort(perm),np.arange(WIDTH)), 'permutation')
        if pool=='plain':
            require(np.array_equal(perm,np.arange(WIDTH)), 'plain pools')
        for s in SEEDS:
            base = q['policies'][f'normal-{s}']
            for arm in ARMS:
                k = f'{arm}-{s}'
                p = q['policies'][k]
                work = np.asarray(p['work'])
                require(work.shape==(WIDTH,) and work.min()>=6 and work.max()<=126
                        and (((work-6)%4==0)|(work==8)).all(), 'work limits')
                require((work[perm].reshape(-1,64).sum(1)<=1024).all(),'overspent pool')
                require((work>=8).sum()==q['first'] and (work>=10).sum()==q['second']
                        and np.array_equal(np.flatnonzero(work>=18),q['ids']), 'purchase history')
                require(all(base[f]==p[f] for f in ('proposal','early','early_hit','late')),
                        'changed early actions')
                require(np.array_equal(np.minimum(base['work'],74),np.minimum(work,74)),
                        'different pre-intervention work')
                paid = np.flatnonzero(work>=74)
                a, b = p['late74'], base['late74']
                if len(paid):
                    require(a['prior']==b['prior'] and np.array_equal(a['ids'],paid),
                            'wrong history')
                    require(np.all(work[paid][np.asarray(a['retired'],bool)]==74), 'retirement')
                else:
                    require(a is None,'unfunded record')
                if s==101:
                    t = w['timing'][pool+'/'+k]
                    c = dict(t['charges'])
                    memory = c.pop('saved_state_bytes')
                    expected_memory = (arm=='saved' and len(q['ids'])>0) or (arm=='delayed' and (work>=66).any())
                    require((memory>0)==expected_memory,'snapshot')
                    require(c==charges(work,'live-101') and c['steps']>=work.sum(), 'charges')
                    require(t['extra_bytes']>0 and t['seconds']>0,'standalone costs')
            saved = q['policies'][f'saved-{s}']['late74']
            repeat = q['policies'][f'repeat-{s}']['late74']
            if saved:
                require(saved['edit']==repeat['edit'], 'different inputs across states')


def load():
    verify_ids()
    files, waves, hashes = {}, [], {}
    expected = provenance()
    for line in (ROOT/'jobs.txt').read_text().splitlines():
        j, tag, duration, name, shard = line.split()
        require(j.isdecimal() and j not in files and [tag,duration,name]==['dual1','120','evaluate']
                and int(shard)==len(files), 'invalid ledger')
        i = int(shard)
        path = ROOT/'jobs'/j/'evaluate.json.gz'
        files[j], hashes[j] = i, sha(path)
        v = json.loads(gzip.decompress(path.read_bytes()))
        require(v['base_revision']==LOCK and v['job']==j and v['mode']==i and v['sources']==expected,
                'wrong sources')
        require(v['matched_old'] and 'GH200' in v['device']
                and v['data_sha']=='aa7538c424e234e4cc6385c07b42db3e3bf432c84d4281926133839e34aa2bfd'
                and v['checkpoint']=='20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf'
                and v['config']=='811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777',
                'wrong weights or hardware')
        require(len(v['waves'])==16 and set(v['checks'])==set(POOLS), 'job coverage')
        for pool in POOLS:
            require(all(v['checks'][pool][k]>0 for k in ('delayed','saved','padded_steps')),
                    'incomplete snapshot comparison')
        require(v['warmup']==[f'{k}-{s}' for k in ARMS for s in SEEDS][i::5], 'warmup modes')
        for w in v['waves']:
            require(w['wave']==len(waves),'incorrect wave')
            check(w)
            waves.append(w)
    require(len(files)==5 and len(waves)==WAVES, 'incomplete evaluation')
    return waves,hashes,resources(files)


def clocks(waves):
    base = 'plain/normal-101'
    reference = np.array([w['timing'][base]['seconds'] for w in waves])
    draws = np.random.default_rng(SEED).integers(0,WAVES,(RESAMPLES,WAVES))
    timing = {}
    for pool in POOLS:
        for policy in SINGLE:
            k = pool+'/'+policy
            rows = [w['timing'][k] for w in waves]
            sec = np.array([v['seconds'] for v in rows])
            delta = 1000*(sec-reference)
            total = {q:sum(row['charges'][q] for row in rows) for q in rows[0]['charges']}
            macs = total['steps']*TRM+total['padded_prior']*REPAIR+total['padded_correction']*READER
            active = sum(sum(w[pool]['policies'][policy]['work']) for w in waves)
            timing[k] = dict(seconds_per_wave=float(sec.mean()), delta_ms=float(delta.mean()),
                             delta_ci_ms=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                             active=active, padded=total['steps'], gmacs=macs/(WAVES*WIDTH*1.e9),
                             max_extra_bytes=max(row['extra_bytes'] for row in rows),
                             max_snapshot_bytes=max(row['charges']['saved_state_bytes'] for row in rows))
    return timing


def examples(waves, pool='plain'):
    # First instances where the path from release to the final result is visible.
    out = {}
    for w in waves:
        policies = w[pool]['policies']
        arms = [policies[k+'-101'] for k in ('saved','normal','delayed','repeat')]
        v = arms[0]['late74']
        for j,i in enumerate(v['ids'] if v else []):
            if v['prior'][j]:
                continue
            def entry(p):
                a = p['late74']
                return dict(exact=a['exact'][j],post=a['post'][j],retired=a['retired'][j],
                            final=p['correct'][i],work=p['work'][i])
            a,b,c,d = [entry(p) for p in arms]
            for label, good, bad in [('gain',a,b),('loss',b,a)]:
                if label in out or not (any(good['exact']) and good['post'] and good['final']):
                    continue
                if any(bad['exact']) or bad['post'] or bad['final']:
                    continue
                out[label] = dict(row=w['wave']*WIDTH+i,saved=a,normal=b,delayed=c,repeat=d)
    return out


def replay(write=False):
    waves, hashes, usage = load()
    obj = report(waves)
    obj.update(hashes=hashes,resources=usage,timing=clocks(waves),examples=examples(waves))
    file = ROOT/'report.json'
    if write:
        file.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    else:
        require(close(obj,read(file)), 'stale analysis')
    print(obj['gates'],usage, {k:round(v['percent'],4) for k,v in obj['summary'].items()})
    return obj


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    replay(p.parse_args().write)
