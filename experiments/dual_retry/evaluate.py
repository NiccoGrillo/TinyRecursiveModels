"""Evaluate the frozen two-slot policies on Isambard. See LOCK.md."""
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.decision_stability.model import sha256
from experiments.consequence_reader.common import args, init, read, B
from experiments.consequence_reader.evaluate import EXTRA, readers
from experiments.recurrent_repair.evaluate import timed
from experiments.parked_trial.evaluate import provenance as old_sources, results, charges
from experiments.parked_trial.policy import solve as old_solve
from .policy import solve, NAMES, TYPES

HERE = Path(__file__).parent
LOCK = 'acf92f81d283d62a2dc70fd39eb55436d1c208fe'
FILES = ('LOCK.md','__init__.py','policy.py','evaluate.py','inputs.py','cohort.json','ids.json.gz','run.slurm')
POOLS = ('plain','balanced')
SINGLE = tuple(k+'-101' for k in TYPES)


def provenance():
    return {**{'../parked_trial/'+k:v for k,v in old_sources().items()},
            **{k:sha256(HERE/k) for k in FILES}}


def data(a, base):
    meta = json.loads((HERE/'cohort.json').read_text())
    path = a.fresh/'dual.npz'
    assert meta['generator']==sha256(HERE/'inputs.py') and meta['files']['dual']==sha256(path)
    assert meta['ids']==sha256(HERE/'ids.json.gz') and meta['n']==81920
    with np.load(path,allow_pickle=False) as f:
        ids = f['ids'].tolist()
        assert ids==json.loads(gzip.decompress((HERE/'ids.json.gz').read_bytes()))['dual']
        assert set(ids).isdisjoint(base['train_ids'].tolist()+base['cal_ids'].tolist())
        x,y = f['x'],f['y']
    assert x.shape==y.shape==(81920,81) and np.all((x==1)|(x==y))
    return x,y


def match(shared, name, single, other=None):
    """Match both shared vs standalone and normal vs the previous live policy."""
    i = NAMES.index(name)
    for k in ('ids','first','second','perm'):
        assert np.array_equal(shared[k],single[k]),(name,k)
    for k in ('raw','prior'):
        assert torch.equal(shared[k],single[k]),(name,k)
    for k in shared['obs']:
        assert torch.equal(shared['obs'][k],single['obs'][k])
    for k in ('trial','val','cand','post','best'):
        assert torch.equal(shared[k][i],single[k][0]),(name,k)
    for k in ('work','grid'):
        assert np.array_equal(shared[k][i],single[k][0]),(name,k)
    for k in (('visits',) if other else ('visits','visits74')):
        a, b = shared[k].get(name), single[k].get(other or name)
        assert (a is None)==(b is None)
        if a is not None:
            for field,value in a.items():
                if field=='ids':
                    assert np.array_equal(value,b[field])
                else:
                    assert torch.equal(value,b[field]),(name,k,field)


def order(j):
    keys = [pool+'/'+key for pool in POOLS for key in ('all',*SINGLE)]
    return np.random.default_rng(746610+j).permutation(keys).tolist()


def one(model,nets,trained,x,y,j):
    runs, timing = {}, {}
    sequence = order(j)
    for label in sequence:
        pool,k = label.split('/')
        names = NAMES if k=='all' else (k,)
        torch.cuda.synchronize()
        # Previously completed runs retain outputs only for the parity checks.
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        q,sec = timed(solve,model,x,nets,trained,names,j,pool=='balanced')
        peak = torch.cuda.max_memory_allocated()
        runs[label] = q
        if k!='all':
            c = q['charges']
            assert {a:b for a,b in c.items() if a!='saved_state_bytes'}==charges(q['work'][0],'live-101')
            timing[label] = dict(seconds=sec,charges=c,extra_bytes=peak-baseline,peak=peak)
    for pool in POOLS:
        q = runs[pool+'/all']
        for k in SINGLE:
            match(q,k,runs[pool+'/'+k])
    # Targets are consulted only here, after prediction, allocation and timing.
    record = dict(wave=j, order=sequence, timing=timing, parity=True)
    for pool in POOLS:
        q = runs[pool+'/all']
        r = results(q,y,NAMES)
        later = results(dict(q,visits=q['visits74']),y,NAMES)['policies']
        for name in NAMES:
            r['policies'][name]['late74'] = later[name]['late']
        record[pool] = r
    return record


@torch.inference_mode()
def main():
    a = args()
    assert a.out.name==os.environ['SLURM_JOB_ID'] and 'GH200' in torch.cuda.get_device_name()
    begin = perf_counter()
    model,nets,base,meta = init(a,EXTRA)
    trained = readers(Path(os.environ['PH_FITS']), nets)
    cal,_ = read(a,'cal',base)
    warm = cal[a.mode*B:(a.mode+1)*B]
    checks = {}
    for pool in POOLS:
        balanced = pool=='balanced'
        q = solve(model,warm,nets,trained,NAMES,0,balanced,verify=True)
        checks[pool] = q['verified']
        assert all(v>0 for v in q['verified'].values())
        for key in NAMES[a.mode::5]:
            match(q,key,solve(model,warm,nets,trained,(key,),0,balanced))
        if not balanced:
            match(q,'normal-101',old_solve(model,warm,nets,trained,('live-101',),0),'live-101')
    del q
    print('verified warmup',checks,round(perf_counter()-begin,1),flush=True)
    x,y = data(a,base)
    meta.update(sources=provenance(),base_revision=LOCK,job=a.out.name,
                warmup=list(NAMES[a.mode::5]),matched_old=True,checks=checks,
                waves=[],cuda=torch.version.cuda,numpy=np.__version__,data_sha=sha256(a.data))
    for j in range(16*a.mode,16*(a.mode+1)):
        sl = slice(j*B,(j+1)*B)
        meta['waves'].append(one(model,nets,trained,x[sl],y[sl],j))
        print('verified wave',j,round(perf_counter()-begin,1),flush=True)
    meta.update(seconds=perf_counter()-begin)
    target = a.out/'evaluate.json.gz'
    target.write_bytes(gzip.compress(json.dumps(meta,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    print('verified',sha256(target),flush=True)


if __name__ == '__main__':
    main()
