"""Synthetic audit fixtures. No Torch import, data files or scheduler calls."""
from datetime import datetime, timedelta
import json

import pytest

from . import history as h


def write(path, data):
    path.write_text(json.dumps(data))


def records(mode):
    prev = 0
    for i,step in enumerate([1,10,*range(100,6001,100)]):
        # The three short initial records need weights 1, 9 and 90.
        yield dict(step=step,rounds=step-prev,seconds=i+1,peak_bytes=1000,
                   exact=(6 if i else 3)/12,available=9/12,unanimous_exact=2/12,
                   rescue=0 if mode=='rank' else 1/12,loss=.2,tokens=.95,grad=1.1)
        prev = step


def slurm(j, seconds=100, offset=0, failed=False):
    base = datetime(2026,1,1) + timedelta(seconds=offset)
    a, b = base.isoformat(),(base+timedelta(seconds=seconds)).isoformat()
    status = 'FAILED|1:0' if failed else 'COMPLETED|0:0'
    return f'{j}|{status}|{seconds}|{a}|{a}|{b}|120|cpu=4,gres/gpu=1'


@pytest.fixture
def study(tmp_path):
    jobs, cost = [], []
    def add(command, args, seed):
        j = str(len(jobs)+1)
        jobs.append(f'{j} package 120 {command} {args}')
        cost.append(slurm(j,offset=100*len(jobs)))
        path = tmp_path/'jobs'/j
        path.mkdir(parents=True)
        write(path/'environment.json',dict(gpu='NVIDIA GH200 120GB',seed=seed))
        return path

    caches = {}
    for teacher,(seed,model) in h.TEACHERS.items():
        p = add('capture',teacher,seed)
        caches[p.name] = p.name*64
        stats = dict(clean=[.9]*8,other=[.2]*8,all_exact=[.1]*8,any_exact=[1.]*8,
                     nonconstant_pools=920)
        write(p/'trace.json',dict(job=p.name,solver=teacher,seed_trace=seed,ema_sha=model,
              cache_sha=caches[p.name],train_sha=h.TRAIN,clock=h.CLOCK,stats=stats,
              shape=[1000,24,8,900,6],peak_bytes=1000,seconds=33))
    p = add('audit_reader','1 2',199)
    reader = dict(parameters=14,loss=2.,first_message_grad=.01,min_parameter_grad=.004,
                  permutation_relative_l2=.001,early_change_final_rms=.1,
                  detached_inputs=True,causal=True,endpoint_only=True,blind=True)
    ranker = dict(parameters=12,min_grad_norm=.3,loss_correct_wrong_mixed=[2.,3.,1.],
                  score_permutation_max=0.,error_permutation_max=0.)
    timing = dict(seconds_for_ten=.4,peak_bytes=2500,stats=[.33]*6,grad=2.)
    write(p/'audit.json',dict(reader=reader,ranker=ranker,trace_jobs=['1','2'],
         all_none_mixed=[500,1000,4500],correct_counts=[1000,4500]+[0]*8+[500],
         timing={mode:timing for mode in h.MODES}))
    for seed in h.SEEDS:
        for mode in h.MODES:
            p = add('train_reader',f'{mode} {seed} 1 2',seed)
            write(p/'config.json',dict(job=p.name,mode=mode,seed=seed,train_sha=h.TRAIN,
                steps=6000,batch=12,lr=.0004,warmup=250,ema=.99,parameters=12 if mode=='rank' else 14,
                cache=caches))
            write(p/'done.json',dict(steps=6000,seconds=70,schedule_sha=str(seed)*32,
                                     ema_sha=f'{int(p.name):064x}'))
            (p/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records(mode)))
    for cmd in ('test_trace','score_reader'):
        for seed in (71317,151931):
            p = add(cmd,str(seed),seed)
            write(p/('test.json' if cmd=='test_trace' else 'score.json'),{})
    (tmp_path/'jobs.txt').write_text('\n'.join(jobs)+'\n')
    (tmp_path/'allocation.psv').write_text('\n'.join(cost)+'\n')
    return tmp_path


def test_replay_and_weighted_windows(study):
    d = h.history(study)
    assert len(d['fits'])==8 and d['schedules']=={'31':'31'*32,'79':'79'*32}
    first = d['fits']['4']['first']
    assert first['counts']['exact']==3+99*6 and first['puzzles']==1200
    assert d['fits']['11']['last']['exact']==.5
    assert d['accounting']['gpu_seconds']==1500
    assert d['accounting']['by_stage']['train_reader']==800
    assert h.history(study,training_only=True)['accounting']['gpu_seconds']==1100


def test_incomplete_allocation_and_early_report(study):
    (study/'allocation.psv').rename(study/'pending.psv')
    assert h.history(study,training_only=True)['accounting'] is None
    with pytest.raises(FileNotFoundError):
        h.history(study)


def test_failed_job_preserved(study):
    with (study/'jobs.txt').open('a') as f:
        print('16 old 120 train_reader blind 79 1 2',file=f)
    with (study/'allocation.psv').open('a') as f:
        print(slurm(16,23,199,True),file=f)
    cost = h.history(study)['accounting']
    assert cost['gpu_seconds']==1523 and cost['failed_gpu_seconds']==23
    assert cost['failed']['16']['state']=='FAILED' and cost['max_outstanding']==2


@pytest.mark.parametrize('bad,reason', [
    (lambda x: x.replace('gres/gpu=1','gres/gpu=2'),'one GPU'),
    (lambda x: x.replace('|120|','|180|'),'reservation mismatch'),
    (lambda x: x.replace('|100|','|85|'),'elapsed time mismatch'),
    (lambda x: x.replace('COMPLETED','RUNNING'),'RUNNING'),
    (lambda x: '\n'.join(slurm(i) for i in range(1,16)), 'more than five'),
    (lambda x: x.split('\n',1)[1], 'incomplete Slurm'),
    (lambda x: x+slurm(2), 'unmatched allocation')])
def test_bad_ledger(study,bad,reason):
    p = study/'allocation.psv'
    p.write_text(bad(p.read_text()))
    with pytest.raises(ValueError,match=reason):
        h.history(study)


@pytest.mark.parametrize('name,key,value,reason', [
    ('4/done.json','schedule_sha','c'*64,'different schedules'),
    ('6/config.json','seed',32,'training configuration'),
    ('6/config.json','cache',{},'training configuration'),
    ('8/config.json','parameters',15,'training configuration'),
    ('8/environment.json','gpu','different','hardware mismatch'),
    ('3/audit.json','correct_counts',[0]*11,'histogram'),
    ('2/trace.json','clock',[1],'capture layout')])
def test_bad_provenance(study,name,key,value,reason):
    p = study/'jobs'/name
    write(p,{**h.read(p),key:value})
    with pytest.raises(ValueError,match=reason):
        h.history(study)


@pytest.mark.parametrize('key,value,reason', [
    ('grad',float('nan'),'bad training metric'),('rounds',5,'log gap'),
    ('exact',.499,'invalid exact fraction'),('rescue',.1,'ranker rescue'),
    ('tokens',.2,'token rate'),('available',.25,'pool/solve inconsistency')])
def test_impossible_metrics(key,value,reason):
    rows = list(records('rank'))
    rows[-1][key] = value
    with pytest.raises(ValueError,match=reason):
        h.validate_rows(rows,'rank')


def test_mismatched_pool_despite_matching_hash(study):
    path = study/'jobs/6/train.jsonl'
    rows = list(records('last'))
    rows[-1]['available'] = .7
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='different nine-attempt pools'):
        h.history(study)
