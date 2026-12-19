"""Replay the reader training and Slurm evidence without importing a model.

The first and last 100-update windows describe online training, not held-out
performance. Use --training-only before prediction jobs have finished.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re


EVIDENCE = Path(__file__).resolve().parent/'evidence'
TRAIN = '25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0'
TEACHERS = {
    '9632856': (36131, '1b563129de09000c2f79ccc5c52196e573db1bf86284c56ae4cb38710716682c'),
    'released': (89191, '812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde'),
}
CLOCK = [7,14,21,42,63,84,126,168]
MODES = ('rank','time','last','blind')
SEEDS = (31,79)
TRAINING = ('capture','audit_reader','train_reader')
PREDICTION = ('test_trace','score_reader')
STEPS, BATCH = 6000, 12
FREQ = ('exact','available','unanimous_exact','rescue')
METRICS = (*FREQ,'loss','grad','tokens')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(value):
    return isinstance(value,str) and re.fullmatch('[a-f0-9]{64}', value)


def read(path):
    return json.loads(path.read_bytes())


def ledger(path):
    jobs = {}
    for line in path.read_text().splitlines():
        jid, package, minutes, command, *args = line.split()
        check(jid.isdecimal() and jid not in jobs, f'duplicate or invalid job {jid}')
        check(command in TRAINING+PREDICTION, f'unexpected command {command}')
        check(0 < int(minutes) <= (120 if command == 'capture' else 180), f'{jid} time limit')
        jobs[jid] = dict(package=package, minutes=int(minutes), command=command, args=args)
    return jobs


def accounting(path, jobs, training_only=False):
    """Charge elapsed time for every terminal attempt, including failures."""
    if training_only and not path.exists():
        return None
    ids = {j for j,v in jobs.items() if not training_only or v['command'] in TRAINING}
    costs, events, by_stage, failed = {}, [], {}, {}
    for line in path.read_text().splitlines():
        jid, state, exitcode, seconds, submit, start, end, minutes, resources = line.split('|')
        check(jid in jobs and jid not in costs, f'{jid} unmatched allocation')
        if jid not in ids:
            continue
        command, duration = jobs[jid]['command'], int(seconds)
        check(int(minutes)==jobs[jid]['minutes'], f'{jid} reservation mismatch')
        begin, finish = (datetime.fromisoformat(t) for t in (submit,end))
        check(begin <= finish and duration >= 0, f'{jid} invalid allocation times')
        events += [(begin,1), (finish,-1)]
        if state=='COMPLETED':
            check(exitcode=='0:0', f'{jid} inconsistent exit status')
        else:
            check(state.split()[0] in ('FAILED','TIMEOUT','NODE_FAIL','PREEMPTED','OUT_OF_MEMORY',
                                       'BOOT_FAIL','CANCELLED','DEADLINE','REVOKED'), f'{jid} {state}')
            failed[jid] = dict(command=command,state=state,exit_code=exitcode,gpu_seconds=duration)
        if start in ('Unknown','None',''):
            check(jid in failed and duration==0, f'{jid} unstarted job consumed time')
        else:
            launched = datetime.fromisoformat(start)
            check(begin <= launched <= finish and abs((finish-launched).total_seconds()-duration) <= 2,
                  f'{jid} elapsed time mismatch')
            check([v for v in resources.split(',') if v.startswith('gres/gpu=')] == ['gres/gpu=1'],
                  f'{jid} expected one GPU')
        costs[jid] = duration
        by_stage[command] = by_stage.get(command,0) + duration
    check(costs.keys()==ids, 'incomplete Slurm ledger')
    peak = live = 0
    for _, sign in sorted(events):  # endpoints shared by two jobs do not overlap
        live += sign
        peak = max(live,peak)
    check(peak<=5 and live==0,'more than five outstanding requests')
    return dict(job_count=len(costs), gpu_seconds=sum(costs.values()), by_stage=by_stage,
                max_outstanding=peak, longest_seconds=max(costs.values()), elapsed=costs,
                failed=failed, failed_gpu_seconds=sum(costs[j] for j in failed))


def capture(path, args, seed):
    m = read(path/'trace.json')
    solver, = args
    check(solver in TEACHERS and (seed,m['ema_sha'])==TEACHERS[solver], f'{path.name} teacher')
    check((m['job'],m['solver'],m['seed_trace'])==(path.name,solver,seed)
          and m['train_sha']==TRAIN and sha(m['cache_sha']), f'{path.name} capture metadata')
    check(m['shape']==[1000,24,8,900,6] and m['clock']==CLOCK, 'capture layout')
    check(0<m['seconds']<math.inf and m['peak_bytes']>0, 'capture cost')
    s = m['stats']
    check(0<=s['nonconstant_pools']<=1000, 'capture diversity')
    for key in ('clean','other','all_exact','any_exact'):
        check(len(s[key])==8 and all(0<=v<=1 for v in s[key]), 'capture rate')
    for low, high, clean, other in zip(s['all_exact'],s['any_exact'],s['clean'],s['other']):
        check(low-1e-6 <= min(clean,other) <= max(clean,other) <= high+1e-6, 'capture bounds')
    return {k:m[k] for k in ('solver','seed_trace','ema_sha','cache_sha','seconds','peak_bytes','stats')}


def audit(path, args, seed):
    m = read(path/'audit.json')
    check(seed==199 and m['trace_jobs']==args, f'{path.name} audit metadata')
    counts = m['correct_counts']
    check(len(counts)==11 and all(type(n) is int and n>=0 for n in counts)
          and sum(counts)==500*BATCH, 'invalid histogram')
    split = [counts[-1],counts[0],sum(counts[1:-1])]
    check(m['all_none_mixed']==split and min(split)>0, 'degenerate supervision')
    r, v = m['reader'], m['ranker']
    check(all(r[k] is True for k in ('detached_inputs','causal','endpoint_only','blind')),
          'reader isolation')
    check(0<=r['permutation_relative_l2']<.02 and len(v['loss_correct_wrong_mixed'])==3,
          'preflight permutation or loss')
    check(all(0<x<math.inf for x in (r['first_message_grad'],r['min_parameter_grad'],
        r['early_change_final_rms'],v['min_grad_norm'],r['parameters'],v['parameters'])),
        'missing reader or verifier gradients')
    check(all(0<=x<math.inf for x in [r['loss'],*v['loss_correct_wrong_mixed'],
        v['score_permutation_max'],v['error_permutation_max']]), 'nonfinite audit')
    for mode in MODES:
        timing = m['timing'][mode]
        check(all(0<timing[k]<math.inf for k in ('grad','seconds_for_ten','peak_bytes'))
              and all(math.isfinite(x) for x in timing['stats']), 'invalid audit timing or metric')
    return {k:v for k,v in m.items() if k!='code'}


def validate_rows(rows, mode):
    steps = (1,10,*range(100,STEPS+1,100))
    check(len(rows)==len(steps),'missing training records')
    prev = seconds = peak = 0
    for r, k in zip(rows,steps):
        check((r['step'],r['rounds'])==(k,k-prev), f'log gap at {k}')
        check(seconds<r['seconds']<math.inf and 0<r['peak_bytes']>=peak, f'clock or peak at {k}')
        check(all(0<=r[name]<math.inf for name in METRICS), f'bad training metric at {k}')
        n = r['rounds']*BATCH
        counts = [round(n*r[name]) for name in FREQ]
        for name,c in zip(FREQ,counts):
            check(0<=c<=n and abs(n*r[name]-c)<.005, f'invalid {name} fraction at {k}')
        exact, available, unanimous, rescue = counts
        check(unanimous<=available and 0<=exact-rescue<=available and rescue<=n-available,
              f'pool/solve inconsistency at {k}')
        check(exact/n-1e-6<=r['tokens']<=min(1.,1.-(n-exact)/(n*900)+1e-6), f'token rate at {k}')
        if mode=='rank':
            check(rescue==0 and exact>=unanimous, f'impossible ranker rescue or miss at {k}')
        prev,seconds,peak = k,r['seconds'],r['peak_bytes']


def window(rows):
    rounds = sum(r['rounds'] for r in rows)
    n = rounds*BATCH
    rates = {k:sum(round(r[k]*BATCH*r['rounds']) for r in rows) for k in FREQ}
    means = {k:sum(r[k]*r['rounds'] for r in rows)/rounds for k in ('grad','loss','tokens')}
    return dict(first_step=rows[0]['step']-rows[0]['rounds']+1,last_step=rows[-1]['step'],
                puzzles=n,counts=rates,**{k:c/n for k,c in rates.items()},**means)


def fit(path, args, seed, captures, parameters):
    mode, raw_seed, serial, release = args
    check(mode in MODES and seed==int(raw_seed) and seed in SEEDS, 'incorrect learner or seed')
    cfg, done = read(path/'config.json'), read(path/'done.json')
    expected = dict(job=path.name,mode=mode,seed=seed,train_sha=TRAIN,steps=STEPS,batch=BATCH,
                    lr=.0004,warmup=250,ema=.99,parameters=parameters[mode],
                    cache={j:captures[j]['cache_sha'] for j in (serial,release)})
    check(all(cfg[k]==v for k,v in expected.items()),f'{path.name} training configuration')
    check(done['steps']==STEPS and sha(done['ema_sha']) and sha(done['schedule_sha']),
          f'{path.name} missing final checkpoint')
    raw = (path/'train.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    validate_rows(rows,mode)
    check(rows[-1]['seconds']<=done['seconds']<=10800, 'incorrect fit duration')
    summary = dict(**done,mode=mode,seed=seed,parameters=parameters[mode],
                   log_sha=hashlib.sha256(raw).hexdigest(),peak_bytes=rows[-1]['peak_bytes'],
                   first=window(rows[:3]),last=window(rows[-1:]),overall=window(rows))
    return summary, [(r['step'],round(r['available']*r['rounds']*BATCH),
                      round(r['unanimous_exact']*r['rounds']*BATCH)) for r in rows]


def history(root=EVIDENCE, training_only=False):
    root = Path(root)
    jobs = ledger(root/'jobs.txt')
    cost = accounting(root/'allocation.psv',jobs,training_only)
    failed = cost['failed'] if cost else {}
    groups = {c:[j for j,v in jobs.items() if j not in failed and v['command']==c]
              for c in TRAINING+PREDICTION}
    check([len(groups[c]) for c in TRAINING]==[2,1,8], 'need two captures, one audit and eight fits')
    if not training_only:
        check([len(groups[c]) for c in PREDICTION]==[2,2], 'incomplete prediction jobs')
    environments = {}
    for jid,job in jobs.items():
        cmd = job['command']
        if jid in failed or (training_only and cmd in PREDICTION):
            continue
        path = root/'jobs'/jid
        env = read(path/'environment.json')
        check('GH200' in env['gpu'], f'{jid} hardware mismatch')
        environments[jid] = env
        if cmd in PREDICTION:
            check((path/('score.json' if cmd=='score_reader' else 'test.json')).is_file(),
                  f'{jid} missing prediction metadata')

    def args(j):
        return root/'jobs'/j,jobs[j]['args'],environments[j]['seed']

    captures = {j:capture(*args(j)) for j in groups['capture']}
    traces = {c['solver']:j for j,c in captures.items()}
    check(traces.keys()==TEACHERS.keys(), 'incomplete frozen pair')
    ordered = [traces[j] for j in TEACHERS]
    audit_id, = groups['audit_reader']
    check(jobs[audit_id]['args']==ordered,'audit trace IDs')
    preflight = audit(*args(audit_id))
    params = {m:preflight['ranker' if m=='rank' else 'reader']['parameters'] for m in MODES}
    fits, schedules, pools, seen = {}, {}, {}, set()
    for jid in groups['train_reader']:
        check(jobs[jid]['args'][2:]==ordered, 'fit trace IDs')
        f, rates = fit(*args(jid),captures,params)
        mode, seed = f['mode'], str(f['seed'])
        check((mode,seed) not in seen,'duplicate mode and seed')
        seen.add((mode,seed))
        check(schedules.setdefault(seed,f['schedule_sha'])==f['schedule_sha'], 'different schedules')
        if mode!='rank':
            check(pools.setdefault(seed,rates)==rates, 'different nine-attempt pools')
        fits[jid] = f
    check(len(set(schedules.values()))==2,'identical schedules across seeds')
    check(len({f['ema_sha'] for f in fits.values()})==8,'repeated final checkpoint')
    if cost:
        for j,m in {**captures,**fits}.items():
            check(m['seconds']<=cost['elapsed'][j]+2, f'{j} training time exceeds Slurm time')
    return dict(training_only=training_only, accounting=cost, captures=captures, audits={audit_id:preflight},
                fits=fits, schedules=schedules, clock=CLOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=EVIDENCE)
    parser.add_argument('--training-only',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    opt = parser.parse_args()
    result = history(opt.root,opt.training_only)
    opt.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['accounting'] or 'Allocation unavailable, training evidence only')
    for jid, f in result['fits'].items():
        print(jid,f['mode'],f['seed'],f['first']['exact'],f['last']['exact'])
