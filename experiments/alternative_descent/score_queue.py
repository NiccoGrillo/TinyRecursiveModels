"""Submit the predeclared Maze evaluation after all fits are complete.

Run from the private source folder on the Isambard login node. A ledger
supports restart without duplicating requests. No model executes here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(os.environ.get("ROOT", ".")).resolve()
SRC = Path(__file__).resolve().parent
LIMIT = 5
ROLES = (('serial',17),('opposed',17),('width',17),('opposed',53),('width',53))
TEST = '5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True, timeout=100).strip()


def active():
    return [s for s in command("squeue","--me","--all","-r","-h","-o","%i").splitlines() if s]


def matrix(recovery, first):
    tasks = [('released','full')]
    for group in (recovery, first):
        tasks.extend((m,'full') for m in group)
        tasks.extend((m,mode) for mode in ('self','remove_a','remove_b','displace')
                     for m in (group[1],group[3]))
    return tasks


def verify(slate, recipe):
    meta = json.loads((SRC/('recovery.json' if recipe else 'manifest.json')).read_text())
    assert list(meta['fits']) == slate
    clock = {}
    for model,(arm,seed) in zip(slate,ROLES):
        path = ROOT/'jobs'/model
        done = json.loads((path/'done.json').read_text())
        cfg = json.loads((path/'config.json').read_text())
        assert (cfg['arm'],cfg['seed'],cfg.get('curriculum')) == (arm,seed,recipe)
        assert cfg['code'] == meta['common']['code']
        assert cfg['code']['descent.py'] == digest(SRC/'descent.py')
        assert cfg['code']['backbone.py'] == digest(SRC/'backbone.py')
        assert done['steps'] == cfg['steps'] == 8000
        assert done['ema_sha'] == digest(path/'ema_8000.pt')
        assert done['schedule_sha'] == clock.setdefault(seed,done['schedule_sha'])
    return clock


def check_finished(jobs, busy):
    for job,model,mode in jobs:
        path = ROOT/'jobs'/job
        if job in busy:
            continue
        if not (path/'predict.json').is_file():
            raise RuntimeError(f"Unfinished evaluation {job} {model} {mode}, check Slurm log")
        row = json.loads((path/'predict.json').read_text())
        assert (row['job'],row['model'],row['mode']) == (job,model,mode)
        assert row['outcomes_sha'] == digest(path/'outcomes.npz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-fits', action='store_true')
    parser.add_argument('--stop-after', type=int, default=27)
    args = parser.parse_args()
    recovery = list(json.loads((SRC/'recovery.json').read_text())['fits'])
    first = list(json.loads((SRC/'manifest.json').read_text())['fits'])
    if len(recovery) != 5 or len(first) != 5 or len(set(first+recovery)) != 10:
        raise ValueError('need ten independent fit jobs')
    if verify(recovery,'original_targets_v1') != verify(first,None):
        raise ValueError('schedules differ across recipes')
    if args.check_fits:
        print('Training provenance verified')
        return
    assert digest(ROOT/'data'/'maze'/'test.csv') == TEST
    assert os.environ.get('DEST') == str(SRC)
    os.umask(0o077)
    tasks = matrix(recovery,first)[:args.stop_after]
    ledger = SRC/'jobs.tsv'
    submitted = [tuple(s.split()) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    assert [(m,t) for j,m,t in submitted] == tasks[:len(submitted)]
    tracked = {j for j,m,t in submitted}
    while True:
        busy = active()
        check_finished(submitted,busy)
        if len(submitted)==len(tasks):
            if tracked.isdisjoint(busy):
                print("All requested evaluations complete",flush=True)
                break
        elif len(busy) < LIMIT:
            model,mode = tasks[len(submitted)]
            job = command("sbatch","--parsable","--time=90","--mem=56G","--job-name=ph-ebr-predict",
                          f"--chdir={SRC}",f"--output={ROOT}/jobs/%j.log",str(SRC/'run.slurm'),
                          "predict",model,mode).split(';')[0]
            assert job.isdecimal()
            with ledger.open('a') as f:
                print(job,model,mode,sep='\t',file=f,flush=True)
                os.fsync(f.fileno())
            print(job,model,mode,flush=True)
            submitted.append((job,model,mode))
            tracked.add(job)
            time.sleep(2)
            continue
        time.sleep(45)


if __name__ == '__main__':
    main()
