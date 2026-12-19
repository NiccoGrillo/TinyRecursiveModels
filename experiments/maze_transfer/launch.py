"""Submit the fixed transfer matrix in two phases. Use one controller only.

Run from ROOT/src, alongside code.json and packages2/{native2,plain2,eval2}.
The reuse ID refers to the previous study. No evaluation file at training time.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

REUSE = '9632856'
CARRY = '1b563129de09000c2f79ccc5c52196e573db1bf86284c56ae4cb38710716682c'
TEST = '610b37ff1b7b34a3f5111e378d1f866297f130778336a087784cb755a22e5c5c'
TRAIN = '25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0'
WEIGHTS = '812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde'
FITS = [('native2','serial','53'),('plain2','serial','17'),('plain2','serial','53')]


def check(value, why):
    if not value:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True, timeout=90).strip()


def ledger(path, tasks):
    rows = [line.split() for line in path.read_text().splitlines()] if path.exists() else []
    ids = [row[0] for row in rows]
    check(len(set(ids)) == len(ids) and all(j.isdecimal() for j in ids), 'Invalid job IDs')
    check([tuple(row[1:]) for row in rows] == tasks[:len(ids)], 'Unexpected job order')
    return ids


def verify_jobs(root, ids, code):
    check(len(ids) == len(FITS), 'Missing fits')
    clocks = {}
    for j, (folder, arm, seed) in zip([REUSE, *ids], [('native2','serial','17'), *FITS]):
        path = root/'jobs'/j
        cfg, done = read(path/'config.json'), read(path/'done.json')
        check(cfg['arm'] == done['arm'] == arm and cfg['seed'] == done['seed'] == int(seed), j)
        check(cfg['steps'] == done['steps'] == 8000 and cfg['code'] == code[folder], j)
        check(cfg['train_source'] == TRAIN and cfg['release'] == WEIGHTS, j)
        check(done['ema_sha'] == digest(path/'ema_8000.pt'), j)
        check(j != REUSE or done['ema_sha'] == CARRY, j)
        check(clocks.setdefault(seed, done['schedule_sha']) == done['schedule_sha'], j)
    return [('eval2', j, 'full') for j in ['released',REUSE,*ids]]


def main(root, mode):
    src = root/'src'
    code = read(src/'code.json')
    for folder in ('native2','plain2','eval2'):
        base = src/'packages2'/folder
        check({p.name:digest(p) for p in base.iterdir()} == code[folder], folder)
    check(digest(root/'data/maze.pth') == WEIGHTS and digest(root/'data/maze/train.csv') == TRAIN, 'data')
    test = root/'data/maze/test.csv'
    if mode == 'fit':
        check(not test.exists(), 'Training requires a directory without transfer data')
        tasks = FITS
    else:
        tasks = verify_jobs(root, ledger(src/'fit.tsv', FITS), code)
        if mode == 'check':
            print('All four training jobs verified')
            return
        check(digest(test) == TEST, 'Wrong transfer set')
    path = src/(mode+'.tsv')
    ids = ledger(path, tasks)
    while len(ids) < len(tasks):
        busy = command('squeue','--me','--all','-r','-h','-o','%i').splitlines()
        if len(busy) >= 5:
            time.sleep(20)
            continue
        folder, model, option = tasks[len(ids)]
        dest = src/'packages2'/folder
        os.environ['DEST'] = str(dest)
        j = command('sbatch','--parsable','--time=180','--mem=56G','--job-name=ph-transfer-'+mode,
                    f'--chdir={dest}', f'--output={root}/jobs/%j.log', str(dest/'run.slurm'),
                    mode,model,option).split(';')[0]
        check(j.isdecimal(), 'No Slurm job ID')
        with path.open('a') as f:
            print(j,folder,model,option,sep='\t',file=f,flush=True)
            os.fsync(f.fileno())
        print(j,folder,model,option,flush=True)
        ids.append(j)
        time.sleep(3)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('fit','check','predict'))
    main(Path(os.environ['ROOT']).resolve(),p.parse_args().mode)
