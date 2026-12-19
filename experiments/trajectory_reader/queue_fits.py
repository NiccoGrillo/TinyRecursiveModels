"""Resumable two-slot submission for one ranker and three readers per seed.

Run from the private project root after the CUDA audit. Keep this as the only
active submitter. Every launch also checks the user's global five-request cap.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ORDER = [('time',31),('rank',31),('last',31),('blind',31),
         ('time',79),('rank',79),('last',79),('blind',79)]


def call(*args):
    return subprocess.check_output(args, text=True, timeout=100).strip()


def main(root, audit):
    src = root/'src'
    path = src/'jobs.txt'
    dest = Path(os.environ['DEST'])
    result = json.loads((root/'jobs'/audit/'audit.json').read_text())
    pair = result['trace_jobs']
    if (not all(x.isdecimal() for x in pair) or min(result['all_none_mixed'])<=0 or
            not result['reader']['first_message_grad']>0 or not result['ranker']['min_grad_norm']>0):
        raise ValueError('Preflight incomplete')
    subprocess.run(['sha256sum','-c','hashes.txt'],cwd=dest,check=True)
    old = [line.split() for line in path.read_text().splitlines()]
    if not any(j[0]==audit and j[3]=='audit_reader' and j[4:]==pair for j in old):
        raise ValueError('Audit not recorded')
    launched = [j for j in old if j[3]=='train_reader']
    todo = [[dest.name,'120','train_reader',m,str(s),*pair] for m,s in ORDER]
    if [j[1:] for j in launched]!=todo[:len(launched)]:
        raise ValueError('Unexpected training ledger')
    while True:
        active = call('squeue','--me','--all','-r','-h','-o','%i').splitlines()
        local = [row for row in launched if row[0] in active]
        for j,*args in launched:
            if j in active:
                continue
            folder = root/'jobs'/j
            if not (folder/'done.json').exists():
                raise RuntimeError(f'Check incomplete job {j} before proceeding')
            meta = json.loads((folder/'done.json').read_text())
            if meta['steps']!=6000:
                raise RuntimeError(f'Bad training clock {j}')
        if len(launched)==len(todo) and not local:
            print('Finished all eight learning jobs', flush=True)
            return
        if len(active)<5 and len(local)<2 and len(launched)<len(todo):
            args = todo[len(launched)]
            j = call('sbatch','--parsable','--time=120','--mem=56G','--job-name=ph-read-fit',
                     f'--chdir={dest}',f'--output={root}/jobs/%j.log',str(dest/'reader.slurm'),
                     *args[2:]).split(';')[0]
            if not j.isdecimal():
                raise RuntimeError('No job ID')
            with path.open('a') as f:
                print(j,*args,file=f,flush=True)
                os.fsync(f.fileno())
            print(j,*args,flush=True)
            launched.append([j,*args])
            time.sleep(3)
            continue
        time.sleep(30)


if __name__ == '__main__':
    os.umask(0o077)
    main(Path(os.environ['ROOT']),sys.argv[1])
