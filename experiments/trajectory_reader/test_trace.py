"""Materialize paired blind test histories. Only question tensors reach the solvers."""
__test__ = False
import csv
from pathlib import Path
import sys
import torch

from backbone import TRAIN, checked, encode, rows
from capture import CLOCK, SERIAL, dump, observe, solver_for, start, timer
from predict import digest

TEST = 'a0752c55c81bc4f180d8e0952f85659e67d54c9265292872cc3919ff5ddd4e76'
N, B, K = 4000, 10, 10
DRAWS = (71317,151931)


def column(data, name):
    path = checked(data/'maze/test.csv',TEST)
    with path.open(newline='') as f:
        values = [{name: row[name]} for row in csv.DictReader(f)]
    if len(values) != N or name not in ('question','answer'):
        raise ValueError('Bad test file')
    return encode(values,name)


@torch.no_grad()
def main(data, run, draw):
    if draw not in DRAWS:
        raise ValueError('Invalid draw')
    code = start(data,run,draw,True)
    boards = column(data,'question')
    warm = encode(rows(checked(data/'maze/train.csv',TRAIN))[:B], 'question')
    tick = timer()
    # Chunks of 100 puzzles bound peak device and host memory.
    solvers, teachers = [], []
    for model in (SERIAL,'released'):
        solver, meta = solver_for(data,run,model)
        observe(solver.base,warm.repeat_interleave(K,0),2511)
        solvers.append(solver)
        teachers.append(meta['ema_sha'])
    init = timer()-tick
    begin = timer()
    totals = [0.,0.]
    hashes = {}
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,N,100):
        buffers = [[],[],[]]
        for j in range(i,i+100,B):
            pairs = []
            for h,solver in enumerate(solvers):
                seed = draw+1000000*(2*(j//B)+h)
                t = timer()
                outputs = observe(solver.base,boards[j:j+B].repeat_interleave(K,0),seed)
                totals[h] += timer()-t
                pairs.append(outputs)
            for dst,a,b in zip(buffers,*pairs):
                dst.append(torch.cat([a.unflatten(0,(B,K)),b.unflatten(0,(B,K))],1))
        block = {k:torch.cat(buf).cpu() for k,buf in zip(('probs','votes','energy'),buffers)}
        if not torch.isfinite(block['probs']).all() or not torch.isfinite(block['energy']).all():
            raise ValueError('Nonfinite solver output')
        path = run/f'part_{i}.pt'
        torch.save(block,path)
        hashes[path.name] = digest(path)
        if i%500 == 0:
            print(draw,i+100,timer()-begin,flush=True)
        del block,buffers
    dump(run,'test.json',dict(job=run.name,draw=draw,code=code,clock=CLOCK,test_sha=TEST,train_sha=TRAIN,
                              rows=N,teacher_sha=teachers,hashes=hashes,seconds=timer()-begin,
                              warmup=init,core_seconds=totals,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    data,run,draw = sys.argv[1:]
    main(Path(data),Path(run),int(draw))
