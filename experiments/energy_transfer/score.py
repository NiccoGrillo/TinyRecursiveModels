"""Cross frozen generators and energy functions on Isambard, as in LOCK.md."""
import csv
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from backbone import TRAIN, WEIGHTS, checked, energy, fresh, setup, encode, rows
from descent import WORK, log_stablemax
from predict import load_solver, solve_batch, SCORER, digest, clock

TEST = 'a9339d06509c36912e9c9c600f3aa0a4952092360fdf57c70dacb38f3e62dd06'
MODELS = ('released', '9634616', '9634617')
SEEDS = (0, 17, 53)
WEIGHT_SHA = (WEIGHTS,
              '525a0ac6f20f6c7c2cad2ee53f075ba3f84b9f5aacb64f194f7ef30c9917f2a2',
              'd01f8721fb972181a98bfe3e34716e9f23113ec1a2a891170816f9be5c5e1aa3')
HERE = Path(__file__).resolve().parent
SHARDS, N, BATCH, STARTS, DRAW = 5, 5000, 20, 5, 147181


def column(path, shard, key):
    with checked(path, TEST).open(newline='') as file:
        entries = [{key: row[key]} for row in islice(csv.DictReader(file), N*shard, N*(shard+1))]
    if len(entries) != N:
        raise ValueError('incomplete input')
    return encode(entries, key)


@torch.no_grad()
def one(index, solvers, boards, seed):
    generator = solvers[index]
    begin = clock()
    torch.cuda.manual_seed(seed)
    ids = boards.repeat_interleave(STARTS, dim=0)
    x = generator.base.input_embeddings(ids)
    z = fresh(generator.base, x)
    for p in range(1, 5):
        torch.cuda.manual_seed(seed + 100000 * p)
        z, logits, _, _, _ = generator(ids, z, intervention='full')
    pred = logits.argmax(-1).byte().view(BATCH, STARTS, 900)
    idx = torch.arange(BATCH, device=ids.device)
    core = clock() - begin
    scores, times, wins = [], [], []
    for j, grader in enumerate(solvers):
        begin = clock()
        embed = x if j == index else grader.base.input_embeddings(ids)
        value = energy(grader.base, z, embed).view(BATCH, STARTS)
        win = value.argmin(1)
        selected = pred[idx, win]
        times.append(clock()-begin)
        scores.append(value)
        wins.append(win)
    begin = clock()
    conf = log_stablemax(logits.float(), -1).amax(-1).mean(-1).view(BATCH, STARTS)
    win = conf.argmax(1)
    selected = pred[idx, win]
    confidence_cost = clock()-begin
    values = torch.stack(scores, 1)
    if not torch.isfinite(logits).all() or not torch.isfinite(values).all() or not torch.isfinite(conf).all():
        raise FloatingPointError('Nonfinite endpoint')
    v, c = values.cpu().numpy(), conf.cpu().numpy()
    if not (np.array_equal(np.argmin(v, -1), torch.stack(wins, 1).cpu().numpy())
            and np.array_equal(np.argmax(c, -1), win.cpu().numpy())):
        raise ValueError('choice differs on CPU')
    return pred.cpu().numpy(), v, c, core, times, confidence_cost


def check_parity(solvers, warm):
    for i, solver in enumerate(solvers):
        expected = solve_batch(solver, warm, 'full', 241219, 0)[0][2]
        pred, values, *_ = one(i, solvers, warm, 241219)
        if not (np.array_equal(expected['predictions'], pred)
                and np.array_equal(expected['energy'], values[:, i])
                and np.array_equal(expected['winner'], values[:, i].argmin(-1))):
            raise ValueError(f'native mismatch at index {i}')


def solve(solvers, boards, shard):
    pred = np.empty((N, 3, STARTS, 900), np.uint8)
    values = np.empty((N, 3, 3, STARTS), np.float32)
    conf = np.empty((N, 3, STARTS), np.float32)
    core, selector, confidence = np.zeros(3), np.zeros((3, 3)), np.zeros(3)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    for i in range(0, N, BATCH):
        part = slice(i, i+BATCH)
        seed = DRAW + 1000000 * ((N*shard+i)//BATCH)
        for g in range(3):
            p, v, c, t, costs, tc = one(g, solvers, boards[part], seed)
            pred[part, g], values[part, g], conf[part, g] = p, v, c
            core[g] += t
            selector[g] += costs
            confidence[g] += tc
        if (i+BATCH)%200 == 0:
            print('rows', i+BATCH, 'elapsed', clock()-start, flush=True)
    timing = dict(elapsed_seconds=clock()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                  core_seconds=core.tolist(), selector_seconds=selector.tolist(),
                  confidence_seconds=confidence.tolist())
    return pred, values, conf, timing


def grade(pred, questions, answers, scorer):
    exact = (pred == answers[:, None, None, :]).all(-1).astype(np.uint8)
    shortest, strict = np.empty_like(exact), np.empty_like(exact)
    for i, (x, y) in enumerate(zip(questions, answers)):
        cache = {}
        for g, k in np.ndindex(3, STARTS):
            grid = pred[i, g, k]
            key = grid.tobytes()
            if key not in cache:
                ok = bool(scorer.score_maze(x, grid, y)['shortest_path'])
                legal = ((grid == x) | ((x == scorer.EMPTY) & (grid == scorer.PATH))).all()
                cache[key] = ok, ok and legal
            shortest[i, g, k], strict[i, g, k] = cache[key]
    return dict(exact=exact, shortest=shortest, strict=strict)


def main(data, run, shard):
    if (not run.name.isdecimal() or os.environ.get('SLURM_JOB_ID') != run.name
            or shard not in range(SHARDS) or N % BATCH or WORK != 42):
        raise RuntimeError('invalid launcher or configuration')
    setup(run, 241219)
    if 'GH200' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected Isambard GH200')
    solvers = []
    for i, name in enumerate(MODELS):
        solver, meta = load_solver(data, run, name, 'full')
        if (meta['ema_sha'] != WEIGHT_SHA[i] or meta['seed'] != SEEDS[i]
                or meta['recipe'] != ('plain' if i else 'released')):
            raise ValueError(f'unexpected fit {name}')
        solvers.append(solver)
    warm = encode(rows(checked(data/'maze'/'train.csv', TRAIN))[:BATCH], 'question')
    start = clock()
    check_parity(solvers, warm)
    warmup_seconds = clock()-start
    print('native parity passed', warmup_seconds, flush=True)
    path = data/'maze'/'test.csv'
    questions = column(path, shard, 'question')
    pred, values, conf, timing = solve(solvers, questions, shard)
    from evaluators import maze_path
    checked(Path(maze_path.__file__), SCORER)
    start = time.perf_counter()
    answers = column(path, shard, 'answer').cpu().numpy()
    flags = grade(pred, questions.cpu().numpy(), answers, maze_path)
    np.savez_compressed(run/'groups.npz', energy=values, confidence=conf, **flags)
    code = {p.name: digest(p) for p in HERE.iterdir() if p.suffix in ('.md','.py','.slurm')}
    record = dict(timing, job=run.name, shard=shard, first=N*shard, rows=N, seeds=SEEDS,
                  models=MODELS, native_parity=True, ema_sha=WEIGHT_SHA, train_sha=TRAIN,
                  test_sha=TEST, code=code, groups_sha=digest(run/'groups.npz'), scorer_sha=SCORER,
                  warmup_seconds=warmup_seconds, grading_seconds=time.perf_counter()-start,
                  batch=BATCH, starts=STARTS, draw=DRAW, work=WORK*4)
    (run/'score.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    print('complete', shard, timing)


if __name__ == '__main__':
    data, run, shard = sys.argv[1:]
    main(Path(data), Path(run), int(shard))
