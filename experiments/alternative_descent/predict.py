"""Isambard Maze evaluation. Run via run.slurm predict MODEL MODE.

Archives use (draw, budget, row, start) order. Start 0 is the single-start
policy. The five-start policy uses winner, with ties going to the first start.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from backbone import TRAIN, WEIGHTS, checked, encode, energy, fresh, released, rows, setup
from descent import ARMS, WORK, Solver

TEST = '5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62'
SCORER = '4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585'
DRAWS = (12341, 57251)
BUDGETS = (168, 336)
STARTS, BATCH, COUNT = 5, 20, 1000
MODES = ('full', 'self', 'remove_a', 'remove_b', 'displace')
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_solver(data, run, model, mode):
    if mode not in MODES or (model != 'released' and not model.isdecimal()):
        raise ValueError('Expected released or a training Slurm ID and a valid mode')
    base = released(data)
    if model == 'released':
        if mode != 'full':
            raise ValueError('No exchange in released EBR')
        return Solver(base, 'serial').eval(), dict(
            arm='released', recipe='released', seed=0, ema_sha=WEIGHTS, schedule_sha=None)

    fit = run.parent / model
    done = json.loads((fit/'done.json').read_text())
    cfg = json.loads((fit/'config.json').read_text())
    arm, seed = cfg['arm'], cfg['seed']
    if arm not in ARMS or seed not in (17, 53) or (arm == 'serial' and mode != 'full'):
        raise ValueError('Invalid fit or intervention')
    recipe = {None: 'd4', 'original_targets_v1': 'original'}[cfg.get('curriculum')]
    if (cfg['train_source'] != TRAIN or cfg['release'] != WEIGHTS
            or cfg['base'] != base.config.model_dump() or cfg['steps'] != 8000):
        raise ValueError('Unexpected training configuration')
    for name in ('backbone.py', 'descent.py'):
        checked(HERE/name, cfg['code'][name])
    path = checked(fit/'ema_8000.pt', done['ema_sha'])
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state['step'] != 8000 or done['steps'] != 8000
            or json.loads(json.dumps(state['config'])) != cfg
            or (state['arm'], state['seed']) != (arm, seed)
            or any(state[k] != done[k] for k in ('arm', 'seed', 'work', 'episodes', 'schedule_sha'))):
        raise ValueError('Training manifest and EMA disagree')
    solver = Solver(base, arm).cuda()
    solver.load_state_dict(state['ema'], strict=True)
    return solver.eval(), dict(arm=arm, seed=seed, recipe=recipe, ema_sha=done['ema_sha'],
                               schedule_sha=done['schedule_sha'], fit_code=cfg['code'])


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def solve_batch(solver, boards, mode, draw, block):
    # Keep starts adjacent. Reseeding each pass pairs initial states and the
    # common prefix even though serial draws more independent tail noises.
    seed = draw + 100000 * (9 * block)
    begin = clock()
    torch.cuda.manual_seed(seed)
    ids = boards.repeat_interleave(STARTS, dim=0)
    x = solver.base.input_embeddings(ids)
    z = fresh(solver.base, x)
    core, results = 0., []
    for p in range(1, 9):
        torch.cuda.manual_seed(seed + 100000 * p)
        z, logits, traces, _, _ = solver(ids, z, intervention=mode)
        if p * WORK not in BUDGETS:
            del logits, traces
            continue

        # A half-budget readout never alters a state or enters the cost of
        # the full-budget policy. Count the actual five-way endpoint selector.
        middle = clock()
        core += middle - begin
        values = energy(solver.base, z, x).view(len(boards), STARTS)
        pred = logits.argmax(-1).byte().view(len(boards), STARTS, 900)
        winner = values.argmin(1)
        selected = pred[torch.arange(len(boards), device=ids.device), winner]
        readout = clock() - middle
        # Branch copies and per-root archive transfers are diagnostics only.
        if not torch.isfinite(logits).all() or not torch.isfinite(values).all():
            raise FloatingPointError('Nonfinite endpoint')
        record = dict(predictions=pred.cpu().numpy(), energy=values.cpu().numpy(),
                      winner=winner.cpu().numpy())
        if traces:
            raw = traces[-1].released
            if not torch.isfinite(raw).all():
                raise FloatingPointError('Nonfinite released branch')
            lanes = raw.argmax(-1).byte().transpose(0, 1)
            record['lane_predictions'] = lanes.reshape(len(boards), STARTS, 3, 900).cpu().numpy()
            del raw, lanes
        results.append((core, readout, record))
        del logits, traces, values, pred, winner, selected
        if p < 8:
            begin = clock()
    return results


def solve(solver, boards, mode):
    shape = (len(DRAWS), len(BUDGETS), COUNT, STARTS)
    arrays = dict(predictions=np.empty((*shape, 900), np.uint8),
                  energy=np.empty(shape, np.float32), winner=np.empty(shape[:-1], np.int8))
    if solver.arm != 'serial':
        arrays['lane_predictions'] = np.empty((*shape, 3, 900), np.uint8)
    costs = np.zeros((len(DRAWS), len(BUDGETS), 2))
    if WORK != 42 or COUNT % BATCH or tuple(boards.shape) != (COUNT, 900):
        raise ValueError('Unexpected evaluation shape or work')
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    for d, draw in enumerate(DRAWS):
        for i in range(0, COUNT, BATCH):
            part = slice(i, i+BATCH)
            endpoints = solve_batch(solver, boards[part], mode, draw, i//BATCH)
            if len(endpoints) != len(BUDGETS):
                raise ValueError('Missing endpoint')
            for b, (core, readout, record) in enumerate(endpoints):
                costs[d, b] += (core, readout)
                for key in arrays:
                    arrays[key][d, b, part] = record[key]
            if (i+BATCH) % 200 == 0:
                print('draw', draw, 'rows', i+BATCH, 'elapsed', clock()-start, flush=True)
    elapsed = clock() - start
    if not np.array_equal(arrays['winner'], arrays['energy'].argmin(-1)):
        raise ValueError('Energy selection mismatch')
    timing = dict(elapsed_seconds=elapsed, peak_bytes=torch.cuda.max_memory_allocated(),
                  core_seconds=costs[:, :, 0].tolist(), selector_seconds=costs[:, :, 1].tolist(),
                  seconds_by_budget=costs.sum(axis=(0, 2)).tolist())
    return arrays, timing


def score(arrays, questions, answers, scorer):
    """CPU only, after every draw, pass and energy selection has completed."""
    pred = arrays['predictions']
    exact = (pred == answers[None, None, :, None, :]).all(-1)
    shortest, strict = np.empty_like(exact), np.empty_like(exact)
    all_wrong = np.full(exact.shape, -1, np.int8)
    if 'lane_predictions' in arrays:
        lanes = arrays['lane_predictions']
        all_wrong[:] = (lanes != answers[None, None, :, None, None, :]).any(-1).all(-1)
    for i, (x, y) in enumerate(zip(questions, answers)):
        # Cache only within one puzzle, including across budgets and draws.
        cache = {}
        for d, b, s in np.ndindex(pred.shape[0], pred.shape[1], pred.shape[3]):
            index = d, b, i, s
            grid = pred[index]
            key = grid.tobytes()
            if key not in cache:
                ok = bool(scorer.score_maze(x, grid, y)['shortest_path'])
                legal = ((grid == x) | ((x == scorer.EMPTY) & (grid == scorer.PATH))).all()
                cache[key] = ok, ok and legal
            shortest[index], strict[index] = cache[key]
    return dict(exact=exact, shortest=shortest, strict=strict, all_wrong=all_wrong,
                energy=arrays['energy'], winner=arrays['winner'])


def main(data, run, model, mode):
    if not run.name.isdecimal() or os.environ.get('SLURM_JOB_ID') != run.name:
        raise RuntimeError('Use the Isambard Slurm launcher')
    setup(run, 241219)
    if 'GH200' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected Isambard GH200')
    solver, meta = load_solver(data, run, model, mode)
    checked(data/'ebr'/'evaluators'/'maze_path.py', SCORER)
    warm = encode(rows(checked(data/'maze'/'train.csv', TRAIN))[:BATCH], 'question')
    start = clock()
    solve_batch(solver, warm, mode, 241219, 0)
    warmup_seconds = clock() - start
    del warm

    # The CSV contains both columns. Only materialize question tensors here.
    path = checked(data/'maze'/'test.csv', TEST)
    boards = encode(rows(path), 'question')
    arrays, timing = solve(solver, boards, mode)
    from evaluators import maze_path
    checked(Path(maze_path.__file__), SCORER)
    answers = encode(rows(checked(path, TEST)), 'answer').cpu().numpy()
    outcomes = score(arrays, boards.cpu().numpy(), answers, maze_path)
    np.savez_compressed(run/'predictions.npz', **{**arrays, **outcomes})
    np.savez_compressed(run/'outcomes.npz', **outcomes)
    meta.update(timing, model=model, mode=mode, job=run.name, draw_seeds=DRAWS,
                budgets=BUDGETS, starts=STARTS, batch=BATCH, rows=COUNT,
                rng='draw + 100000*(9*block + pass), zero-based blocks, pass 0 for fresh',
                warmup_seconds=warmup_seconds, train_sha=TRAIN, test_sha=TEST,
                release_sha=WEIGHTS, scorer_sha=SCORER,
                code={f:digest(HERE/f) for f in ('predict.py', 'backbone.py', 'descent.py')},
                predictions_sha=digest(run/'predictions.npz'), outcomes_sha=digest(run/'outcomes.npz'))
    (run/'predict.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print('complete', model, mode, timing)


if __name__ == '__main__':
    data, run, model, mode = sys.argv[1:]
    main(Path(data), Path(run), model, mode)
