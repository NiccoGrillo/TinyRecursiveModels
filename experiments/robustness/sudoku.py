"""Frozen 26-step Sudoku controls. One GH200 worker per disjoint global batch range.

python -m experiments.robustness.sudoku DATA TEST RUN --sample {official,fresh} \
    --sha256 HASH [--shard I --shards K]

Official uses the public CSV. Fresh is a pinned npz of unshifted integer x,y
(N,81), blank=0, optionally with preassigned integer strata. Only the scorer
reads labels after predictions and all candidate grids are saved and sealed.
"""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path

import numpy as np

from ..official_eval import sudoku as official
from ..official_eval.sudoku import BATCH, now, require, save, sha

SAMPLER = 2160931
ROOT = 19000121
N = 32768
GROUPS = {
    # Number of observable boards and longest dependency chain.
    "serial": (1, 26), "archive": (26, 26), "noop": (9, 16), "uncertainty": (9, 16),
    "random": (9, 16), "views": (26, 13), "hybrid": (6, 11), "hybrid_random": (6, 11)
}
ARMS = {name + (str(i) if i is not None else ""): (name, i)
        for name in GROUPS for i in (range(3) if name in
        ("random", "views", "hybrid", "hybrid_random") else (None,))}


def info(name):
    group, draw = ARMS[name]
    candidates, depth = GROUPS[group]
    return dict(id=name, group=group, draw=draw, total_steps=26, depth=depth,
                candidates=candidates, module_calls=546, block_calls=1092,
                module_depth=depth*21, block_depth=depth*42)


def bounds(n, shard, shards):
    blocks = math.ceil(n/BATCH)
    require(0 <= shard < shards <= blocks, "invalid shard index or count")
    return BATCH*(shard*blocks//shards), min(n, BATCH*((shard+1)*blocks//shards))


def stratified(ratings, size=N):
    require(ratings.ndim == 1 and np.isfinite(ratings).all() and
            0 < size <= len(ratings) and size % 4 == 0, "ratings or sample size")
    rng = np.random.default_rng(SAMPLER)
    quartiles = np.array_split(np.argsort(ratings, kind="stable"), 4)
    indices = np.concatenate([rng.choice(q, size//4, replace=False) for q in quartiles])
    order = rng.permutation(size)
    return indices[order], np.repeat(np.arange(4), size//4)[order]


def raw_tokens(a, answers=False):
    require(a.ndim == 2 and a.shape[1] == 81 and len(a) and a.dtype.kind in "iu"
            and a.min() >= int(answers) and a.max() <= 9, "unshifted integer sudoku digits")
    if not answers:
        require((a == 0).any(1).all(), "missing blanks")
    return a.astype(np.uint8)+1


def sample_inputs(path, sample):
    if sample == "official":
        with path.open(newline="") as stream:
            rows = csv.DictReader(stream)
            ratings = np.fromiter((float(row["rating"]) for row in rows), dtype=np.float64)
        require(len(ratings) == official.N, "rating count")
        indices, strata = stratified(ratings)
        x = official.column(path, 0, official.N)[indices]
        return x, indices, strata
    require(sample == "fresh", "sample")
    with np.load(path, allow_pickle=False) as rec:
        x = raw_tokens(rec["x"])
        strata = rec["strata"] if "strata" in rec else np.zeros(len(x), dtype=np.int64)
    require(strata.shape == (len(x),) and strata.dtype.kind in "iu", "strata")
    return x, np.arange(len(x)), strata


def targets(path, sample, indices, size):
    if sample == "official":
        return official.column(path, 0, official.N, answers=True)[indices]
    with np.load(path, allow_pickle=False) as rec:
        y = raw_tokens(rec["y"], answers=True)
    require(len(y) == size, "wrong target count")
    return y[indices]


class Traced:
    """Track actual dependency depth. In the no-op, discard edits at model input.

    The same two child calls per site still execute, including the duplicate.
    """
    def __init__(self, model, noop):
        self.model, self.noop = model, noop
        self.work = self.depth = 0

    def initial(self, batch):
        self.original = batch
        return self.model.initial(batch), 0

    def step(self, state, batch):
        current, depth = state
        new, z = self.model.step(current, self.original if self.noop else batch)
        self.work += 1
        self.depth = max(self.depth, depth+1)
        return (new, depth+1), z

    def q_logit(self, state):
        return self.model.q_logit(state[0])


def solve(model, x, name, batch_index):
    import torch
    from ..branch_controls import policies as p

    group, draw = ARMS[name]
    seed = ROOT+100*batch_index+10*(draw or 0)
    trace = Traced(model, group == "noop")
    if group == "serial":
        grid = p.solve(trace, x, "serial26", seed)
        bank = grid[:, None]
    else:
        if group == "hybrid_random":
            view = p.symmetry(x, seed+7)
            a = p.capture(trace, x, 9, (9,), "random", p.generator(x, seed+1))
            b = p.capture(trace, view.apply(x), 9, (9,), "random", p.generator(x, seed+2))
            panel = p.Panel(x, torch.cat((a.grids, view.invert(b.grids)), 1),
                            torch.cat((a.features, b.features), 1))
        else:
            policy = {"noop": "uncertainty", "random": "random0"}.get(group, group)
            panel = p.proposals(trace, x, policy, seed)
        bank = panel.grids
        grid = bank[torch.arange(len(x), device=x.device), panel.features[..., 0].argmax(1)]
    require(trace.work == 26 and (bank.shape[1], trace.depth) == GROUPS[group], "policy changed")
    return grid, bank


def flags(selected, banks, y):
    exact, available = [], []
    for name in ARMS:
        grid, bank = selected[name], banks[name]
        require(bank.shape == (len(y), info(name)["candidates"], 81)
                and bank.dtype == np.uint8 and bank.max() <= 10, "candidate tokens")
        require((bank == grid[:, None]).all(2).any(1).all(), "selection outside bank")
        exact.append(official.matches(grid, y))
        available.append((bank == y[:, None]).all(2).any(1))
    return np.stack(exact, 1), np.stack(available, 1)


def run(args):
    import torch
    from ..decision_stability.model import load_model, read_config

    job = os.environ.get("SLURM_JOB_ID", "")
    require(job.isdecimal() and torch.cuda.is_available()
            and "GH200" in torch.cuda.get_device_name(), "expected GH200 allocation")
    t0 = now()
    data, test, out = args.data, args.test, args.run
    out.mkdir(parents=True, exist_ok=True)
    require(not any((out/p).exists() for p in ("frozen.json", "predictions.npz", "done.json",
                                              "locked.json", "flags.npz")), "fresh output required")
    code = official.check_source()
    source = Path(__file__).resolve()
    listing = (source.parents[2]/"hashes.txt").read_text().splitlines()
    require(f"{sha(source)}  experiments/robustness/sudoku.py" in listing, "missing source")
    require(sha(test) == args.sha256 and (args.sample != "official" or
            args.sha256 == official.TEST_HASH), "wrong evaluation file")
    for key, digest in official.FILES.items():
        require(sha(data/key) == digest, "unexpected input: "+key)
    x_all, ids, strata = sample_inputs(test, args.sample)
    size = len(ids)
    start, stop = bounds(size, args.shard, args.shards)
    n = stop-start
    order_hash = hashlib.sha256(np.stack((ids, strata)).astype("<i8").tobytes()).hexdigest()
    x_np, ids, strata = x_all[start:stop], ids[start:stop], strata[start:stop]
    print("job", job, args.sample, "rows", start, "to", stop, "order", order_hash, flush=True)
    cfg = read_config(data/"all_config.yaml", dict(seq_len=81, vocab_size=11,
                                                   num_puzzle_identifiers=1), BATCH)
    require(cfg["halt_max_steps"] == 16 and cfg["forward_dtype"] == "bfloat16" and
            cfg["mlp_t"] and (cfg["H_cycles"], cfg["L_cycles"], cfg["L_layers"]) == (3, 6, 2),
            "TRM-MLP schedule")
    model = load_model(cfg, data/"step_16275", "cuda")
    require((model.module_calls_per_macro, model.block_calls_per_macro) == (21, 42),
            "module count mismatch")
    with np.load(data/"train.npz", allow_pickle=False) as rec:
        dev = torch.as_tensor(rec["x"][32768:32768+3*BATCH], device="cuda", dtype=torch.uint8)
    require(dev.shape == (3*BATCH, 81), "warmup")
    official.parity(model, dev[:BATCH])
    print("native ACT parity passed", flush=True)
    methods = tuple(ARMS)
    warm = {m: [] for m in methods}
    for i, batch in enumerate(dev.split(BATCH)):
        for m in methods:
            tick = now()
            solve(model, batch, m, -3+i)
            warm[m].append(now()-tick)
    prediction = sum(v[-1] for v in warm.values())*math.ceil(n/BATCH)
    meta = dict(job=job, shard=args.shard, shards=args.shards, start=start, stop=stop, n=n,
                size=size, sample=args.sample, test_sha256=args.sha256, order_sha256=order_hash,
                sampler=SAMPLER, model="gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp",
                model_revision=official.CHECKPOINT_REVISION, files=official.FILES, code=code, config=cfg,
                batch=BATCH, methods=list(methods), seed=ROOT, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), numpy=str(np.__version__), parity=True,
                warmup_seconds=warm, projected_seconds=prediction)
    save(out/"frozen.json", meta)
    print("locked", methods, "projected minutes", round(prediction/60, 1), flush=True)
    x = torch.as_tensor(x_np, device="cuda")
    selected = {m: np.empty_like(x_np) for m in methods}
    banks = {m: np.empty((n, info(m)["candidates"], 81), np.uint8) for m in methods}
    seconds = {m: 0. for m in methods}
    peaks = {m: 0 for m in methods}
    tick = now()
    for i, batch in enumerate(x.split(BATCH)):
        idx = start//BATCH+i
        offset = idx % len(methods)
        sl = slice(i*BATCH, i*BATCH+len(batch))
        for m in methods[offset:]+methods[:offset]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            begin = now()
            grid, bank = solve(model, batch, m, idx)
            seconds[m] += now()-begin
            peaks[m] = max(peaks[m], torch.cuda.max_memory_allocated()-pre)
            selected[m][sl], banks[m][sl] = grid.cpu().numpy(), bank.cpu().numpy()
            del grid, bank
        seen = sl.stop
        if not i or seen % 2048 == 0 or seen == n:
            elapsed = now()-tick
            print(f"recorded {seen}/{n} · {elapsed:.1f} s · {elapsed*(n-seen)/seen/60:.1f} min left",
                  flush=True)
    np.savez(out/"predictions.npz", indices=ids, strata=strata, **selected,
             **{"bank_"+m: v for m, v in banks.items()})
    frozen, locked = sha(out/"frozen.json"), sha(out/"predictions.npz")
    save(out/"locked.json", dict(frozen=frozen, predictions=locked))
    print("sealed predictions", locked, flush=True)
    require(sha(test) == args.sha256, "test changed")
    y = targets(test, args.sample, ids, size)
    require(np.all((x_np == 1) | (x_np == y)), "inconsistent clues")
    exact, available = flags(selected, banks, y)
    np.savez_compressed(out/"flags.npz", indices=ids, strata=strata, names=np.array(methods),
                        exact=exact, available=available)
    rows = []
    for i, m in enumerate(methods):
        solved = int(exact[:, i].sum())
        rows.append(dict(info(m), count=solved, n=n, exact=100*solved/n,
                         available=int(available[:, i].sum()), seconds=seconds[m],
                         ms=1000*seconds[m]/n, peak_bytes=int(peaks[m])))
    report = dict(meta, locked=locked, frozen=frozen, flags=sha(out/"flags.npz"),
                  rows=rows, elapsed=now()-t0)
    save(out/"done.json", report)
    print("finished", job, n, "puzzles", round(report["elapsed"], 1), "seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sample", required=True, choices=["official", "fresh"])
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    import torch
    with torch.no_grad():
        run(args)


if __name__ == "__main__":
    main()
