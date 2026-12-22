"""Original Maze-Hard matched-work checkpoint mixture. A3 solvers and reader.

Run in an authenticated copy of q1 with mix_roll.py and this file. Every
decision uses eight labeled-by-clock candidates and exactly 336 EBR steps.
The single-donor diagnostic recombines cached slots without a runtime claim.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import benchmark, contrast, follow, mix_roll, selector_eval, solver
    from ..answer_archive.budget import visible
else:
    import benchmark, contrast, follow, mix_roll, selector_eval, solver
    from budget import visible


HERE = Path(__file__).resolve().parent
require, sha, write = solver.require, solver.sha, solver.write
a = mix_roll.a
SEEDS, BATCH, ROWS = contrast.SEEDS, contrast.BATCH, contrast.ROWS
LIVE = ("split", "plain", "deep", "mix_fwd", "mix_rev")
POLICIES = (*LIVE, "one_fwd", "one_rev")
SELECTORS = ("local", "vote", "energy")
METRICS = ("exact", "strict", "shortest")
DRAWS, RNG = 50000, 2145307


def partners(seed):
    i = SEEDS.index(seed)
    return SEEDS[(i+1) % len(SEEDS)], SEEDS[i-1]


def draw(seed, batch):
    return 86000000 + 100000 * seed + 100 * batch


def _sync(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return time.perf_counter()


def _read(reader, x, bank, deep):
    # Call the A3 local head with true clock features and the visible bank.
    # No dummy future grids, no reduction across solver-specific energies.
    k, t = (4, 84) if deep else (8, 42)
    d = visible(reader, x, bank.y, bank.e, k, t)
    i = d.choose()
    answer = bank.y[torch.arange(len(x), device=x.device), i]
    return d, i, answer


def _records(bank, d, i):
    y, e = bank.y, bank.e
    # All occurrences vote. Only lowest energy representatives can win.
    votes = (y[:, :, None] == y[:, None, :]).all(-1).sum(-1)
    vote = d.keep & (votes == votes.amax(1, keepdim=True))
    choices = torch.stack((i, e.masked_fill(~vote, torch.inf).argmin(1),
                           e.masked_fill(~d.keep, torch.inf).argmin(1)), 1)
    require(y.dtype == torch.uint8 and y.shape[1] == 8 and y.max() <= 5
            and e.dtype == torch.float32 and torch.isfinite(e).all()
            and torch.isfinite(d.score).all(), "invalid decision record")
    return dict(grids=y, energy=e, score=d.score.float(), keep=d.keep, choices=choices.byte())


def live(ops, anchor, donors, reader, x, seed, name):
    """Run the entire policy, including all solver starts and the local nomination."""
    require(name in LIVE, "unknown live path")
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    start = _sync(x)
    if name in ("split", "mix_fwd", "mix_rev"):
        other = anchor if name == "split" else donors[int(name == "mix_rev")]
        left = mix_roll.prefix(ops, anchor, x, seed, 0)[1]
        between = _sync(x)
        right = mix_roll.prefix(ops, other, x, seed, 1)[1]
        bank = left.append(right)
    else:
        between = None
        if name == "plain":
            bank = a.prefix(ops, anchor, x, seed, 8)[1]
        else:
            state, early = a.prefix(ops, anchor, x, seed, 4)
            bank = a.finish(ops, anchor, state, early, last=84)
    after = _sync(x)
    d, i, answer = _read(reader, x, bank, name == "deep")
    end = _sync(x)
    peak = torch.cuda.max_memory_allocated() if x.is_cuda else 0
    seconds = dict(total=end-start, generation=after-start, reader=end-after)
    if between is not None:
        seconds.update(first=between-start, second=after-between)
    return _records(bank, d, i), dict(seconds=seconds, peak=peak, extra=peak-before if x.is_cuda else 0)


def one_donor(x, reader, split, mixed):
    """A predeclared single replacement using only the actual shared candidate panels."""
    def take(name):
        return torch.cat((split[name][:, :7], mixed[name][:, 7:]), 1)
    bank = a.Bank(take("energy"), take("grids"))
    d, i, _ = _read(reader, x, bank, False)
    return _records(bank, d, i)


def summarize_times(blocks, rows):
    keys = blocks[0]["seconds"]
    intervals = {k: np.array([b["seconds"][k] for b in blocks]) for k in keys}
    require(all((t > 0).all() and np.isfinite(t).all() for t in intervals.values()),
            "invalid elapsed time")
    return dict(batches=len(blocks), layouts=rows, ms_per_layout={
                    k: float(t.sum()*1000/rows) for k,t in intervals.items()},
                median_batch_ms=float(1000*np.median(intervals["total"])),
                p95_batch_ms=float(1000*np.quantile(intervals["total"], .95)),
                peak_bytes=max(b["peak"] for b in blocks),
                extra_bytes=max(b["extra"] for b in blocks))


@torch.no_grad()
def deploy(ops, anchor, donors, reader, tokens, seed):
    """One anchor, both donor directions. Shared baselines run once per seed."""
    require(len(donors) == 2 and seed in SEEDS and len(tokens) >= BATCH
            and reader.arm == "private" and not reader.training, "invalid paired deployment")
    probe_x = tokens[:BATCH]
    before = _sync(tokens)
    mix_roll.probe(ops, anchor, donors, probe_x, draw(seed, 0))
    warm = {k: live(ops, anchor, donors, reader, probe_x, draw(seed, 0), k)[0] for k in LIVE}
    warmup = _sync(tokens)-before
    costs = {k: [] for k in LIVE}
    records = []
    for b, x in enumerate(tokens.split(BATCH)):
        n = len(x)
        if n < BATCH:
            x = torch.cat((x, x[:1].expand(BATCH-n, -1)))
        policies = {}
        offset = b % len(LIVE)
        for k in LIVE[offset:] + LIVE[:offset]:
            row, cost = live(ops, anchor, donors, reader, x, draw(seed, b), k)
            if b == 0:
                require(all(torch.equal(warm[k][f], v) for f,v in row.items()),
                        "same-packing replay failed for " + k)
            policies[k] = row
            costs[k].append(cost)
        if b == 0:
            del warm
        base = policies["split"]
        for k in ("mix_fwd", "mix_rev", "deep"):
            require(all(torch.equal(base[f][:, :4], policies[k][f][:, :4])
                        for f in ("grids", "energy")), "first four changed under " + k)
        for order in ("fwd", "rev"):
            policies["one_"+order] = one_donor(x, reader, base, policies["mix_"+order])
        # Copying the sealed features to host is outside deployment cost.
        records.append({f: torch.stack([policies[k][f][:n] for k in POLICIES], 1).cpu().numpy()
                        for f in base})
        del base, policies
        if b == 0 or (b+1) % 16 == 0:
            print("anchor", seed, "batches", b+1, flush=True)
    data = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    data.update(policies=np.array(POLICIES), selectors=np.array(SELECTORS),
                draws=np.array([draw(seed, b) for b in range(len(records))], dtype=np.int64))
    timing = dict(seed=seed, donors=list(partners(seed)), batch=BATCH, padded=(-len(tokens)) % BATCH,
                  per_policy_steps=336, executed_per_live_policy=len(records)*BATCH*336,
                  warmup_seconds=warmup, probes=dict(canonical_noise=True, matched_initial=True,
                  live_replay=True, first_four=True),
                  live={k: summarize_times(v, len(tokens)) for k,v in costs.items()})
    return data, timing

def validate(arrays, seed, n, length):
    require(set(arrays) == {"grids", "energy", "score", "keep", "choices", "policies",
                            "selectors", "draws"}, "unexpected prediction fields")
    g, e, scores, keep, choice = (arrays[k] for k in ("grids", "energy", "score", "keep", "choices"))
    shape = n, len(POLICIES), 8
    require(arrays["policies"].tolist() == list(POLICIES)
            and arrays["selectors"].tolist() == list(SELECTORS)
            and arrays["draws"].tolist() == [draw(seed,b) for b in range((n+BATCH-1)//BATCH)]
            and g.shape == (*shape,length) and g.dtype == np.uint8 and g.max() <= 5
            and e.shape == scores.shape == keep.shape == shape and keep.dtype == bool
            and e.dtype == scores.dtype == np.float32
            and np.isfinite(e).all() and np.isfinite(scores).all()
            and choice.dtype == np.uint8 and choice.shape == (n,len(POLICIES),len(SELECTORS)),
            "invalid deployment archive")
    for v in (g,e):
        for k in ("deep","mix_fwd","mix_rev"):
            require(np.array_equal(v[:,0,:4],v[:,POLICIES.index(k),:4]), "changed anchor panel")
        for order in ("fwd", "rev"):
            alt, mixed = (v[:,POLICIES.index(k+order)] for k in ("one_", "mix_"))
            require(np.array_equal(alt[:,:7],v[:,0,:7]) and np.array_equal(alt[:,7],mixed[:,7]),
                    "invalid one-donor panel")
    # Independent host reconstruction with stable first-minimum tie handling.
    votes = np.empty_like(e)
    for i in range(8):
        same = (g == g[:,:,i:i+1]).all(-1)
        votes[:,:,i] = same.sum(-1)
        first = np.where(same, e, np.inf).argmin(-1)
        require(np.array_equal(keep[:,:,i], first == i), "representative mismatch")
    allowed = keep & (votes == votes.max(-1, keepdims=True))
    expected = np.stack((np.where(keep, scores, -np.inf).argmax(-1),
                         np.where(allowed, e, np.inf).argmin(-1),
                         np.where(keep, e, np.inf).argmin(-1)), -1)
    require(np.array_equal(choice, expected), "nominations do not replay")
    return g, choice


def grade(maze, query, target, grids, choice):
    """Use the pinned EBR evaluator and an independent off-route preservation test."""
    n = len(query)
    result = np.empty((*grids.shape[:-1], len(METRICS)), bool)
    for i in range(n):
        cache = {}
        x, y = query[i], target[i]
        for j, panel in enumerate(grids[i]):
            for k, grid in enumerate(panel):
                tag = grid.tobytes()
                if tag not in cache:
                    shortest = bool(maze.score_maze(x, grid, y)["shortest_path"])
                    legal = ((grid == x) | ((x == 2) & (grid == 5))).all()
                    cache[tag] = np.array_equal(grid, y), shortest and legal, shortest
                result[i,j,k] = cache[tag]
    require(not (result[..., 0] & ~result[..., 1]).any(), "exact is not strict")
    picked = np.take_along_axis(result, choice[..., None], axis=2)
    outcomes = np.concatenate((picked, result.any(2, keepdims=True)), axis=2)
    delta = (grids[:, 0] != grids[:, 1]).any(-1)
    return dict(flags=result, choices=choice, outcomes=outcomes, packing_grid_change=delta)


def interval(delta):
    """Fixed fits, resample entire layouts including every ordered pair."""
    x = np.asarray(delta)
    require(x.shape[0] == 6 and x.ndim == 2 and x.shape[1] > 0 and x.dtype.kind == "i"
            and np.isin(x, [-1,0,1]).all(), "expected signed differences for six ordered pairs")
    sums = x.sum(0)
    if np.ptp(sums) == 0:
        return None
    counts = np.bincount(sums+6, minlength=13)
    draws = np.random.default_rng(RNG).multinomial(len(sums), counts/len(sums), size=DRAWS)
    return np.quantile((draws @ np.arange(-6,7))*(100./x.size), [.025,.975]).tolist()


def _contrast(v, w):
    delta = v.astype(np.int8) - w
    return dict(n=int(delta.size), gains=int((delta>0).sum()), losses=int((delta<0).sum()),
                net=int(delta.sum()), change_pp=100*int(delta.sum())/delta.size,
                by_pair_pp=(100*delta.mean(1)).tolist(),
                by_anchor_pp=(100*delta.reshape(3,2,-1).mean((1,2))).tolist(),
                paired_ci95_pp=interval(delta))


def _transitions(tested, baseline):
    # Rows are baseline, columns tested. Failure, alternative valid path, exact.
    a = baseline[..., 1].astype(np.int8) + baseline[..., 0]
    b = tested[..., 1].astype(np.int8) + tested[..., 0]
    return np.bincount((3*a+b).ravel(), minlength=9).reshape(3,3).tolist()


def report(rows):
    """Preserve unique anchor denominators for plain, split and depth accuracies.

    In paired contrasts the same anchor baseline appears once for each
    alternative. Inference is over the unique layouts, never 6,000 iid rows.
    """
    require(set(rows) == set(SEEDS), "require all solver fits")
    raw = np.stack([rows[s]["outcomes"] for s in SEEDS])
    require(raw.ndim == 5 and raw.shape[2:] == (len(POLICIES), 4, 3) and raw.dtype == bool
            and not (raw[...,0] & ~raw[...,1]).any() and not (raw[...,1] & ~raw[...,2]).any()
            and not (raw[..., :3,:] & ~raw[...,3:,:]).any(), "invalid metric nesting")
    n = raw.shape[1]
    bank = {k: raw[:,:,POLICIES.index(k)] for k in ("split", "plain", "deep")}
    for k in ("mix", "one"):
        bank[k] = np.stack([raw[:,:,POLICIES.index(k+"_"+p)] for p in ("fwd","rev")],
                           1).reshape(6,n,4,3)
    paired = {k: np.repeat(v, 2, 0) if len(v)==3 else v for k,v in bank.items()}
    rates, contrasts = {}, {}
    decisions = (*SELECTORS, "available")
    for arm, outcomes in bank.items():
        rates[arm] = {}
        for j, rule in enumerate(decisions):
            rates[arm][rule] = {}
            for m, metric in enumerate(METRICS):
                x = outcomes[:,:,j,m]
                rates[arm][rule][metric] = dict(n=int(x.size), correct=int(x.sum()),
                    percent=100*int(x.sum())/x.size, per_fit_or_pair=x.sum(1).tolist(),
                    overlooked=int((outcomes[:,:,3,m] & ~x).sum()))
    for left,right in (("mix","split"), ("one","split"), ("plain","split"),
                       ("deep","split"), ("mix","plain"), ("mix","deep")):
        v, w = paired[left], paired[right]
        delta = {}
        for j,rule in enumerate(decisions):
            delta[rule] = {m: _contrast(v[:,:,j,i],w[:,:,j,i]) for i,m in enumerate(METRICS)}
            delta[rule]["transitions"] = _transitions(v[:,:,j],w[:,:,j])
            for i,metric in enumerate(METRICS):
                # If the baseline panel contained no solution, this gain
                # required a change to generation even with perfect selection.
                delta[rule][metric].update(
                    gains_from_unavailable=int((v[:,:,j,i] & ~w[:,:,3,i]).sum()),
                    losses_to_unavailable=int((w[:,:,j,i] & ~v[:,:,3,i]).sum()))
        contrasts[left+"_vs_"+right] = delta
    main = contrasts["mix_vs_split"]["local"]["exact"]
    ci = main["paired_ci95_pp"]
    passed = ci is not None and ci[0]>0 and min(main["by_anchor_pp"])>0
    return dict(anchors=list(SEEDS), ordered_pairs=[[s,b] for s in SEEDS for b in partners(s)],
                layouts=n, rates=rates, contrasts=contrasts, draws=DRAWS, rng=RNG,
                transition_order=["failure", "other_strict", "exact"],
                split_vs_plain_lane_changes=[int(rows[s]["packing_grid_change"].sum()) for s in SEEDS],
                primary="mix_vs_split.local.exact", passes=bool(passed),
                interpretation="Local exact is primary. Other results descriptive. The paired "
                    "bootstrap keeps all ordered seed pairs together within layout and conditions "
                    "on the three fixed fits. Split, plain and deep have one deployment per anchor. "
                    "One and mix have two donor directions per anchor. Transitions run from "
                    "comparator rows to tested columns. The benchmark has been examined before.")

def replay(out, maze, x, y, seal):
    rows, receipts = {}, []
    for model in seal["fits"]:
        seed = model["seed"]
        path = out/f"predictions-{seed}.npz"
        require(sha(path)==model["bank"], "saved predictions changed")
        with np.load(path,allow_pickle=False) as data:
            grids, choice = validate(data, seed, len(x), x.shape[1])
        values = grade(maze, x, y, grids, choice)
        dest = out/f"outcomes-{seed}.npz"
        np.savez_compressed(dest, **values)
        receipts.append(dict(seed=seed,outcomes=sha(dest)))
        rows[seed] = values
    return report(rows), receipts


def main(args):
    started = time.monotonic()
    out, fit = args.out, args.fit
    require(not (out/"sealed.json").exists() and not list(out.glob("*.npz")),
            "new prediction folder required")
    info = solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import backbone
    import pretrain
    from evaluators import common, maze
    root = Path(pretrain.__file__).resolve().parent
    solver.source(root)
    require(Path(maze.__file__).resolve()==root/"evaluators/maze.py" and
            all(sha(root/name)==value for name,value in benchmark.EVALUATOR.items()) and
            all(sha(HERE/name)==value for name,value in contrast.HELPERS.items()),
            "unexpected grading or inference code")
    require(sha(fit/"aggregate.json")==args.digest, "reader training receipt changed")
    manifest = json.loads((fit/"aggregate.json").read_text())
    require(str(manifest["job"])==fit.name and manifest["code"]==sha(fit/"code.txt")
            and len(manifest["fits"])==9, "unexpected training bundle")
    sources = [follow.verify(folder,seed,HERE/"solver.py")
               for folder,seed in zip(args.solvers,SEEDS,strict=True)]
    require(len({s["solver"] for s in sources})==3,"duplicate frozen solvers")
    bases, readers, weights = {}, {}, {}
    for seed,source,folder in zip(SEEDS,sources,args.solvers,strict=True):
        ckpt = benchmark.load_export(folder/"solver.pth",source["solver"],seed,pretrain)
        bases[seed] = selector_eval.load_base(ckpt,common)
        loaded, hashes = selector_eval.models(fit,seed,manifest)
        require(loaded["local"].use_energy and loaded["local"].kind=="local", "wrong A3 scorer")
        readers[seed], weights[seed] = loaded["local"].reader, hashes["local"]
        del loaded, ckpt
    x = benchmark.field(args.test, "question")
    tokens = torch.as_tensor(x, device="cuda", dtype=torch.int32)
    seal = dict(job=out.name,train=fit.name,training_sha=args.digest,test=benchmark.TEST_SHA,
                code=sha(out/"code.txt"),environment=dict(**info,torch=str(torch.__version__),
                numpy=np.__version__),fits=[],policies=list(POLICIES),selectors=list(SELECTORS),
                draws="86000000 + 100000 * anchor + 100 * batch",
                timing="Warm all live policies once per anchor. Timed order rotates by batch. "
                "Synchronized device input to selected device output, excluding host transfer, "
                "grading and auxiliary rules. Split policies synchronize after the first group. "
                "The second includes concatenation. Plain depth 42, deep depth 84, split and mix "
                "logical depth 42 and sequential depth 84. Each costs 336 solver steps. Single "
                "replacement reuses stored proposals, no deployment time. All solver and local "
                "reader weights are resident. Per-layout times charge final padding.")
    for seed,source in zip(SEEDS,sources,strict=True):
        print("starting anchor",seed,flush=True)
        with torch.autocast("cuda",enabled=False):
            arrays,timing = deploy(backbone,bases[seed],[bases[k] for k in partners(seed)],
                                   readers[seed],tokens,seed)
        validate(arrays,seed,len(x),x.shape[1])
        path = out/f"predictions-{seed}.npz"
        np.savez_compressed(path,**arrays)
        seal["fits"].append(dict(**source,local=weights[seed],bank=sha(path),timing=timing))
        write(out/"progress.json",seal)
        print("sealed anchor",seed,sha(path),flush=True)
        del arrays
    write(out/"sealed.json",seal)
    sealed = sha(out/"sealed.json")
    frozen = json.loads((out/"sealed.json").read_text())
    require(frozen==seal and [f["seed"] for f in frozen["fits"]]==list(SEEDS)
            and all(sha(out/f"predictions-{f['seed']}.npz")==f["bank"] for f in frozen["fits"]),
            "incomplete prediction seal")
    # First access to labels, after all six ordered pairs and controls are immutable.
    y = benchmark.field(args.test,"answer")
    summary,extra = replay(out,maze,x,y,frozen)
    require(sha(out/"sealed.json")==sealed,"prediction receipt changed")
    write(out/"aggregate.json",dict(**summary,deployment=frozen,sealed=sealed,details=extra,
                                    elapsed=time.monotonic()-started))
    print("verified mix",sha(out/"aggregate.json"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("test","fit","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--solvers",type=Path,nargs=3,required=True)
    p.add_argument("--digest",required=True)
    main(p.parse_args())
