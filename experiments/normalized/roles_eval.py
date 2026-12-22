"""C7 evaluation on the original Maze-Hard file, independent of teacher data.

Use the archived MIX1 evaluation stage plus the C7 lock and role modules.
The model sees only input tokens and each worker's own probability history.
Every call generates both halves and returns an A3-local-selected grid.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import mix_eval as mix, mix_roll, roles_model, roles_score
else:
    import mix_eval as mix
    import mix_roll, roles_model, roles_score


HERE = Path(__file__).resolve().parent
STEPS = 2400
SEEDS, BATCH = mix.SEEDS, mix.BATCH
POLICIES = roles_score.POLICIES
require, sha, write = mix.require, mix.sha, mix.write
COMMON = ("roles_live.py", "roles_model.py", "C7_ROLES.md", "mix_roll.py")


def restore(parent, device="cuda"):
    """Read only the final shared calibration and three locked EMA writers."""
    code = parent/"code.txt"
    done = json.loads((parent/"done.json").read_text())
    weights = parent/"final.pt"
    require(str(done["job"]) == parent.name and parent.name.isdecimal()
            and done["step"] == STEPS and done["sha256"] == sha(weights)
            and done["code"] == sha(code) and math.isfinite(done["gain"]) and done["gain"] > 0,
            "wrong C7 training parent, final step or weights")
    rows = [line.split() for line in code.read_text().splitlines()]
    names = {Path(f).as_posix():digest for digest,f in rows}
    require(len(names) == len(rows) and all(names.get(f)==sha(HERE/f) for f in COMMON),
            "C7 training code differs from deployment")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    require(state["code"] == done["code"] and state["gain"] == done["gain"]
            and state["step"] == STEPS and set(state["ema"]) == set(roles_model.ARMS)
            and ("base", *roles_model.ARMS) == POLICIES, "unexpected final EMA record")
    writers = {}
    for key in roles_model.ARMS:
        writer = roles_model.Writer()
        writer.load_state_dict(state["ema"][key], strict=True)
        require(all(torch.isfinite(p).all() for p in writer.parameters()), "nonfinite writer")
        writers[key] = writer.to(device).eval().requires_grad_(False)
    receipt = dict(job=parent.name, step=STEPS, sha256=done["sha256"], code=done["code"],
                   done=sha(parent/"done.json"), gain=done["gain"])
    return writers, receipt


class Zero(torch.nn.Module):
    """Check that the intervention path preserves a native second wave when inactive."""
    def forward(self, tokens, probabilities):
        return torch.zeros_like(probabilities[:, :, 0], dtype=torch.float32)


def live(ops, base, reader, x, draw, writer, lift, gain, corrected):
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    start = mix._sync(x)
    left = mix_roll.prefix(ops, base, x, draw, 0)[1]
    between = mix._sync(x)
    if writer is None:
        right = mix_roll.prefix(ops, base, x, draw, 1)[1]
    else:
        right = corrected(ops, base, x, draw, writer, lift, gain)
    bank = left.append(right)
    after = mix._sync(x)
    decision, choice, answer = mix._read(reader, x, bank, False)
    end = mix._sync(x)
    peak = torch.cuda.max_memory_allocated() if x.is_cuda else 0
    seconds = dict(total=end-start, generation=after-start, reader=end-after,
                   first=between-start, second=after-between)
    data = dict(grids=bank.y, energy=bank.e, keep=decision.keep,
                score=decision.score.float(), choice=choice.byte())
    return data, dict(seconds=seconds, peak=peak, extra=peak-before if x.is_cuda else 0)


@torch.no_grad()
def deploy(ops, base, reader, tokens, seed, writers, lift, gain, corrected):
    """Each arm makes two four-attempt calls, using the same full-shape draws."""
    require(seed in SEEDS and len(tokens) >= BATCH and reader.arm == "private"
            and not reader.training and set(writers) == set(roles_model.ARMS)
            and all(not w.training and all(not p.requires_grad for p in w.parameters())
                    for w in writers.values()), "unfrozen or incomplete C7 deployment")
    x, first = tokens[:BATCH], mix.draw(seed, 0)
    start = mix._sync(tokens)
    mix_roll.probe(ops, base, [], x, first)
    zero = corrected(ops, base, x, first, Zero().to(tokens.device).eval(), lift, gain)
    warm = {k: live(ops, base, reader, x, first, writers.get(k), lift, gain, corrected)[0]
            for k in POLICIES}
    require(torch.equal(warm["base"]["grids"][:, 4:], zero.y)
            and torch.equal(warm["base"]["energy"][:, 4:], zero.e),
            "inactive writer changed grids or energies")
    del zero
    warmup = mix._sync(tokens) - start
    costs = {k: [] for k in POLICIES}
    records = []
    for b,x in enumerate(tokens.split(BATCH)):
        n = len(x)
        if n < BATCH:
            x = torch.cat((x, x[:1].expand(BATCH-n, -1)))
        rows = {}
        offset = b % len(POLICIES)
        for k in POLICIES[offset:] + POLICIES[:offset]:
            row, cost = live(ops, base, reader, x, mix.draw(seed, b), writers.get(k),
                             lift, gain, corrected)
            if b == 0:
                require(all(torch.equal(warm[k][name], v) for name,v in row.items()),
                        "same-packing replay failed for " + k)
            rows[k] = row
            costs[k].append(cost)
        if b == 0:
            del warm
        for k in POLICIES[1:]:
            require(all(torch.equal(rows[k][f][:, :4], rows["base"][f][:, :4])
                        for f in ("grids", "energy")), "first four changed under " + k)
        records.append({f: torch.stack([rows[k][f][:n] for k in POLICIES], 1).cpu().numpy()
                        for f in rows["base"]})
        if b == 0 or (b+1) % 16 == 0:
            print("anchor", seed, "batches", b+1, flush=True)
    arrays = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    arrays.update(policies=np.array(POLICIES),
                  draws=np.array([mix.draw(seed, b) for b in range(len(records))], dtype=np.int64))
    timing = dict(seed=seed, batch=BATCH, padded=(-len(tokens)) % BATCH,
                  logical_depth=42, serial_depth=84, per_policy_steps=336,
                  executed_per_live_policy=len(records)*BATCH*336,
                  warmup_seconds=warmup, probes=dict(canonical_noise=True, inactive=True,
                  live_replay=True, first_four=True),
                  live={k: mix.summarize_times(v, len(tokens)) for k,v in costs.items()})
    return arrays, timing


def validate(arrays, seed, n, length):
    require(set(arrays) == {"grids", "energy", "score", "keep", "choice", "policies", "draws"},
            "unexpected prediction fields")
    g,e,s,mask,pick = (arrays[k] for k in ("grids", "energy", "score", "keep", "choice"))
    shape = n, len(POLICIES), 8
    require(arrays["policies"].tolist() == list(POLICIES)
            and arrays["draws"].tolist() == [mix.draw(seed,b) for b in range((n+BATCH-1)//BATCH)]
            and g.shape == (*shape,length) and g.dtype == np.uint8 and g.max() <= 5
            and e.shape == s.shape == mask.shape == shape and mask.dtype == bool
            and e.dtype == s.dtype == np.float32
            and np.isfinite(e).all() and np.isfinite(s).all()
            and pick.dtype == np.uint8 and pick.shape == shape[:2], "invalid C7 archive")
    for v in (g,e):
        require((v[:,:,:4] == v[:,:1,:4]).all(), "protected attempts changed")
    for i in range(8):
        same = (g == g[:,:,i:i+1]).all(-1)
        first = np.where(same, e, np.inf).argmin(-1)
        require(np.array_equal(mask[:,:,i], first == i), "representative mismatch")
    require(np.array_equal(pick, np.where(mask, s, -np.inf).argmax(-1)), "reader choice mismatch")
    return g, pick


def replay(out, maze, x, y, seal):
    rows, choices, receipts = [], [], []
    timing = {k: [] for k in POLICIES}
    require([m["seed"] for m in seal["fits"]] == list(SEEDS), "wrong solver order")
    for model in seal["fits"]:
        seed = model["seed"]
        path = out/f"predictions-{seed}.npz"
        require(sha(path) == model["bank"], "saved predictions changed")
        with np.load(path,allow_pickle=False) as data:
            grids, choice = validate(data, seed, len(x), x.shape[1])
        require(mix.METRICS == roles_score.METRICS, "metric order")
        flags = mix.grade(maze, x, y, grids, choice[...,None])["flags"]
        dest = out/f"outcomes-{seed}.npz"
        np.savez_compressed(dest, flags=flags, choice=choice, policies=np.array(POLICIES),
                            metrics=np.array(roles_score.METRICS))
        receipts.append(dict(seed=seed,outcomes=sha(dest)))
        rows.append(flags)
        choices.append(choice)
        for k in POLICIES:
            timing[k].append(model["timing"]["live"][k]["ms_per_layout"]["total"])
    f, p = np.stack(rows), np.stack(choices)
    flags = {k: dict(choice=p[:,:,i], **{name:f[:,:,i,:,j] for j,name in enumerate(mix.METRICS)})
             for i,k in enumerate(POLICIES)}
    return roles_score.aggregate(flags, timing), receipts


def main(args):
    solver, benchmark = mix.solver, mix.benchmark
    selector_eval, follow, contrast = mix.selector_eval, mix.follow, mix.contrast
    started = time.monotonic()
    out, fit = args.out, args.fit
    require(not (out/"sealed.json").exists() and not list(out.glob("*.npz")),
            "new prediction folder required")
    info = solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import backbone
    from roles_live import corrected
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
    writers, parent = restore(args.parent)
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
                numpy=np.__version__),fits=[],policies=list(POLICIES),selector='local',parent=parent,
                draws="86000000 + 100000 * anchor + 100 * batch",
                timing="Synchronized device input to selected device output, excluding copies "
                "and grading. One inactive replay, then one warmup per policy per anchor. Timed "
                "order rotates by batch. Each arm regenerates both groups of four and synchronizes "
                "after each group. The second includes concatenation. Per-layout times charge "
                "final padding. Precompute readout lift once per anchor outside timing. All "
                "EBRs, local readers and final writers are resident.")
    for seed,source in zip(SEEDS,sources,strict=True):
        print("starting anchor",seed,flush=True)
        with torch.autocast("cuda",enabled=False):
            base = bases[seed]
            lift = roles_model.readout_lift(base.lm_head.weight.to(torch.bfloat16))
            arrays,timing = deploy(backbone,base,readers[seed],tokens,seed,writers,lift,
                                   parent["gain"],corrected)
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
    # First access to labels, after all three anchors and four arms are immutable.
    y = benchmark.field(args.test,"answer")
    summary,extra = replay(out,maze,x,y,frozen)
    require(sha(out/"sealed.json")==sealed,"prediction receipt changed")
    write(out/"aggregate.json",dict(**summary,deployment=frozen,sealed=sealed,details=extra,
                                    elapsed=time.monotonic()-started))
    print("verified C7 roles",sha(out/"aggregate.json"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("test","fit","out","parent"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--solvers",type=Path,nargs=3,required=True)
    p.add_argument("--digest",required=True)
    main(p.parse_args())
