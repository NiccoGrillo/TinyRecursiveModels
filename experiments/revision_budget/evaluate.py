"""Evaluate short and long revision fits on one common, fresh solver draw.

Deployed as a flat, hash-checked package on Isambard. Inference reuses the
unchanged revision implementation. Both arms share the same original eight.
"""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import revision_eval as base
from revision_eval import check, digest, read, save_json

HERE = Path(__file__).resolve().parent
N, BATCH, K = 16384, 16, 4
ARMS = ("paired", "private")
BUDGETS = (8000, 16000)
OLD = {17: ("9722100", "9722645"), 53: ("9722946", "9723224")}
DRAFTS = tuple(f"{arm}_{steps}" for steps in BUDGETS for arm in ARMS)
METHODS = (*DRAFTS, *base.WIDTHS)
SLOTS = 12 + K*len(DRAFTS)


def code():
    manifest = {}
    for line in (HERE/"hashes.txt").read_text().splitlines():
        sha, name = line.split("  ")
        check(name not in manifest and Path(name).name == name, "invalid manifest entry")
        manifest[name] = sha
    actual = {f.name: digest(f) for f in HERE.iterdir() if f.is_file() and f.name != "hashes.txt"}
    check(actual == manifest, "evaluation source drift")
    return actual


def fit_receipt(root, seed, arm, steps, job, expected):
    cfg = read(root/"config.json")
    done = read(root/"done.json")
    record = dict(job=job, config=digest(root/"config.json"), checkpoint=done["ema_sha"],
                  schedule=done["schedule_sha"], done=digest(root/"done.json"),
                  prefix=done["schedule_sha"] if steps == 8000 else done["prefix_sha"])
    if steps == 8000:
        check(record == expected["old"][str(seed)][arm], "wrong original fit")
    identity = dict(seed=seed, code=expected["code"][str(steps)], reader=base.READERS[seed],
                    cache={str(s): dict(job=j, sha=base.CACHE_SHA[s], source=base.signature(s))
                           for s, j in base.CACHES.items()})
    check(cfg["identity"] == identity and done["config"] == cfg
          and done["steps"] == cfg["steps"] == steps
          and done["seed"] == cfg["seed"] == seed and cfg["arm"] == done["arm"] == arm,
          "invalid revision checkpoint identity")
    check(record["prefix"] == expected["old"][str(seed)][arm]["schedule"]
          and (steps == 8000 or cfg["audit"] == job), "different first 8000 draws or audit")
    path = root/f"ema_{steps}.pt"
    check(digest(path) == record["checkpoint"], "wrong final EMA")
    return record, cfg, done["unique"], path


def restore(run, seed, long):
    expected = read(HERE/"expected.json")
    check(long.isdecimal() and len(set((*OLD[seed], long, run.name))) == 4, "training job collision")
    nets, fits = {}, {}
    short_cfg = {}
    for steps in BUDGETS:
        common = None
        for arm, original in zip(ARMS, OLD[seed], strict=True):
            job = original if steps == 8000 else long
            root = run.parent/job if steps == 8000 else run.parent/job/arm
            record, cfg, unique, path = fit_receipt(root, seed, arm, steps, job, expected)
            shared = ({k:v for k,v in cfg.items() if k != "arm"}, record["schedule"], unique)
            check(common is None or common == shared, "mismatched arms")
            common = shared
            # Only the schedule horizon, package and audit provenance can differ.
            identical = {k:cfg[k] for k in ("seed", "arm", "rounds", "batch", "ema", "warmup",
                                            "peak_lr", "parameters", "reserved", "train_groups",
                                            "diagnostic_ids")}
            check(identical == short_cfg.setdefault(arm, identical), "training settings differ")
            state = torch.load(path, weights_only=True, map_location="cpu")
            check(state["config"] == cfg and state["arm"] == arm and state["seed"] == seed and
                  state["step"] == steps and state["schedule_sha"] == record["schedule"],
                  "checkpoint metadata mismatch")
            net = base.Revision()
            net.load_state_dict(state["ema"], strict=True)
            check(sum(p.numel() for p in net.parameters()) == cfg["parameters"] == 137768,
                  "parameter count mismatch")
            name = f"{arm}_{steps}"
            nets[name] = net.cuda().eval().requires_grad_(False)
            fits[name] = record
    check(len({r["checkpoint"] for r in fits.values()}) == len(fits), "duplicate checkpoint")
    return nets, fits


def indices():
    ids = np.zeros((len(METHODS), 12), dtype=np.int16)
    ids[:, :8] = np.arange(8)
    for i, name in enumerate(METHODS):
        if name in base.WIDTHS:
            k = base.WIDTHS[name]
            ids[i, :k] = np.arange(k)
        else:
            ids[i, 8:] = 12 + K*i + np.arange(K)
    return ids


@torch.no_grad()
def parity_check(solver, reader, nets, tokens, draw, grids, p, decisions):
    """Native trajectory and standalone forward checks, including original order."""
    bank = base.source_bank(solver, tokens, draw, k=8)
    check(torch.equal(bank["grid"], grids[:, :8]) and torch.equal(bank["p"][:, :K], p),
          "literal width-eight histories differ from the cache routine")
    for i, name in enumerate((*DRAFTS, "width8")):
        arm = name.split("_")[0]
        models = {arm: nets[name]} if name in DRAFTS else {}
        returned, panel, choice, scores = base.execute(solver, reader, models, tokens, draw, arm)
        k = 12 if name in DRAFTS else 8
        cells = torch.as_tensor(indices()[i, :k], dtype=torch.long, device=tokens.device)
        target = grids[:, cells]
        check(torch.equal(target, panel) and torch.equal(choice, decisions["choice"][:, i])
              and torch.equal(scores, decisions["scores"][:, i, :k])
              and torch.equal(returned, target[torch.arange(len(tokens), device=tokens.device), choice]),
              f"standalone/shared mismatch for {name}")


@torch.no_grad()
def shared(solver, reader, nets, tokens, draw, parity=False):
    original, p = base.trajectories(solver, tokens, draw, 8, True)
    order = base.assignment(tokens, draw)
    ordinary = torch.cat((original, base.extra_four(solver, tokens, draw)), 1)
    edits, borrowed, absent = [], [], []
    choices, scores, new = [], [], []
    for name in METHODS:
        if name in base.WIDTHS:
            panel = ordinary[:, :base.WIDTHS[name]].contiguous()
        else:
            arm = name.split("_")[0]
            proposal = base.drafts({arm:nets[name]}, reader, tokens, original, p, order, arm)
            new.append(proposal)
            panel = torch.cat((original, proposal), 1)
            for out, value in zip((edits, borrowed, absent), base.attribution(original, order, proposal),
                                  strict=True):
                out.append(value)
        choice, values = base.rank(reader, tokens, panel)
        choices.append(choice)
        scores.append(torch.nn.functional.pad(values, (0, 12-panel.shape[1])))
    packed = dict(draw=torch.full((len(tokens),), draw, dtype=torch.int64, device=tokens.device),
                  order=order.byte(), choice=torch.stack(choices, 1).byte(),
                  scores=torch.stack(scores, 1).float(), edits=torch.stack(edits, 1),
                  borrowed=torch.stack(borrowed, 1), absent=torch.stack(absent, 1))
    grids = torch.cat((ordinary, *new), 1)
    check(torch.isfinite(p).all() and torch.isfinite(packed["scores"]).all(), "nonfinite observation")
    if parity:
        parity_check(solver, reader, nets, tokens, draw, grids, p, packed)
    return grids, packed


def archive(run, grids, decisions):
    check(grids.shape == (N, SLOTS, 900) and grids.dtype == np.uint8, "wrong draft count")
    np.savez_compressed(run/"private.npz", grids=grids, indices=indices())
    np.savez_compressed(run/"decisions.npz", **decisions)
    seals = dict(private_sha=digest(run/"private.npz"), choice_sha=digest(run/"decisions.npz"))
    save_json(run/"sealed.json", seals)
    return seals


def score_sealed(run, seals, path, test_sha, questions, scorer):
    check(read(run/"sealed.json") == seals and digest(run/"decisions.npz") == seals["choice_sha"]
          and digest(run/"private.npz") == seals["private_sha"], "changed decisions")
    check(digest(path) == test_sha, "changed test table")
    with np.load(run/"private.npz", allow_pickle=False) as raw:
        grids, ids = raw["grids"], raw["indices"]
    check(np.array_equal(ids, indices()), "changed indexing")
    flags = base.score(grids[None], questions, base.column(path, "answer"), scorer)
    local = base.local_flags(flags, ids)
    with np.load(run/"decisions.npz", allow_pickle=False) as raw:
        first = local["first"] == np.arange(12)
        winner = np.where(first, raw["scores"], -np.inf).argmax(-1)
        check(np.array_equal(winner, raw["choice"]), "inconsistent sealed decisions")
    np.savez_compressed(run/"groups.npz", **local)
    return digest(run/"groups.npz")


@torch.no_grad()
def main(data, run, readers, seed, long):
    check(seed in OLD and run.parent.name == str(seed), "expected jobs/SEED/JID")
    base.start(run, seed)
    start = time.monotonic()
    files = code()
    base.verify()
    from evaluators import maze_path
    source = read(HERE/"fresh.json")["test"]
    path = data/"test.csv"
    check((source["seed"], source["excludes"], source["rows"], source["sha256"]) ==
          (8058631, 267288, N, digest(path)), "wrong assessment population")
    check((base.N, base.BATCH, base.DEPTH, base.READS, base.K, base.RANGES["dev"]) ==
          (N, BATCH, 42, (18, 30, 42), K, (768, 1024)), "unexpected trajectory configuration")
    nets, fits = restore(run, seed, long)
    solver = base.load_base(data, seed).cuda().eval()
    with torch.enable_grad():
        base.prime(solver)
    reader = base.frozen(readers, seed)
    dev = base.table(data, "dev", "question")[768:784]
    shared(solver, reader, nets, dev, 130000000+1000000*seed, parity=True)
    print("verified development parity", seed)
    questions = base.column(path, "question")
    x = torch.as_tensor(questions, dtype=torch.long, device="cuda")
    grids = np.empty((N, SLOTS, 900), dtype=np.uint8)
    records = []
    for i in range(0, N, BATCH):
        draw = 131000000 + 1000000*seed + 100*(i//BATCH)
        panel, decisions = shared(solver, reader, nets, x[i:i+BATCH], draw, parity=i == 0)
        grids[i:i+BATCH] = panel.cpu().numpy()
        records.append({k:v.cpu().numpy() for k,v in decisions.items()})
        if i == 0 or (i+BATCH)%1024 == 0:
            print("recorded", i+BATCH, round(time.monotonic()-start, 2))
    seals = archive(run, grids, {k:np.concatenate([r[k] for r in records]) for k in records[0]})
    del grids, records
    print("sealed", seals)
    groups_sha = score_sealed(run, seals, path, source["sha256"], questions, maze_path)
    save_json(run/"evaluation.json", dict(seed=seed, n=N, batch=BATCH, methods=METHODS,
              source=source, fits=fits, code=files, seconds=time.monotonic()-start,
              peak_bytes=torch.cuda.max_memory_allocated(), parity=["development", "test_first"],
              groups_sha=groups_sha, **seals))
    print("completed", seed, groups_sha)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:4]), int(sys.argv[4]), sys.argv[5])
