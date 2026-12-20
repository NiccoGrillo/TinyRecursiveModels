"""Independent evaluation only. Never invoked by cache, audit or train.

python -u pg_eval.py DATA RUN SEED first|last PAIRED_JOB SINGLE_JOB NONE_JOB

The test root has the original base and reader assets, a new test.csv and
the original dev.csv for timing. Private complete predictions stay on the
cluster. Every choice in a shard is frozen before opening the answer column.
"""
import csv
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from backbone import ALPHABET, fresh, step, energy
from budget import visible
from feedback import verify
from io_utils import digest, save_json, start, table
from metrics import score
from models.losses import log_stablemax
from pg_cache import DEPTH, READS, SOURCES, RANGES, signature, source_bank, embeddings
from pg_model import ARMS, STEPS
from pg_rollout import models, generate, READERS
from reader import Decision, representatives


HERE = Path(__file__).resolve().parent
REPLAYS = ("left", "right", "without", "displace")
FIXED = tuple(f"fixed_{i}" for i in range(5))
METHODS = ARMS + REPLAYS + FIXED
HALF, BATCH = 8192, 16


def read(path):
    return json.loads(path.read_text())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def restore(data, run, seed, jobs):
    base, reader, template = models(data, seed)
    if len(set(jobs)) != len(ARMS):
        raise ValueError("one distinct final fit per arm")
    signature0 = signature(seed)
    networks, record = {}, {}
    common = None
    for arm, job in zip(ARMS, jobs, strict=True):
        if not job.isdecimal():
            raise ValueError("use a numeric job directory")
        root = run.parent / job
        config, done = read(root / "config.json"), read(root / "done.json")
        ckpt = root / f"ema_{STEPS}.pt"
        check(done["config"] == config and done["arm"] == config["arm"] == arm and
              done["seed"] == config["solver_seed"] == seed and
              config["steps"] == done["steps"] == STEPS, "inconsistent fitted model")
        ident = config["identity"]
        check(ident["source"] == signature0 and ident["reader"] == READERS[seed],
              "base or reader changed")
        for f in ("pg_model.py", "pg_rollout.py", "reader.py", "history.py",
                  "budget.py", "LOCK.md"):
            check(ident["code"][f] == digest(HERE/f), f"training source mismatch: {f}")
        check(digest(ckpt) == done["ema_sha"], "checkpoint digest mismatch")
        raw = torch.load(ckpt, weights_only=True, map_location="cpu")
        check(raw["config"] == config and raw["arm"] == arm and raw["step"] == STEPS and
              raw["seed"] == seed and raw["schedule_sha"] == done["schedule_sha"],
              "incorrect checkpoint contents")
        paired = (config["cache_sha"], done["schedule_sha"], ident["bank"])
        if common is not None:
            check(paired == common, "unmatched bank or training schedule")
        common = paired
        import copy
        net = copy.deepcopy(template).eval().requires_grad_(False)
        net.load_state_dict(raw["ema"], strict=True)
        networks[arm] = net
        record[arm] = dict(job=job, checkpoint=done["ema_sha"], schedule=done["schedule_sha"],
                           cache=config["cache_sha"], config=digest(root/"config.json"))
    return base, reader, networks, record


def test_column(path, offset, name):
    codes = bytes((ALPHABET.find(chr(i))+1 for i in range(256)))
    with path.open(newline="") as f:
        it = itertools.islice(csv.DictReader(f), offset, offset+HALF)
        flat = b"".join(row[name].encode("ascii") for row in it).translate(codes)
    values = np.frombuffer(flat, np.uint8).reshape(HALF, 900)
    check(values.min() >= 1 and values.max() <= len(ALPHABET), "unknown symbol")
    return values.copy()


def first_wave(base, tokens, draw, k=SOURCES, collect=True):
    """Keep terminal states internally to allow a fixed continuation policy."""
    torch.cuda.manual_seed(draw)
    x = embeddings(base, tokens, k)
    z = fresh(base, x)
    history = []
    for t in range(1, DEPTH+1):
        z = step(base, z, x)
        if collect and t in READS:
            history.append(log_stablemax(base.decode(z).double(), -1).exp().half())
    def unpack(a):
        return a.unflatten(0, (k, len(tokens))).transpose(0, 1).contiguous()
    return dict(p=unpack(torch.stack(history, -2)) if collect else None,
                grid=unpack(base.decode(z).argmax(-1).byte()),
                energy=unpack(energy(base, z, x)), z=z)


def ordinary(base, tokens, z, draw, m):
    """Continue the first m workers, using fresh starts for the rest."""
    torch.cuda.manual_seed(draw)
    x = embeddings(base, tokens, SOURCES)
    if m < SOURCES:
        new = fresh(base, x)
        k = m*len(tokens)
        z = torch.cat((z[:k], new[k:]))
    torch.cuda.manual_seed(draw+7)
    for _ in range(DEPTH):
        z = step(base, z, x)
    def unpack(a):
        return a.unflatten(0, (SOURCES, len(tokens))).transpose(0, 1).contiguous()
    return unpack(base.decode(z).argmax(-1).byte()), unpack(energy(base, z, x))


def read_panel(reader, x, grid, e, m=0):
    """Read eight intact answers, with clock 84 only on continued attempts.

    Mixed clocks are the same independent private scoring map as budget.visible.
    No other candidate, including an unseen later time, can supply a feature.
    """
    if m in (0, 4):
        return visible(reader, x, grid, e, 8 if m == 0 else 4, 42 if m == 0 else 84)
    return mixed_reader(reader, x, grid, e, m)


def mixed_reader(reader, x, grid, e, m):
    b, k, l = grid.shape
    check(reader.arm == "private" and k == 8 and 0 <= m <= 4, "bad private panel")
    src = reader.symbols[x.long()]
    one = reader.symbols[grid.long()]
    counts = one.sum(2)-src.sum(1, keepdim=True)
    a, broadcast = reader.context(one, k, "private")
    h = torch.cat((src[:,None].expand_as(one), one, a, broadcast), -1)
    h = reader.stem(h.reshape(b*k, *reader.shape, -1).movedim(-1, 1))
    local = reader.local(reader.blocks(h)).flatten(2).float()
    pooled = torch.cat((local.mean(2), local.amax(2), local.amin(2)), 1).reshape(b, k, -1)
    index = torch.arange(k, device=grid.device)
    clock = reader.clock[((index >= 4) & (index < 4+m)).long()][None].expand(b,-1,-1)
    normalized = (e.float()-600)/40
    features = torch.cat((pooled, clock, normalized[...,None], counts/math.sqrt(l)), -1)
    logit = reader.confidence(features).squeeze(-1).float()
    extent = (counts*reader.frequency).sum(-1)
    s = logit+extent-F.softplus(reader.cost)*normalized
    return Decision(s, logit, extent, representatives(grid, e))


def policy(base, nets, x, source, draw, method):
    if method in FIXED:
        m = FIXED.index(method)
        g, e = ordinary(base, x, source["z"], draw, m)
        return g, e, m, None
    arm = method if method in ARMS else "paired"
    mode = "policy" if method in ARMS else {"without": "none"}.get(method, method)
    out = generate(base, nets[arm], x, source["p"], draw, arm, mode=mode)
    return out.g, out.e, 0, out


def merge(source, g, e):
    return torch.cat((source["grid"], g), 1), torch.cat((source["energy"], e), 1)


@torch.no_grad()
def timing(base, reader, nets, dev, seed):
    """Run each full method without reusing any other policy's first wave."""
    names = (*ARMS, *FIXED, "simultaneous")
    def call(name, i):
        x = dev[i*BATCH:(i+1)*BATCH]
        draw = 81000000+seed*1000+100*i
        if name == "simultaneous":
            result = first_wave(base, x, draw, k=8, collect=False)
            grid, e, m = result["grid"], result["energy"], 0
        else:
            source = first_wave(base, x, draw, collect=name not in FIXED)
            g, energy2, m, _ = policy(base, nets, x, source, draw+20, name)
            grid, e = merge(source, g, energy2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decision = read_panel(reader, x, grid, e, m)
        return grid[torch.arange(len(x), device=x.device), decision.choose()]
    for name in names:
        call(name, 0)
    torch.cuda.synchronize()
    measured = {name: dict(seconds=[], extra_bytes=[]) for name in names}
    for i in range(12):
        j = i % len(names)
        for name in names[j:]+names[:j]:
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            t = time.monotonic()
            call(name, i)
            torch.cuda.synchronize()
            measured[name]["seconds"].append(time.monotonic()-t)
            measured[name]["extra_bytes"].append(torch.cuda.max_memory_allocated()-allocated)
    return measured


@torch.no_grad()
def panels(base, reader, nets, x, draw, parity):
    bank = first_wave(base, x, draw)
    if parity:
        replay = source_bank(base, x, draw)
        check(all(torch.equal(v, bank[n]) for n, v in replay.items()), "source replay")
    rows = []
    edges = None
    for name in METHODS:
        g, e, m, out = policy(base, nets, x, bank, draw+20, name)
        if out is None:
            action = torch.full_like(e, -1, dtype=torch.int8)
            rms = torch.zeros_like(e)
        else:
            if edges is None:
                edges = out.edges
            check(torch.equal(edges, out.edges), "source assignment mismatch")
            action, rms = out.op.action.to(torch.int8), out.delta
        grid, values = merge(bank, g, e)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dec = read_panel(reader, x, grid, values, m)
            if parity and m in (0, 4):
                ref = mixed_reader(reader, x, grid, values, m)
                check(torch.equal(ref.score, dec.score) and torch.equal(ref.keep, dec.keep),
                      "mixed reader adapter mismatch")
        check(torch.isfinite(dec.score).all() and torch.isfinite(values).all(), "nonfinite score")
        rows.append((grid, values, dec.score, dec.keep, dec.choose().byte(), action, rms))
    if parity:
        off = generate(base, nets["paired"], x, bank["p"], draw+20, "paired", mode="off")
        fresh_row, continued = rows[METHODS.index("fixed_0")], rows[METHODS.index("fixed_4")]
        check(torch.equal(off.g, fresh_row[0][:,4:]) and torch.equal(off.e, fresh_row[1][:,4:]),
              "ordinary twins differ")
        for m in range(1, 4):
            row = rows[METHODS.index(FIXED[m])]
            for col in (0, 1):
                expected = torch.cat((continued[col][:,:4+m], fresh_row[col][:,4+m:]), 1)
                check(torch.equal(row[col], expected), "ordinary mixture replay mismatch")
    names = ("grids", "energy", "scores", "keep", "winner", "action", "rms")
    result = {k: torch.stack(v, dim=1).cpu().numpy()
              for k, v in zip(names, zip(*rows, strict=True), strict=True)}
    result["edges"] = edges.byte().cpu().numpy()
    return result


@torch.no_grad()
def evaluate(data, run, seed, part, jobs):
    check(seed in READERS and part in ("first", "last"), "invalid evaluation shard")
    start(run, seed)
    verify()
    from evaluators import maze_path
    source = data / "test.csv"
    config = read(HERE / "fresh.json")["test"]
    check(config["rows"] == 2*HALF and digest(source) == config["sha256"], "new test split")
    base, reader, nets, provenance = restore(data, run, seed, jobs)
    offset = 0 if part == "first" else HALF
    x = test_column(source, offset, "question")
    times = None
    if part == "first":
        lo, hi = RANGES["dev"]
        times = timing(base, reader, nets, table(data, "dev", "question")[lo:hi], seed)
    tic = time.monotonic()
    collected = []
    for i in range(0, HALF, BATCH):
        key = 92000000+seed*100000+100*((offset+i)//BATCH)
        records = panels(base, reader, nets, torch.as_tensor(x[i:i+BATCH], device="cuda").long(),
                         key, i == 0)
        collected.append(records)
        if i == 0 or (i+BATCH) % 512 == 0:
            print("recorded", seed, part, i+BATCH, round(time.monotonic()-tic, 2))
    packed = {k: np.concatenate([r[k] for r in collected]) for k in collected[0]}
    del collected
    grids = packed.pop("grids")
    file = run / "private.npz"
    np.savez_compressed(file, grids=grids)
    # Persist the choices before processing any answer for this shard.
    choices = run / "decisions.npz"
    np.savez_compressed(choices, **packed)
    decisions_sha = digest(choices)
    labels = test_column(source, offset, "answer")
    flags = score(grids.transpose(1,0,2,3), x, labels, maze_path)
    for k, f in flags.items():
        packed[k] = f.transpose(1,0,2)
    packed["layout"] = np.arange(offset, offset+HALF)
    outcome = run / "groups.npz"
    np.savez_compressed(outcome, **packed)
    metadata = dict(seed=seed, part=part, start=offset, n=HALF, methods=METHODS,
                    source=config, fits=provenance, batch=BATCH, timing=times,
                    seconds=time.monotonic()-tic, choice_sha=decisions_sha, private_sha=digest(file),
                    groups_sha=digest(outcome), code={p.name: digest(p) for p in sorted(
                        [*HERE.glob("*.py"), HERE/"fresh.json", HERE/"LOCK.md", HERE/"validation.json"])})
    save_json(run / "evaluation.json", metadata)
    print("complete", seed, part, metadata["groups_sha"])


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:])
