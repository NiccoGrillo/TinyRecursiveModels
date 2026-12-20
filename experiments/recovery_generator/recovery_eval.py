"""Frozen, paired test of early input priors. Run only on a fresh test root.

python -u recovery_eval.py DATA RUN SEED first|last PAIRED SINGLE PRIVATE

RUN and the three numeric training job IDs are siblings. Persist all test
decisions before loading this shard's reference answers. Hindsight analysis
is a different procedure, on development data only.
"""
import copy
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from backbone import energy, fresh, step
from feedback import strict, verify
from io_utils import digest, save_json, sources, start, table
from metrics import score
from pg_cache import embeddings, key, RANGES, signature, source_bank
from pg_eval import (BATCH, HALF, FIXED, REPLAYS, check, first_wave, merge,
                     mixed_reader, read, read_panel, test_column)
from pg_model import cycle
from pg_rollout import READERS
from prior import ARMS, DEPTH, K, OBSERVE, RELEASE, ROLES, STEPS
from recovery import (Start, Outcome, build, condition, count, finish, grade,
                      logits, observe, propose, totals, unpack)


HERE = Path(__file__).resolve().parent
CLI = ("paired", "single", "private")
PACKED = ("simultaneous", "parallel_private")
METHODS = (*ARMS, *REPLAYS, *FIXED, *PACKED)
TIMED = (*ARMS, *FIXED, *PACKED)
NOISE = ("tail_noise", "fresh_noise")
EXTRA = ("pg_eval.py", "metrics.py", "recovery_eval.py")
EXPECTED = "042b968e8853da0b0b49c51ca65f9ac62730bdbe31042b69a5e48f9491d14255"


def code():
    return {**sources(), **{f: digest(HERE/f) for f in ("fresh.json", "evaluate.slurm")}}


def restore(data, run, seed, jobs):
    """Verify final EMAs and an identical training sample, order and solver."""
    check(len(jobs) == len(set(jobs)) == len(CLI), "expected three separate fits")
    base, reader, template = build(data, seed)
    frozen = sources()
    for name in EXTRA:
        frozen.pop(name)
    source = signature(seed)
    networks, provenance = {}, {}
    common = None
    for arm, job in zip(CLI, jobs, strict=True):
        check(job.isdecimal() and job != run.name, "expected numeric fit directory")
        root = run.parent/job
        cfg, done = read(root/"config.json"), read(root/"done.json")
        ident = cfg["identity"]
        check(done["config"] == cfg and done["seed"] == cfg["seed"] == seed and
              done["arm"] == cfg["arm"] == arm and done["steps"] == cfg["steps"] == STEPS,
              "inconsistent fitted model")
        check(ident["source"] == source and ident["reader"] == READERS[seed] and
              ident["code"] == frozen, "training dependency changed")
        shared = ({k:v for k,v in cfg.items() if k != "arm"}, done["schedule_sha"], done["unique"])
        if common is not None:
            check(shared == common, "unmatched draw, cache or audit")
        common = shared
        path = root/f"ema_{STEPS}.pt"
        check(digest(path) == done["ema_sha"], "wrong final EMA")
        state = torch.load(path, weights_only=True, map_location="cpu")
        check(state["config"] == cfg and state["arm"] == arm and state["seed"] == seed and
              state["step"] == STEPS and state["schedule_sha"] == done["schedule_sha"],
              "wrong embedded fit receipt")
        model = copy.deepcopy(template).eval().requires_grad_(False)
        model.load_state_dict(state["ema"], strict=True)
        networks[arm] = model
        provenance[arm] = dict(job=job, checkpoint=done["ema_sha"], schedule=done["schedule_sha"],
                               cache=ident["cache_sha"], config=digest(root/"config.json"))
    return base.eval(), reader.eval(), networks, provenance


def ordinary(base, tokens, z, draw, m):
    """m continuations, 4-m fresh starts. Match both noise resets in recovery."""
    check(0 <= m <= K, "invalid continuation count")
    torch.cuda.manual_seed(draw)
    x = embeddings(base, tokens, K)
    if m < K:
        new = fresh(base, x)
        j = m*len(tokens)
        z = torch.cat((z[:j], new[j:]))
    torch.cuda.manual_seed(draw+7)
    for _ in range(OBSERVE):
        z = step(base, z, x)
    torch.cuda.manual_seed(draw+8)
    for _ in range(OBSERVE, DEPTH):
        z = step(base, z, x)
    return Outcome(unpack(base.decode(z).argmax(-1).byte()), unpack(energy(base, z, x)), [])


@dataclass
class Panel:
    grid: torch.Tensor
    values: torch.Tensor
    m: int = 0
    initial: Start | None = None
    action: torch.Tensor | None = None
    delta: torch.Tensor | None = None


def packed_width(base, tokens, draw, net=None):
    """Execute eight starts together in 42 steps, optionally adapting four.

    Both paths use the same wide kernels and random draws. No earlier wave
    exists. The private network gets its own observations in both slots.
    """
    torch.cuda.manual_seed(draw)
    x = embeddings(base, tokens, 2*K)
    z = fresh(base, x)
    n = len(tokens)
    j = K*n
    history = []
    torch.cuda.manual_seed(draw+7)
    for t in range(1, OBSERVE+1):
        z = step(base, z, x)
        if net is not None:
            if t in (2,4,6):
                history.append(logits(base, z[j:]).exp())
            if t == 4:
                lag = unpack(z[j:])
    initial = action = delta = None
    temporary = x
    if net is not None:
        torch.cuda.manual_seed(draw+6)
        edges = cycle(torch.rand(n, K, device=x.device).argsort(1))
        roles = torch.randn(n, K, ROLES, device=x.device)
        initial = Start(x[j:], z[j:], lag, torch.stack(history, -2), edges, roles, draw)
        op = propose(net, initial, initial.own, "private")
        action, delta = op.logits.argmax(-1), op.select()
        temporary = torch.cat((x[:j], condition(initial.x, delta)))
    torch.cuda.manual_seed(draw+8)
    for t in range(OBSERVE+1, DEPTH+1):
        z = step(base, z, temporary if t <= RELEASE else x)
    def unpack_wide(a):
        return a.unflatten(0, (2*K, n)).transpose(0, 1).contiguous()
    return Panel(unpack_wide(base.decode(z).argmax(-1).byte()),
                 unpack_wide(energy(base, z, x)), 0, initial, action, delta)


def learned(base, nets, initial, bank, name):
    arm = name if name in ARMS else "paired"
    mode = "policy" if name in ARMS else {"without": "private"}.get(name, name)
    records = initial.own if arm == "private" else bank["p"]
    op = propose(nets[arm], initial, records, arm, mode=mode)
    action, delta = op.logits.argmax(-1), op.select()
    out = finish(base, initial, delta)
    return Panel(*merge(bank, out.grid, out.energy), 0, initial, action, delta)


def execute(base, nets, x, draw, name):
    """Standalone execution for timing. No cached trajectories or extra tails."""
    if name in PACKED:
        return packed_width(base, x, draw+40, nets["private"] if name == PACKED[1] else None)
    bank = first_wave(base, x, draw, collect=name in ("paired", "single"))
    if name in FIXED:
        m = FIXED.index(name)
        out = ordinary(base, x, bank["z"], draw+20, m)
        return Panel(*merge(bank, out.grid, out.energy), m)
    check(name in ARMS, "unknown deployed method")
    return learned(base, nets, observe(base, x, draw+20), bank, name)


@torch.no_grad()
def timing(base, reader, nets, dev, seed):
    """End to end with data resident. Include the reader, choice and output."""
    def call(name, i):
        x = dev[i*BATCH:(i+1)*BATCH]
        draw = 85100000+seed*100000+100*i
        p = execute(base, nets, x, draw, name)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decision = read_panel(reader, x, p.grid, p.values, p.m)
        return p.grid[torch.arange(len(x), device=x.device), decision.choose()]
    for name in TIMED:
        call(name, 0)
    torch.cuda.synchronize()
    measured = {name: dict(seconds=[], extra_bytes=[]) for name in TIMED}
    for i in range(12):
        j = i % len(TIMED)
        for name in TIMED[j:]+TIMED[:j]:
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            tic = time.monotonic()
            call(name, i)
            torch.cuda.synchronize()
            measured[name]["seconds"].append(time.monotonic()-tic)
            measured[name]["extra_bytes"].append(torch.cuda.max_memory_allocated()-allocated)
    return measured


def interventions(p):
    if p.initial is None:
        blank = torch.zeros_like(p.values[:,K:])
        return blank.to(torch.int8)-1, blank, blank.byte()
    x = p.initial.x
    moved = unpack(condition(x, p.delta).float()-x.float())
    support = (moved != 0).any(-1).sum(-1)
    rms = moved.square().mean((-1,-2)).sqrt()
    check((support <= (8*moved.size(-2)+99)//100).all() and
          not ((p.action == 0) & (support > 0)).any(), "cast changed support")
    return p.action.to(torch.int8), rms, support.byte()


def record(reader, x, p, parity):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dec = read_panel(reader, x, p.grid, p.values, p.m)
        if parity and p.m in (0, K):
            ref = mixed_reader(reader, x, p.grid, p.values, p.m)
            check(torch.equal(ref.score, dec.score) and torch.equal(ref.keep, dec.keep),
                  "mixed reader adapter mismatch")
    check(torch.isfinite(dec.score).all() and torch.isfinite(p.values).all(), "nonfinite scores")
    return (p.grid, p.values, dec.score, dec.keep, dec.choose().byte(), *interventions(p))


@torch.no_grad()
def panels(base, reader, nets, x, draw, parity):
    """Share only invariant calculations across matched execution policies."""
    bank = first_wave(base, x, draw)
    initial = observe(base, x, draw+20)
    native = finish(base, initial, None)
    continued = ordinary(base, x, bank["z"], draw+20, K)
    if parity:
        replay = source_bank(base, x, draw)
        check(all(torch.equal(v, bank[n]) for n,v in replay.items()), "source replay")
        null = finish(base, initial, torch.zeros_like(unpack(initial.x)).float())
        check(torch.equal(null.grid, native.grid) and torch.equal(null.energy, native.energy),
              "identity is not the native tail")
    rows = []
    for name in METHODS:
        if name in FIXED:
            m = FIXED.index(name)
            grid = torch.cat((continued.grid[:,:m], native.grid[:,m:]), 1)
            e = torch.cat((continued.energy[:,:m], native.energy[:,m:]), 1)
            p = Panel(*merge(bank, grid, e), m)
        elif name in PACKED:
            p = execute(base, nets, x, draw, name)
        else:
            p = learned(base, nets, initial, bank, name)
        if parity and name in TIMED and name not in PACKED:
            direct = execute(base, nets, x, draw, name)
            check(direct.m == p.m and torch.equal(direct.grid, p.grid) and
                  torch.equal(direct.values, p.values), f"standalone {name} differs")
            if p.action is not None:
                check(torch.equal(direct.action, p.action) and torch.equal(direct.delta, p.delta),
                      "different greedy action")
            del direct
        row = record(reader, x, p, parity)
        if name == PACKED[1]:
            check(all(torch.equal(row[c][:,:K], rows[-1][c][:,:K]) for c in (0,1)),
                  "parallel sources changed")
        if p.action is not None:
            # Every zero write, including a rounded-away active field, must
            # reproduce the matched worker under the appropriate noise draw.
            ref_grid, ref_e = ((rows[-1][0][:,K:], rows[-1][1][:,K:])
                               if name == PACKED[1] else (native.grid, native.energy))
            changed = (p.grid[:,K:] != ref_grid).any(-1) | (p.values[:,K:] != ref_e)
            check(not (changed & (row[-1] == 0)).any(), "zero write changed a worker")
        rows.append(row)
        del p
    names = ("grids", "energy", "scores", "keep", "winner", "action", "rms", "support")
    result = {k: torch.stack(v, dim=1).cpu().numpy()
              for k,v in zip(names, zip(*rows, strict=True), strict=True)}
    result["edges"] = initial.edges.byte().cpu().numpy()
    return result


@torch.no_grad()
def development_batch(base, reader, nets, x, y, source_draw, draw, extra):
    """Compare hindsight across equally many outcomes, only on development.

    All policies share the four sources and four native recipients. Two extra
    tails for each recipient give three choices. Each noise-only control takes
    action zero by convention. Its only purpose here is the 81-plan ceiling.
    """
    bank = source_bank(base, x, source_draw)
    bank.update(x=x, y=y, valid=strict(x, y, bank["grid"].transpose(0,1)[None])[0].T)
    initial = observe(base, x, draw)
    native = finish(base, initial, None)
    out = {}
    for arm in ARMS:
        op = propose(nets[arm], initial, bank["p"], arm)
        choices = [native, *(finish(base, initial, op.fields[:,:,j]) for j in range(2))]
        out[arm] = count(bank, choices, grade(reader, bank, initial, op, choices))
    # One competitor uses the same step-6 state but independent later noise.
    # The other also resamples the first six steps and starting state. Pair
    # their later noise with each other. No network can inspect these runs.
    default = SimpleNamespace(logits=initial.x.new_zeros((len(x), K, 3)))
    alternatives = (extra, extra+20)
    for name in NOISE:
        choices = [native]
        for key2 in alternatives:
            if name == "tail_noise":
                choices.append(finish(base, replace(initial, draw=key2), None))
            else:
                choices.append(ordinary(base, x, initial.z, key2, 0))
        out[name] = count(bank, choices, grade(reader, bank, initial, default, choices))
    return out


@torch.no_grad()
def diagnostic(base, reader, nets, dev, y, seed):
    """Recreate the final development snapshot. Never run this on test."""
    lo, hi = RANGES["dev"]
    check(len(dev) == len(y) == hi-lo == 256, "expected the registered dev cohort")
    events = {name: [] for name in (*ARMS, *NOISE)}
    for i in range(0, len(dev), BATCH):
        counts = development_batch(base, reader, nets, dev[i:i+BATCH], y[i:i+BATCH],
            key(seed, "dev", lo+i), 48140000+10*i, 90100000+seed*100000+100*(i//BATCH))
        for name, row in counts.items():
            events[name].append(row)
    return dict(dev={name: totals(torch.stack(rows).sum(0)) for name,rows in events.items()})


@torch.no_grad()
def evaluate(data, run, seed, part, jobs):
    check(seed in READERS and part in ("first", "last"), "invalid evaluation shard")
    start(run, seed)
    verify()
    from evaluators import maze_path
    source = data/"test.csv"
    config = read(HERE/"fresh.json")["test"]
    check(config["rows"] == 2*HALF and digest(source) == config["sha256"] == EXPECTED,
          "unregistered fresh sample")
    base, reader, nets, provenance = restore(data, run, seed, jobs)
    times = diag = None
    if part == "first":
        lo, hi = RANGES["dev"]
        dev = table(data, "dev", "question")[lo:hi]
        times = timing(base, reader, nets, dev, seed)
        diag = diagnostic(base, reader, nets, dev, table(data, "dev", "answer")[lo:hi], seed)
        for name, info in provenance.items():
            previous = read(run.parent/info["job"]/"done.json")["development"][str(STEPS)]["dev"]
            check(previous == diag["dev"][name], "last EMA did not reproduce dev")
        print("verified last development and timing", seed)
    offset = 0 if part == "first" else HALF
    x = test_column(source, offset, "question")
    tic = time.monotonic()
    collected = []
    for i in range(0, HALF, BATCH):
        draw = 101000000+seed*100000+100*((offset+i)//BATCH)
        records = panels(base, reader, nets, torch.as_tensor(x[i:i+BATCH], device="cuda").long(),
                         draw, i == 0)
        collected.append(records)
        if i == 0 or (i+BATCH) % 512 == 0:
            print("recorded", seed, part, i+BATCH, round(time.monotonic()-tic, 2))
    packed = {k: np.concatenate([r[k] for r in collected]) for k in collected[0]}
    del collected
    grids = packed.pop("grids")
    file = run/"private.npz"
    np.savez_compressed(file, grids=grids)
    # Commit private predictions and public decision receipts before querying
    # the test answer column or running the scorer on any test nomination.
    choices = run/"decisions.npz"
    np.savez_compressed(choices, **packed)
    private_sha, decisions_sha = digest(file), digest(choices)
    labels = test_column(source, offset, "answer")
    flags = score(grids.transpose(1,0,2,3), x, labels, maze_path)
    for k, f in flags.items():
        packed[k] = f.transpose(1,0,2)
    packed["layout"] = np.arange(offset, offset+HALF)
    outcome = run/"groups.npz"
    np.savez_compressed(outcome, **packed)
    metadata = dict(seed=seed, part=part, start=offset, n=HALF, methods=METHODS,
                    source=config, fits=provenance, batch=BATCH, timing=times, diagnostic=diag,
                    seconds=time.monotonic()-tic, choice_sha=decisions_sha, private_sha=private_sha,
                    groups_sha=digest(outcome), code=code())
    save_json(run/"evaluation.json", metadata)
    print("complete", seed, part, metadata["groups_sha"])


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:])
