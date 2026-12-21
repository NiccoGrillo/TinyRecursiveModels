"""Frozen, independently timed EBR methods on all 1,000 Maze-Hard test mazes.

Stage as a flat directory with maze_stage.py before invoking on one GH200.
All returned grids are sealed before the answer column is decoded or scored.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from ..allocation_frontier import paths
    from ..live_budget import adaptive as adapt
    from ..marginal_value import priority
    from ..native_comparison import confidence
    from ..source_diversity import engine
else:
    import adaptive as adapt
    import confidence
    import engine
    import paths
    import priority

HERE = Path(__file__).resolve().parent
TEST = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"
ENERGY = "63d7f2de8575afed4aec7babb31867fbfe2759da62a58375cec1ea9a9e284db3"
DATASET = "sapientinc/maze-30x30-hard-1k@549754de3d67eebe57b6b22c7d226b9412d55b07"
N, BATCH, START = 1000, 16, 612218
STREAMS = {17: 212000017, 53: 212000053}
SEEDS = tuple(STREAMS)
METRICS = ("exact", "shortest", "strict")
FIRST = "first_of_five"
RELEASE = "Public EBR, 50,000 training updates on 1,000 mazes."
CONTINUED = "Public EBR plus 12,000 updates on additional generated training mazes."
READER = " A separate reader trained for 9,600 updates on 16,384 extra mazes."
ENERGY_RULE = "Return the lowest-energy final grid."


@dataclass(frozen=True)
class Method:
    id: str
    name: str
    training: str
    rule: str
    starts: int
    depth: int
    candidates: int


METHODS = (
    Method("release_one", "Public EBR · one start", RELEASE,
           "One independently run trajectory. Return its final grid.", 1, 336, 1),
    Method("release_five", "Public EBR · five starts", RELEASE, ENERGY_RULE, 5, 336, 5),
    Method("release_energy", "Public EBR · final energy", RELEASE, ENERGY_RULE, 8, 168, 8),
    Method("release_full", "Public EBR · reader", RELEASE + READER,
           "Rank all grids at steps 42, 84 and 168.", 8, 168, 24),
    Method("continued_five", "Continued EBR · five starts", CONTINUED, ENERGY_RULE, 5, 336, 5),
    Method("continued_energy", "Continued EBR · final energy", CONTINUED, ENERGY_RULE, 8, 168, 8),
    Method("continued_archive", "Continued EBR · energy across depths", CONTINUED,
           "Choose the lowest-energy grid across steps 42, 84 and 168.", 8, 168, 24),
    Method("continued_mode", "Continued EBR · most frequent grid", CONTINUED,
           "Most common grid across steps 42, 84 and 168. Break ties by mean confidence on input spaces, then order.",
           8, 168, 24),
    Method("continued_full", "Continued EBR · full reader", CONTINUED + READER,
           "Rank all grids at steps 42, 84 and 168.", 8, 168, 24),
    Method("continued_energy42", "Continued EBR · early energy", CONTINUED, ENERGY_RULE, 8, 42, 8),
    Method("continued_short", "Continued EBR · early reader", CONTINUED + READER,
           "Rank eight final grids at step 42.", 8, 42, 8),
    Method("continued_gain", "Continued EBR · selective depth",
           CONTINUED + READER + " Frozen improvement forecasts reuse the reader training mazes.",
           "After step 42, extend five of sixteen mazes to 168 steps by expected net repair. "
           "The last eight real rows get two extensions. Rank eight or 24 grids.", 8, 168, 24),
    Method("mixed", "Continued + public EBR", CONTINUED + READER,
           "One continued copy makes four attempts and the unmodified public solver makes four. "
           "Rank all eight at step 42, filtering duplicates within each group.", 8, 42, 8),
    Method("two", "Two continued EBR copies", CONTINUED + READER,
           "Each of two independently continued copies makes four attempts. Rank all eight at step 42, "
           "filtering duplicates within each group.", 8, 42, 8),
)
IDS = tuple(m.id for m in METHODS)
PAIRS = (
    ("release_five", "release_one"), ("continued_five", "release_five"),
    ("release_full", "release_energy"), ("continued_energy", "release_energy"),
    ("continued_full", "release_full"), ("continued_full", "continued_energy"),
    ("continued_full", "continued_archive"), ("continued_full", "continued_mode"),
    ("continued_short", "continued_energy42"), ("continued_gain", "continued_full"),
    ("continued_gain", "continued_short"), ("mixed", "two"), ("mixed", "continued_short"),
    ("continued_full", "release_five"), ("continued_short", "release_one"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def field(path, key):
    """Read ASCII tokens in the original file order. No sorting or augmentation."""
    require(key in ("question", "answer"), "invalid Maze field")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == TEST, "wrong official Maze test file")
    alphabet = "# SGo"
    with path.open(newline="") as src:
        items = [row[key] for row in csv.DictReader(src)]
    require(len(items) == N and all(len(row) == 900 for row in items), "bad test dimensions")
    values = np.asarray([[alphabet.index(symbol) + 1 for symbol in row] for row in items], np.uint8)
    if key == "question":
        require(not (values == 5).any() and len(set(items)) == N, "answer token or repeated input")
    return values


def cost(method):
    extended = (N // BATCH) * 5 + 2
    fraction = extended / N
    adaptive = method.id == "continued_gain"
    mean = 42 + (168 - 42) * fraction if adaptive else method.depth
    return dict(**asdict(method), mean_depth=mean, total_steps=method.starts * mean,
                max_steps=method.starts * method.depth,
                mean_candidates=8 + 16 * fraction if adaptive else method.candidates,
                extended=extended if adaptive else None)


def mode_index(tokens, grids, logits):
    """Frozen mode rule with the published project tie order, no other rankings."""
    probabilities = confidence.stablemax(logits)
    picked = probabilities.gather(-1, grids.long().unsqueeze(-1)).squeeze(-1)
    spaces = tokens[:, None] == 2
    mean = picked.masked_fill(~spaces, 0).sum(2) / spaces.sum(2)
    same = (grids[:, :, None] == grids[:, None]).all(-1).sum(-1)
    return mean.masked_fill(same != same.amax(1, keepdim=True), -torch.inf).argmax(1)


def tail_rows(gain, real):
    """Pad only the arithmetic. Dummy rows never compete with real layouts."""
    if real == BATCH:
        return adapt.allocate(-gain)
    require(real == 8, "unexpected final batch")
    # 62 * 5 + 2 = 312 continuations for 1,000 real puzzles. Keep the kernel
    # shape fixed by separately extending three throwaway padding positions.
    picked = torch.argsort(-gain[:real], stable=True)[:2].sort().values
    return torch.cat((picked, torch.arange(real, real+3, device=gain.device)))


def long_solve(ops, base, x, draw, starts):
    """Sixteen segments of 21 updates, constant sigma 0.4 as in the released Maze evaluator."""
    z_input = base.input_embeddings(x.repeat_interleave(starts, dim=0))
    adapt.reset(x.device, draw)
    z = ops.fresh(base, z_input)
    for _ in range(16 * 21):
        z = ops.step(base, z, z_input, .4 * torch.randn_like(z))
    logits = base.decode(z)
    grids = logits.argmax(-1).byte().reshape(len(x), starts, -1)
    if starts == 1:
        return grids[:, 0], (), (logits,)
    energy = ops.energy(base, z, z_input).reshape(len(x), starts)
    selected = grids[torch.arange(len(x), device=x.device), energy.argmin(1)]
    return selected, (grids[:, 0],), (logits, energy)


def select_depth(ops, base, reader, x, draw, params, real):
    state, bank = adapt.prefix(ops, base, x, draw)
    first = adapt.read(reader, x, bank, 8, 42)
    idx = first.choose()
    selected = adapt.answer(bank, idx)
    features = priority.early_features(bank, first, idx)
    gain = priority.forecasts(features, params)[1][:, 0]
    rows = tail_rows(gain, real)
    late = adapt.compact_tail(ops, base, state, bank, rows)
    last = adapt.read(reader, x.index_select(0, rows), late, 8, 168)
    selected.index_copy_(0, rows, adapt.answer(late, last.choose()))
    return selected, (rows,), (gain, first.score, last.score, bank.e, late.e)


@torch.no_grad()
def deploy(ops, bases, reader, x, draw, params, method, real=BATCH):
    """One standalone system call. No shared candidates, labels, grading or CPU copies."""
    anchor, public, other = bases
    base = public if method.id.startswith("release_") else anchor
    if method.depth == 336:
        return long_solve(ops, base, x, draw, method.starts)
    if method.id == "continued_gain":
        return select_depth(ops, base, reader, x, draw, params, real)
    if method.id in ("mixed", "two"):
        right = public if method.id == "mixed" else other
        left, right = engine._split(ops, anchor, (right,), x, draw)
        a = adapt.read(reader, x, left, 4, 42)
        b = adapt.read(reader, x, right, 4, 42)
        scores, idx = engine._rank(a, b)
        return adapt.answer(left.append(right), idx), (), (scores, left.e, right.e)
    if method.id.endswith("_energy"):
        state = adapt.begin(ops, base, x, draw)
        for seg in range(1, 5):
            state = adapt.advance(ops, base, state, seg)
        bank = adapt.observe(ops, base, state)
    else:
        if method.id == "continued_mode":
            base = confidence.ObserveDecoder(base)
        state, bank = adapt.prefix(ops, base, x, draw)
        bank = adapt.finish(ops, base, state, bank, method.depth)
    checks = (bank.e,)
    if method.id == "continued_mode":
        logits = base.logits(len(x))
        idx = mode_index(x, bank.y, logits)
        checks += (logits,)
    elif method.id in ("continued_full", "release_full", "continued_short"):
        decision = adapt.read(reader, x, bank, 8, method.depth)
        idx = decision.choose()
        checks += (decision.score,)
    else:
        require(method.id in ("release_energy", "continued_energy", "continued_archive",
                              "continued_energy42"), "unexpected selector")
        idx = bank.e.argmin(1)
    return adapt.answer(bank, idx), (), checks

def validate_outputs(result, checks, batch):
    require(result.shape == (batch, 900) and result.dtype == torch.uint8 and int(result.max()) < 6,
            "malformed predicted grid")
    require(bool(torch.stack([torch.isfinite(t).all() for t in checks]).all()),
            "nonfinite scores or logits")


@torch.no_grad()
def warmup(ops, bases, reader, x, params, draw):
    """Warm every deployed path on generated development rows, then audit the original operators."""
    from models.energy import SegmentPlan
    base = bases[1]
    emb = base.input_embeddings(x)
    z = ops.fresh(base, emb)
    eps = [.4 * torch.randn_like(z) for _ in range(21)]
    target, logits, _, _ = base.rollout(z.clone(), {"inputs": x}, SegmentPlan(cycles=21), noise=eps)
    for noise in eps:
        z = ops.step(base, z, emb, noise)
    require(torch.equal(z, target) and torch.equal(base.decode(z), logits), "native 21-step parity")
    print("verified upstream solver parity", flush=True)
    for method in METHODS:
        selected, _, checks = deploy(ops, bases, reader, x, draw, params, method)
        validate_outputs(selected, checks, BATCH)
        if method.id == "continued_gain":
            ref = paths.deploy(ops, bases[0], reader, x, draw, params, "gain")
            require(torch.equal(selected, ref), "gain policy parity")
        if method.id in ("mixed", "two"):
            ref = engine.deploy(ops, bases, reader, x, draw, engine.METHODS.index(method.id))
            require(torch.equal(selected, ref), "mixing parity")
        print("warm", method.id, flush=True)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def generate(ops, bases, reader, tokens, params, seed, timings, tick, run):
    from io_utils import save_json
    blocks = (N + BATCH - 1) // BATCH
    padded = torch.cat((tokens, tokens[:blocks * BATCH - N]), 0)
    out = np.empty((N, len(METHODS) + 1, 900), np.uint8)
    extended = np.zeros(N, bool)
    for i, x in enumerate(padded.split(BATCH)):
        start = i * BATCH
        real = min(BATCH, N - start)
        draw = STREAMS[seed] + 100 * i
        # Rotate order to spread cache, boost and thermal effects across methods.
        for j in range(len(METHODS)):
            k = (i + j + SEEDS.index(seed) * (len(METHODS) // 2)) % len(METHODS)
            method = METHODS[k]
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            origin = clock()
            result, extra, checks = deploy(ops, bases, reader, x, draw, params, method, real)
            elapsed = clock() - origin
            peak = torch.cuda.max_memory_allocated()
            timings[seed][method.id].append(dict(seconds=elapsed, real=real, draw=draw,
                                                  extra_bytes=peak-pre, peak_bytes=peak))
            validate_outputs(result, checks, BATCH)
            out[start:start+real, k] = result[:real].cpu().numpy()
            if method.id == "release_five":
                out[start:start+real, -1] = extra[0][:real].cpu().numpy()
            if method.id == "continued_gain":
                rows = extra[0].cpu().numpy()
                require(len(set(rows)) == 5 and rows.min() >= 0 and rows.max() < BATCH,
                        "malformed continuation")
                extended[start + rows[rows < real]] = True
            del result, extra, checks
        if not i or (i+1) % 4 == 0 or i+1 == blocks:
            done = SEEDS.index(seed) * blocks + i + 1
            remaining = (time.perf_counter() - tick) / done * (len(SEEDS) * blocks - done)
            print("timed batches", done, "/", len(SEEDS)*blocks, "fit", seed,
                  "estimated solver minutes left", round(remaining / 60, 1), flush=True)
            save_json(run/"timing.json", timings)
    require(extended.sum() == 312, "wrong real continuation count")
    return out, extended


def summarize(flags, timings):
    """Keep distinct puzzles, repeated draws, solver fits and extrapolated costs separate."""
    size = N * len(SEEDS)
    require(all(flags[k].dtype == np.bool_ and flags[k].shape == (len(SEEDS), N, len(METHODS)+1)
                for k in METRICS), "unaligned outcomes")
    require(not (flags["exact"] & ~flags["strict"]).any()
            and not (flags["strict"] & ~flags["shortest"]).any(), "inconsistent scoring")
    rows = []
    for i, method in enumerate(METHODS):
        runs = []
        for j, seed in enumerate(SEEDS):
            timed = timings[seed][method.id]
            durations = [block["seconds"] for block in timed]
            require([block["real"] for block in timed] == [BATCH] * (N//BATCH) + [N % BATCH]
                    and np.isfinite(durations).all() and min(durations) > 0, "missing or invalid timing")
            seconds = sum(durations)
            rates = {k: 100 * float(flags[k][j, :, i].mean()) for k in METRICS}
            runs.append(dict(seed=seed, stream=STREAMS[seed], seconds=seconds, ms=1000*seconds/N,
                             full_batch_ms=1000*sum(durations[:-1])/(N-N%BATCH), **rates))
        seconds = sum(r["seconds"] for r in runs) / len(runs)
        counts = {k: int(flags[k][:, :, i].sum()) for k in METRICS}
        rows.append(dict(**cost(method), **{k: 100*v/size for k, v in counts.items()},
                         counts=counts, total=size, by_seed=runs, seconds=seconds, ms=1000*seconds/N,
                         full_batch_ms=sum(r["full_batch_ms"] for r in runs)/len(runs)))
    comparisons = []
    for a, b in PAIRS:
        for key in METRICS:
            delta = flags[key][:, :, IDS.index(a)].astype(np.int8) - flags[key][:, :, IDS.index(b)]
            gains, losses = int((delta > 0).sum()), int((delta < 0).sum())
            comparisons.append(dict(a=a, b=b, metric=key, delta_pp=100*(gains-losses)/size,
                                    gains=gains, losses=losses,
                                    by_fit_pp=(100*delta.mean(1)).tolist()))
    return dict(rows=rows, pairs=comparisons,
                first_of_five={k: 100 * float(flags[k][:, :, -1].mean()) for k in METRICS})


def frozen_forecasts(live, hashes):
    from io_utils import digest
    path = HERE / "policy.json"
    require(digest(path) == paths.POLICY, "forecast file mismatch")
    obj = live.config(path)
    require(obj["reader_fit"] == live.FIT and obj["receipt"] == live.RECEIPT
            and obj["ema"] == hashes and obj["seeds"] == list(live.FIT_SEEDS)
            and obj["features"] == list(priority.FEATURES)
            and obj["components"] == list(priority.STATS) and len(obj["policies"]) == 4,
            "forecast input alignment")
    return {seed: priority.weights(obj["policies"][live.FIT_SEEDS.index(seed)], "cuda")
            for seed in SEEDS}


@torch.no_grad()
def main(root, run, path):
    import backbone
    import live
    from branches import load_base, prime, SEEDS as TRAINED
    from feedback import SCORER, verify
    from io_utils import digest, save_json, start, table
    from models import energy as upstream
    start(run, START)
    verify()
    require(digest(Path(upstream.__file__)) == ENERGY and BATCH == adapt.BATCH and adapt.EXTEND == 5
            and backbone.ALPHABET == "# SGo", "solver source or configuration mismatch")
    origin = time.perf_counter()
    code = {p.name: digest(p) for p in sorted(HERE.iterdir()) if p.is_file()}
    data = root/"data"
    inputs = field(path, "question")
    tokens = torch.as_tensor(inputs, dtype=torch.int64, device="cuda")
    dev = table(data, "dev", "question")[:BATCH]
    readers, hashes = live.models(root/"readers"/live.FIT)
    params = frozen_forecasts(live, hashes)
    public = backbone.released(data).requires_grad_(False).eval()
    models = {seed: load_base(data, seed).cuda().eval() for seed in SEEDS}
    for model in (public, *models.values()):
        cfg = model.config
        require(cfg.cycles == 21 and cfg.training_noise_scale == .4 and cfg.step_size == 250
                and cfg.init_std == 1 and cfg.forward_dtype == "bfloat16", "changed EBR configuration")
        with torch.enable_grad():
            prime(model)
    timings = {seed: {key: [] for key in IDS} for seed in SEEDS}
    predictions, routes = [], []
    for i, seed in enumerate(SEEDS):
        bases = (models[seed], public, models[SEEDS[1-i]])
        reader = readers[live.FIT_SEEDS.index(seed)]
        warmup(backbone, bases, reader, dev, params[seed], STREAMS[seed] + 50000)
        if not i:
            tick = clock()
        y, selected = generate(backbone, bases, reader, tokens, params[seed], seed, timings, tick, run)
        predictions.append(y)
        routes.append(selected)
    np.savez_compressed(run/"private.npz", answers=np.stack(predictions), continued=np.stack(routes))
    provenance = dict(job=run.name, task="Maze", dataset="Maze-Hard", dataset_id=DATASET,
                      n=N, seeds=SEEDS, streams=STREAMS, batch=BATCH, padded=8, table=TEST,
                      fit=live.FIT, fit_sha=live.RECEIPT, reader_sha=hashes, forecast_sha=paths.POLICY,
                      public_sha=backbone.WEIGHTS, continued_sha={s: TRAINED[s][1] for s in SEEDS},
                      solver_source=ENERGY, scorer=SCORER, code=code, columns=(*IDS, FIRST),
                      config=public.config.model_dump(), environment=live.config(run/"environment.json"),
                      private_sha=digest(run/"private.npz"), timing_sha=digest(run/"timing.json"),
                      rules=[cost(m) for m in METHODS], warmup="one generated batch per method and fit",
                      paired_methods=PAIRS, primary="exact", test_split_reused=True)
    save_json(run/"sealed.json", provenance)
    seal = digest(run/"sealed.json")
    print("sealed all returned answers", seal, flush=True)
    require(digest(run/"private.npz") == provenance["private_sha"]
            and digest(run/"timing.json") == provenance["timing_sha"]
            and digest(run/"sealed.json") == seal, "receipt drift")
    # First semantic access to a held-out answer. No solver or selector runs below.
    from evaluators import maze_path
    from metrics import score
    labels = field(path, "answer")
    with np.load(run/"private.npz", allow_pickle=False) as archive:
        flags = score(archive["answers"], inputs, labels, maze_path)
    np.savez_compressed(run/"outcomes.npz", **{k: flags[k] for k in METRICS})
    report = summarize(flags, timings)
    save_json(run/"score.json", dict(**provenance, **report, sealed_sha=seal,
                                     outcomes_sha=digest(run/"outcomes.npz"),
                                     elapsed_s=time.perf_counter()-origin))
    for row in report["rows"]:
        print(row["id"], "exact", row["exact"], "shortest", row["shortest"], "strict", row["strict"],
              "ms", round(row["ms"], 3), "steps", row["total_steps"], flush=True)
    print("complete", run.name, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
