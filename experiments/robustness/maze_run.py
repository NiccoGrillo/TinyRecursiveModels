"""Fresh Maze validation, no fitting. Stage with maze_stage before GPU use.

Primary endpoint: strict valid shortest path on the 3,072 natural layouts.
We require gains over both fixed selectors on identical proposals, positive
in each fit and with both lower Bonferroni-adjusted bounds above zero. Other contrasts,
metrics and induced variants are diagnostics. Fit pairs are fixed. Resampling
retains complete groups of 16 because adaptive routing couples each batch.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from ..official_eval import maze as m
else:
    import official_maze as m

HERE = Path(__file__).resolve().parent
SHA = "2f8b377a41bb4cfe9c7045b8f539493da3620900a45ad7eb2b4d311c5c943243"
NATURAL, PAIRED, B = 3072, 1024, 16
N = NATURAL+PAIRED
STREAMS = {17: 251700017, 53: 251700053}
STRATA = {"natural": slice(0, NATURAL), "induced_unique": slice(NATURAL, N)}
FULL, MODE, ENERGY = ARCHIVE = ("continued_full", "continued_mode", "continued_archive")
SHORT, GAIN = "continued_short", "continued_gain"
IDS = ARCHIVE + (SHORT, GAIN, "mixed", "two")
METHODS = tuple(m.METHODS[m.IDS.index(name)] for name in IDS)
PAIRS = ((FULL, MODE), (FULL, ENERGY), (GAIN, FULL), (GAIN, SHORT), ("mixed", "two"))
require = m.require


def field(path, key):
    """Fixed offsets prevent decoding answers until the prediction seal exists."""
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA, "incorrect challenge digest")
    header = b"source,question,answer,rating\n"
    require(data.startswith(header) and len(data) == len(header)+N*1807, "unexpected layout")
    start = {"question": 1, "answer": 902}[key]
    grid = np.frombuffer(data, np.uint8, offset=len(header)).reshape(N, 1807)[:, start:start+900]
    table = np.zeros(256, np.uint8)
    table[list(b"# SGo")] = np.arange(1, 6)
    tokens = table[grid]
    require(tokens.min() == 1 and tokens.max() == (4 if key == "question" else 5), "invalid tokens")
    return tokens


def cost(method, count):
    selective = method.id == GAIN
    mean = 42 + (168-42)*5/B if selective else method.depth
    info = asdict(method)
    if selective:
        info["rule"] = "At step 42 extend five of sixteen by forecast net repair to step 168."
    return dict(**info, mean_depth=mean, total_steps=mean*method.starts,
                max_steps=method.depth*method.starts, mean_candidates=13 if selective else method.candidates,
                extended=(count//B)*5 if selective else None)


def observed(ops, bases, reader, x, draw, params, method):
    """Use official deployments. Keep logits for candidate equality checks outside the timer."""
    observer = None
    if method.id in (FULL, ENERGY):
        observer = m.confidence.ObserveDecoder(bases[0])
        bases = (observer, *bases[1:])
    result, extra, checks = m.deploy(ops, bases, reader, x, draw, params, method)
    return result, extra, checks, observer


def verify_bank(reference, method, result, checks, observer):
    logits = checks[1] if method.id == MODE else observer.logits(B)
    grids = logits.argmax(-1).byte()
    require(grids.shape == (B, 24, result.shape[-1]), "proposal count")
    require(bool((result[:, None] == grids).all(-1).any(-1).all()), "returned grid missing")
    if reference is not None:
        require(torch.equal(reference[0], grids) and torch.equal(reference[1], checks[0]),
                "full, mode and archive energy must receive identical grids and energies")
    return grids, checks[0]


@torch.no_grad()
def generate(ops, bases, reader, tokens, params, seed, timings, tick, run):
    from io_utils import save_json
    out = np.empty((N, len(IDS), 900), np.uint8)
    bank = np.empty((N, 24, 900), np.uint8)
    extended = np.zeros(N, bool)
    for i, x in enumerate(tokens.split(B)):
        start = i*B
        # The paired intervention receives the exact same noise as its source maze.
        draw = STREAMS[seed] + 100*(i % (NATURAL//B))
        ref = None
        for offset in range(len(IDS)):
            k = (i+offset+m.SEEDS.index(seed)*3) % len(IDS)
            method = METHODS[k]
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            origin = m.clock()
            result, extra, checks, observer = observed(ops, bases, reader, x, draw, params, method)
            seconds = m.clock()-origin
            peak = torch.cuda.max_memory_allocated()
            timings[seed][method.id].append(dict(seconds=seconds, draw=draw, real=B,
                                                 extra_bytes=peak-pre, peak_bytes=peak))
            m.validate_outputs(result, checks, B)
            if method.id in ARCHIVE:
                ref = verify_bank(ref, method, result, checks, observer)
            out[start:start+B, k] = result.cpu().numpy()
            if method.id == GAIN:
                idx = extra[0].cpu().numpy()
                require(len(set(idx)) == 5 and idx.min() >= 0 and idx.max() < B, "adaptive indices")
                extended[start+idx] = True
            del result, extra, checks, observer
        bank[start:start+B] = ref[0].cpu().numpy()
        if i == 0 or (i+1) % 4 == 0:
            done = m.SEEDS.index(seed)*(N//B)+i+1
            total = len(m.SEEDS)*(N//B)
            remaining = (time.perf_counter()-tick)*(total-done)/done/60
            print("batches", done, "/", total, "fit", seed, "ETA min", round(remaining, 1), flush=True)
            save_json(run/"timing.json", timings)
    require(extended.sum() == 5*N//B, "bad quota")
    return out, extended, bank


def paired(delta, primary=False):
    """Bootstrap whole batches with both seeds kept together. Effects in percentage points."""
    groups = delta.reshape(2, -1, B).mean(axis=(0, 2))
    values, counts = np.unique(groups, return_counts=True)
    draws = np.random.default_rng(907003).multinomial(len(groups), counts/len(groups), size=50000)
    effects = 100*(draws @ values)/len(groups)
    bounds = np.quantile(effects, [.025, .975])
    adjusted = np.quantile(effects, [.05/12, 1-.05/12]).tolist() if primary else None
    return dict(delta_pp=float(100*delta.mean()), by_fit_pp=(100*delta.mean(1)).tolist(),
                ci95_pp=bounds.tolist(), ci_adjusted_pp=adjusted, clusters=len(groups))


def summarize(flags, timings):
    require(all(v.shape == (2, N, len(IDS)) and v.dtype == np.bool_ for v in flags.values()),
            "misaligned flags")
    require(not (flags["exact"] & ~flags["strict"]).any()
            and not (flags["strict"] & ~flags["shortest"]).any(), "inconsistent scoring")
    require(np.array_equal(flags["exact"][:, NATURAL:], flags["strict"][:, NATURAL:]),
            "unique solution should coincide with strict success")
    report = {}
    for stratum, idx in STRATA.items():
        n = idx.stop-idx.start
        rows, pairs = [], []
        for j, method in enumerate(METHODS):
            runs = []
            for s, seed in enumerate(m.SEEDS):
                calls = timings[seed][method.id]
                require(len(calls) == N//B and all(c["real"] == B and c["draw"] ==
                        STREAMS[seed]+100*(i % (NATURAL//B)) for i, c in enumerate(calls)), "draw mismatch")
                times = [c["seconds"] for c in calls[idx.start//B:idx.stop//B]]
                require(min(times)>0 and np.isfinite(times).all(), "invalid timing")
                rates = {k: 100*float(v[s,idx,j].mean()) for k,v in flags.items()}
                runs.append(dict(seed=seed, seconds=sum(times), ms=1000*sum(times)/n, **rates))
            counts = {k: int(v[:,idx,j].sum()) for k,v in flags.items()}
            rows.append(dict(**cost(method, n), **{k: 100*v/(2*n) for k,v in counts.items()},
                             counts=counts, total=2*n, by_seed=runs, ms=sum(r["ms"] for r in runs)/2))
        for a,b in PAIRS:
            for metric, v in flags.items():
                delta = v[:,:,IDS.index(a)].astype(np.int8)-v[:,:,IDS.index(b)]
                d = delta[:,idx]
                shift = paired(d-delta[:,:PAIRED]) if stratum == "induced_unique" else None
                primary = stratum == "natural" and metric == "strict" and a == FULL
                pairs.append(dict(a=a,b=b,metric=metric,**paired(d, primary),gains=int((d>0).sum()),
                                  losses=int((d<0).sum()), paired_shift=shift))
        report[stratum] = dict(n=n, rows=rows, pairs=pairs)
    primary = [r for r in report["natural"]["pairs"] if r["a"] == FULL and r["metric"] == "strict"]
    report["primary_pass"] = len(primary)==2 and all(r["ci_adjusted_pp"][0]>0 and min(r["by_fit_pp"])>0
                                                     for r in primary)
    return report


@torch.no_grad()
def main(root, run, path):
    import backbone
    import live
    from branches import load_base, prime, SEEDS as TRAINED
    from feedback import SCORER, verify
    from io_utils import digest, save_json, start, table
    from models import energy as upstream
    start(run, m.START)
    verify()
    require(digest(Path(upstream.__file__)) == m.ENERGY and B == m.adapt.BATCH and m.adapt.EXTEND == 5
            and backbone.ALPHABET == "# SGo", "solver source or configuration mismatch")
    origin = time.perf_counter()
    code = {p.name: digest(p) for p in sorted(HERE.iterdir()) if p.is_file()}
    data = root/"data"
    inputs = field(path, "question")
    tokens = torch.as_tensor(inputs, dtype=torch.int64, device="cuda")
    dev = table(data, "dev", "question")[:B]
    readers, hashes = live.models(root/"readers"/live.FIT)
    params = m.frozen_forecasts(live, hashes)
    public = backbone.released(data).requires_grad_(False).eval()
    models = {seed: load_base(data, seed).cuda().eval() for seed in m.SEEDS}
    for model in (public, *models.values()):
        cfg = model.config
        require(cfg.cycles == 21 and cfg.training_noise_scale == .4 and cfg.step_size == 250
                and cfg.init_std == 1 and cfg.forward_dtype == "bfloat16", "changed EBR configuration")
        with torch.enable_grad():
            prime(model)
    timings = {seed: {key: [] for key in IDS} for seed in m.SEEDS}
    predictions, routes, banks = [], [], []
    for i, seed in enumerate(m.SEEDS):
        bases = (models[seed], public, models[m.SEEDS[1-i]])
        reader = readers[live.FIT_SEEDS.index(seed)]
        m.warmup(backbone, bases, reader, dev, params[seed], STREAMS[seed] + 50000)
        if not i:
            tick = m.clock()
        y, selected, grids = generate(backbone, bases, reader, tokens, params[seed], seed, timings, tick, run)
        predictions.append(y)
        routes.append(selected)
        banks.append(grids)
    np.savez_compressed(run/"private.npz", answers=np.stack(predictions),
                        continued=np.stack(routes), grids=np.stack(banks))
    provenance = dict(job=run.name, task="Maze", dataset="Fresh Maze", dataset_id=SHA,
                      n=N, seeds=m.SEEDS, streams=STREAMS, batch=B, padded=0, table=SHA,
                      n_natural=NATURAL, n_induced=PAIRED, archive_parity=True,
                      fit=live.FIT, fit_sha=live.RECEIPT, reader_sha=hashes, forecast_sha=m.paths.POLICY,
                      public_sha=backbone.WEIGHTS, continued_sha={s: TRAINED[s][1] for s in m.SEEDS},
                      solver_source=m.ENERGY, scorer=SCORER, code=code, columns=IDS,
                      config=public.config.model_dump(), environment=live.config(run/"environment.json"),
                      private_sha=digest(run/"private.npz"), timing_sha=digest(run/"timing.json"),
                      rules=[cost(method,N) for method in METHODS], warmup="official generated dev batch",
                      paired_methods=PAIRS, primary="strict", test_split_reused=False,
                      bootstrap=dict(unit="16 aligned layouts, both fits", draws=50000, seed=907003,
                                     alpha=.05, primary_family=6))
    save_json(run/"sealed.json", provenance)
    seal = digest(run/"sealed.json")
    print("sealed all returned answers", seal, flush=True)
    require(digest(run/"private.npz") == provenance["private_sha"]
            and digest(run/"timing.json") == provenance["timing_sha"]
            and digest(run/"sealed.json") == seal, "receipt drift")
    from evaluators import maze_path
    from metrics import score
    labels = field(path, "answer")
    with np.load(run/"private.npz", allow_pickle=False) as archive:
        pred = np.concatenate((archive["answers"], archive["grids"]), axis=2)
        flags = score(pred, inputs, labels, maze_path)
        outcomes = {k: flags[k][:,:,:len(IDS)] for k in m.METRICS}
        bank = {"archive_"+k: flags[k][:,:,len(IDS):] for k in m.METRICS}
        np.savez_compressed(run/"outcomes.npz", **outcomes, **bank, continued=archive["continued"])
    report = summarize(outcomes, timings)
    save_json(run/"score.json", dict(**provenance, **report, sealed_sha=seal,
                                     outcomes_sha=digest(run/"outcomes.npz"),
                                     elapsed_s=time.perf_counter()-origin))
    for stratum in STRATA:
        for row in report[stratum]["rows"]:
            print(stratum, row["id"], "exact", row["exact"], "strict", row["strict"],
                  "ms", round(row["ms"], 3), "steps", row["total_steps"], flush=True)
    print("complete", run.name, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
