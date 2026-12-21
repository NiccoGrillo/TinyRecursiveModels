"""A3 training-only contrast audit. No reader, route checker or model selection.

The NumPy summaries work on binary reference matches in [layout, start, time]
order. A mixed panel has at least one correct and one incorrect candidate.
Repeated candidates cannot turn a homogeneous panel into a mixed panel.

Before selector fitting, apply recommend() jointly to all three solver audits.
Prefer the final EMA if each fit supplies >=250 mixed layouts. Otherwise give
each of the ten checkpoints equal mass if the union covers >=250 mixed layouts
and >=200 effective layouts per fit. Otherwise propose out-of-fold predictions.
These are screening heuristics. A fixed 20% internal validation partition would
have about 50 informative layouts in expectation at 250. Split by layout BEFORE
fitting, retaining all draws, starts, times and snapshots together. Never tune
on the benchmark. Freeze the resulting rule and training budget in lock two.

On Isambard stage contrast.py and the A1 solver.py with the four project
modules in HELPERS below, as flat files (live_budget/adaptive.py,
alternative_descent/backbone.py, answer_archive/{budget,reader}.py).
Put A1's ebr and vendor on PYTHONPATH.
Run python -B contrast.py --seed 17 --fit JOB_DIR TRUSTED_STATUS_SHA --out NEW_DIR
Repeat --fit in chronological order for resumes. Each SHA comes from the
verified A1 status.json receipt. Only aggregate report.json may be published.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

SEEDS = (17, 53, 107)
STEPS = tuple(range(5000, 50001, 5000))
CLOCKS = (42, 84, 168)
ROWS, STARTS, BATCH = 1000, 8, 16
MIN_MIXED, MIN_EFFECTIVE = 250, 200
HELPERS = {
    "adaptive.py": "1a451dc0ef35f923db29c2cac4f2521c871801ec7aef1d91f5c7d448002b2845",
    "backbone.py": "bc178ff6e2ceee0c83cc1a57f1db3c22e30d7b38c29f82e5ca05a879fb836cfc",
    "budget.py": "157b70f7a59a07c187effcb69a7c9d7cde629347418e41971b5018f24e4d9ca5",
    "reader.py": "e5b5c48956f4dd7fe3f28959dc1ffb176f58edd80fed1204a2eeae91e0048d96",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _binary(values, ndim):
    x = np.asarray(values)
    require(x.ndim == ndim and min(x.shape) > 0 and x.dtype.kind in "biu"
            and np.all((x == 0) | (x == 1)), "expected nonempty binary indicators")
    return x.astype(bool, copy=False)


def exact_flags(grids, reference):
    """Whole-grid equality including every original input position."""
    g, y = np.asarray(grids), np.asarray(reference)
    require(g.ndim == 4 and min(g.shape) > 0 and y.shape == (len(g), g.shape[-1])
            and g.dtype.kind in "iu" and y.dtype.kind in "iu", "unaligned integer grids")
    return (g == y[:, None, None, :]).all(-1)


def _panel(x):
    counts = x.reshape(len(x), -1).sum(1)
    width = x.size // len(x)
    return dict(layouts=len(x), candidates=width, correct=int(counts.sum()), total=x.size,
                available=int((counts > 0).sum()), unavailable=int((counts == 0).sum()),
                all_correct=int((counts == width).sum()),
                mixed=int(((counts > 0) & (counts < width)).sum()))


def summarize(matches):
    """Count layouts, including time-only contrasts and lost early solutions."""
    x = _binary(matches, 3)
    final = x[:, :, -1]
    available = x.any(axis=(1, 2))
    mixed = available & ~x.all(axis=(1, 2))
    same_time = (x.any(1) & ~x.all(1)).any(1)
    return dict(layouts=len(x), starts=x.shape[1], times=x.shape[2],
                last=_panel(final), all=_panel(x),
                by_time=[_panel(x[:, :, t]) for t in range(x.shape[2])],
                mixed_at_any_one_time=int(same_time.sum()),
                mixed_only_across_times=int((mixed & ~same_time).sum()),
                correct_only_before_last=int((available & ~final.any(1)).sum()))


def _support(mixed):
    """Kish concentration of mixed-panel exposure over distinct layouts.

    With uniform panel sampling, w_i counts mixed snapshots for layout i.
    This describes repetition. It is not a statistical independence estimate.
    """
    w = mixed.sum(0).astype(np.int64)
    total = int(w.sum())
    return dict(mixed_panels=total, distinct_layouts=int((w > 0).sum()),
                effective_layouts=total**2/int(w @ w) if total else 0.,
                layouts_by_mixed_count=np.bincount(w, minlength=len(mixed)+1).tolist())


def summarize_series(matches):
    """Aligned [checkpoint, layout, start, time] outcomes for one solver fit."""
    x = _binary(matches, 4)
    mixed = x.any((2, 3)) & ~x.all((2, 3))
    return dict(checkpoints=[summarize(panel) for panel in x],
                final=_support(mixed[-1:]), mixture=_support(mixed),
                mixed_at_every_checkpoint=int(mixed.all(0).sum()))


def recommend(reports):
    """One common choice for all fits. No picking a best seed or middle step."""
    rows = list(reports)
    require(sorted(r["seed"] for r in rows) == list(SEEDS), "need one audit per solver fit")
    require(len({(r["train"], r["code"]) for r in rows}) == 1, "different data or audit code")
    for r in rows:
        require(r["training_only"] is True and tuple(r["steps"]) == STEPS
                and tuple(r["clocks"]) == CLOCKS and len(r["checkpoints"]) == len(STEPS)
                and all((c["layouts"], c["starts"], c["times"]) == (ROWS, STARTS, len(CLOCKS))
                        for c in r["checkpoints"]), "unexpected audit protocol")
    if all(r["final"]["distinct_layouts"] >= MIN_MIXED for r in rows):
        return "final_ema"
    if all(r["mixture"]["distinct_layouts"] >= MIN_MIXED and
           r["mixture"]["effective_layouts"] >= MIN_EFFECTIVE for r in rows):
        return "uniform_ten_ema"
    return "out_of_fold"


def _jobs(solver, seed, fits):
    """Pin each full-state checkpoint to externally authenticated job receipts."""
    paths = {}
    step, resume = 0, None
    require(seed in SEEDS and fits, "unknown fit")
    for folder, digest in fits:
        root = Path(folder)
        require(solver.sha(root/"status.json") == digest, "status digest mismatch")
        status = json.loads((root/"status.json").read_text())
        require(solver.sha(root/"frozen.json") == status["frozen_sha"], "frozen config changed")
        frozen = json.loads((root/"frozen.json").read_text())
        identity = frozen["identity"]
        require(frozen["training_only"] is True and frozen["check_only"] is False
                and identity["seed"] == seed == status["seed"]
                and identity["train"] == solver.TRAIN_SHA and identity["split"] == solver.BUILT
                and identity["source"] == solver.SOURCE_SHA and identity["revision"] == solver.REVISION
                and identity["driver"] == solver.sha(solver.__file__)
                and identity["preset"] == solver.PRESET, "wrong A1 fit or split")
        require(frozen["config"]["eval_interval_steps"] is None and frozen["config"]["seed"] == seed
                and frozen["initial_step"] == step == status["initial_step"]
                and frozen["resume_sha"] == resume and step < status["step"] <= STEPS[-1],
                "broken resume chain or test evaluation")
        for n in STEPS:
            if step < n <= status["step"]:
                path = root/"checkpoints"/f"step_{n}.pth"
                paths[n] = (path, status["checkpoints"][str(n)], frozen["config"])
        step, resume = status["step"], status["resume_sha"]
    require(tuple(paths) == STEPS and status["completed"] is True, "need all ten A1 checkpoints")
    arrays = root/"arrays"
    require({p.name for p in arrays.iterdir()} == {"train"}
            and {p.name: solver.sha(p) for p in (arrays/"train").iterdir()} == solver.BUILT,
            "expected A1 training arrays only")
    return arrays, paths


def _ema(solver, triple, n, metadata, device):
    import torch
    from evaluators import common
    from utils.checkpoint import load_checkpoint

    path, digest, frozen = triple
    # A full checkpoint also holds optimizer, labels, RNGs and solver carry.
    # Authenticate before deserialization. Retain only the fresh EMA model inputs.
    require(solver.sha(path) == digest, "checkpoint digest mismatch")
    raw = load_checkpoint(str(path), map_location="cpu")
    require(raw["step"] == n and raw["ema"]["mu"] == .999
            and all(torch.isfinite(v).all() for v in raw["ema"]["shadow"].values()),
            "wrong step or EMA")
    if n == STEPS[-1]:
        directory = path.parent.parent
        target = directory/"solver.pth"
        require(solver.sha(target) == json.loads((directory/"status.json").read_text())["solver_sha"],
                "changed final solver export")
        exported = torch.load(target, map_location="cpu", weights_only=True)
        a, b = raw["ema"]["shadow"], exported["ema"]["shadow"]
        require(exported["step"] == n and a.keys() == b.keys() and
                all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a),
                "A2 and A3 moving averages differ")
        del exported, a, b
    cfg = dict(raw["config"])
    cfg.pop("checkpoint_path", None)
    expected = dict(frozen)
    expected.pop("checkpoint_path", None)
    require(json.loads(json.dumps(cfg)) == expected, "checkpoint config mismatch")
    payload = {k: raw[k] for k in ("config", "model", "ema")}
    del raw
    config = common.eval_config(payload, device=device)
    # Same eager energy gradient and fused kernels as the archived Maze banks.
    config.arch.energy_compile = False
    model, applied = common.load_model(payload, config, metadata, device=device, build_device=device)
    common.apply_arch_overrides(model, dict(noise_cosine=False, noise_scale=.4, step_size=250.,
                                            init_std=1., halt_max_steps=8))
    base = model.model.inner.requires_grad_(False).eval()
    require(applied == 15 and not base.training and base.config.cycles == 21
            and not base.config.energy_compile and base.config.forward_dtype == "bfloat16"
            and base.config.step_size == 250. and base.config.noise_scale == .4,
            "unexpected EMA solver")
    return base


def _collect(base, tokens, seed, adaptive, backbone):
    """No reference input. Convert the native [time,start] bank to [start,time]."""
    import torch

    def unpack(value):
        return value.unflatten(1, (len(CLOCKS), STARTS)).transpose(1, 2)

    grids, energies = [], []
    with torch.no_grad():
        for b, x in enumerate(tokens.split(BATCH)):
            real = len(x)
            if real < BATCH:
                x = torch.cat((x, x[:1].expand(BATCH-real, -1)))
            draw = 46000000 + 100000*seed + 100*b
            state, bank = adaptive.prefix(backbone, base, x, draw, STARTS)
            bank = adaptive.finish(backbone, base, state, bank, last=CLOCKS[-1])
            grids.append(unpack(bank.y)[:real])
            energies.append(unpack(bank.e)[:real])
        g, e = torch.cat(grids).cpu().numpy(), torch.cat(energies).cpu().numpy()
    require(g.shape == (len(tokens), STARTS, len(CLOCKS), tokens.shape[-1])
            and g.dtype == np.uint8 and g.max() <= 5 and e.shape == g.shape[:-1]
            and np.isfinite(e).all(), "invalid solver output")
    return g, e


def assemble(frozen, report, **extra):
    """Keep immutable model digests separate from per-checkpoint measurements."""
    return dict(**frozen, **report, **extra)


def as_time_major(grids, energy):
    """Restore the shared selection code's [layout,time * start,...] order."""
    require(grids.ndim == 4 and grids.shape[1:3] == (STARTS, len(CLOCKS))
            and grids.shape[:3] == energy.shape, "panel shape")
    return tuple(v.transpose(1, 2).flatten(1, 2) for v in (grids, energy))


def run(args):
    """Run on a single GH200. Seal all grids before loading the reference array."""
    import solver
    import torch

    start = time.monotonic()
    root = Path(__file__).resolve().parent
    for name, digest in HELPERS.items():
        require(solver.sha(root/name) == digest, "unrecognized panel dependency "+name)
    arrays, paths = _jobs(solver, args.seed, args.fit)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    require(not any((out/f).exists() for f in ("frozen.json", "sealed.json", "report.json"))
            and not list(out.glob("bank_*.npz")), "new audit directory required")
    os.environ["EBR_FUSED_ATTN_IMPL"] = "triton"
    info = solver.gpu_setup(out)
    import pretrain
    import adaptive
    import backbone
    from dataset.common import read_metadata
    from evaluators import common

    solver.source(Path(pretrain.__file__).resolve().parent)
    require(solver.sha(common.__file__) == "65dbd6090d720ab6713135513e644fccaac3d8a6ca900cbe44e3ad3721044835"
            and adaptive.BATCH == BATCH and solver.SEEDS == SEEDS, "wrong inference code")
    metadata = read_metadata(str(arrays), "train")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    x = np.load(arrays/"train/all__inputs.npy", allow_pickle=False)
    require(x.shape == (ROWS,900) and x.dtype == np.uint8 and x.min() >= 1 and x.max() <= 4,
            "expected original inputs without answer symbols")
    tokens = torch.as_tensor(x, device=device, dtype=torch.long)
    frozen = dict(training_only=True, seed=args.seed, steps=STEPS, clocks=CLOCKS,
                  train=solver.TRAIN_SHA, code=solver.sha(__file__), helpers=HELPERS,
                  checkpoint_digests={n:v[1] for n,v in paths.items()}, status=[h for _,h in args.fit],
                  batch=BATCH, starts=STARTS, rows=ROWS, environment=dict(info, torch=str(torch.__version__)),
                  order="layout,start,time,position", draws="46000000 + 100000*fit_seed + 100*batch",
                  total_steps_per_panel=STARTS*CLOCKS[-1],
                  executed_steps=len(STEPS)*(ROWS+(-ROWS)%BATCH)*STARTS*CLOCKS[-1],
                  padded_rows=(-ROWS) % BATCH)
    solver.write(out/"frozen.json", frozen)
    banks = {}
    for n, triple in paths.items():
        panel_start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        base = _ema(solver, triple, n, metadata, device)
        torch.cuda.synchronize()
        begin = time.monotonic()
        grids, energy = _collect(base, tokens, args.seed, adaptive, backbone)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-begin
        path = out/f"bank_{n}.npz"
        np.savez_compressed(path, grids=grids, energy=energy)
        banks[n] = dict(sha=solver.sha(path), generation_seconds=elapsed,
                        peak_bytes=torch.cuda.max_memory_allocated(),
                        load_through_save_seconds=time.monotonic()-panel_start)
        print("sealed", n, "seconds", round(elapsed, 2), flush=True)
        del base
    solver.write(out/"sealed.json", dict(frozen=solver.sha(out/"frozen.json"), banks=banks))
    labels = arrays/"train/all__labels.npy"
    require(solver.sha(labels) == solver.BUILT[labels.name], "training labels changed")
    y = np.load(labels, allow_pickle=False)
    flags = []
    for n in STEPS:
        path = out/f"bank_{n}.npz"
        require(solver.sha(path) == banks[n]["sha"], "panel seal changed")
        with np.load(path, allow_pickle=False) as bank:
            flags.append(exact_flags(bank["grids"], y))
    report = summarize_series(np.stack(flags))
    solver.write(out/"report.json", assemble(frozen, report, banks=banks,
                                         sealed=solver.sha(out/"sealed.json"),
                                         elapsed_seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--fit", nargs=2, action="append", required=True, metavar=("JOB", "STATUS_SHA"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
