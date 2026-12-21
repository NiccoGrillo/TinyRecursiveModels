"""Independent, synchronized Maze-Hard deployments of two frozen editor budgets.

Run as a flat GH200 package. Only puzzle tokens enter the policy. Every
arm executes its own solver, editor if applicable and frozen reader. Seal
all choices and their returned grids from both streams before opening any labels.
"""
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from . import maze
else:
    import maze

HERE = Path(__file__).resolve().parent
N, BATCH, SEEDS, STREAMS = maze.N, maze.BATCH, maze.SEEDS, maze.STREAMS
LONG = {17: "9732044", 53: "9732732"}
IDS = ("width8", "private_8000", "paired_8000", "private_16000", "paired_16000")
PAIRS = (("private_16000", "width8"), ("paired_16000", "width8"),
         ("private_8000", "width8"), ("paired_8000", "width8"),
         ("private_16000", "private_8000"), ("paired_16000", "paired_8000"),
         ("paired_8000", "private_8000"), ("paired_16000", "private_16000"))
require = maze.require


def specification(key):
    require(key in IDS, "unregistered policy")
    base = key == "width8"
    description = maze.CONTINUED + " A separate reader trained without energy for 9,600 updates on 16,384 extra mazes."
    if base:
        name, rule = "Continued EBR · reader without energy", "Choose among the eight original grids."
    else:
        arm, steps = key.split("_")
        name = f"{arm.capitalize()} editor · {int(steps):,} updates"
        description += (f" A 137,768-parameter editor trained from scratch for {int(steps):,} updates "
                        "with eight examples per update, drawn from 40,960 eligible mazes.")
        history = ("its own predictions" if arm == "private" else
                   "its own predictions and those of a neighboring attempt")
        rule = (f"Each of four workers reads {history} at steps 18, 30 and 42. Four revision rounds "
                "add one draft per worker. The reader chooses from eight originals and four drafts.")
    method = maze.Method(key, name, description, rule, 8, 42, 8 if base else 12)
    return dict(**maze.cost(method), editor_rounds=0 if base else 4,
                editor_drafts=0 if base else 4, editor_worker_rounds=0 if base else 16)


def unpack(key, nets):
    require(key in IDS, "unknown editor")
    if key == "width8":
        return key, {}
    arm = key.split("_")[0]
    return arm, {arm: nets[key]}


def summarize(flags, timings):
    size = N * len(SEEDS)
    require(set(flags) == set(maze.METRICS) and
            all(f.shape == (len(SEEDS), N, len(IDS)) and f.dtype == np.bool_ for f in flags.values()),
            "unexpected editor outcome shapes")
    require(not (flags["exact"] & ~flags["strict"]).any()
            and not (flags["strict"] & ~flags["shortest"]).any(), "inconsistent scoring")
    require(set(timings) == set(SEEDS) and all(set(t) == set(IDS) for t in timings.values()),
            "incomplete timing arms")
    rows = []
    for i, method in enumerate(IDS):
        runs = []
        for j, seed in enumerate(SEEDS):
            timed = timings[seed][method]
            times = [r["seconds"] for r in timed]
            require([r["real"] for r in timed] == [BATCH] * (N//BATCH) + [N % BATCH]
                    and np.isfinite(times).all() and min(times) > 0
                    and all(r["draw"] == STREAMS[seed] + b*100 for b, r in enumerate(timed)),
                    "wrong timing batches or draws")
            rates = {k: 100 * float(flags[k][j, :, i].mean()) for k in maze.METRICS}
            runs.append(dict(seed=seed, stream=STREAMS[seed], seconds=sum(times), ms=1000*sum(times)/N,
                             full_batch_ms=1000*sum(times[:-1])/(N-N%BATCH), **rates))
        seconds = sum(r["seconds"] for r in runs) / len(runs)
        counts = {k: int(flags[k][:, :, i].sum()) for k in maze.METRICS}
        rows.append(dict(**specification(method), **{k: 100*v/size for k, v in counts.items()},
                         counts=counts, total=size, by_seed=runs, seconds=seconds, ms=1000*seconds/N,
                         full_batch_ms=sum(r["full_batch_ms"] for r in runs)/len(runs)))
    comparisons = []
    for a, b in PAIRS:
        for key in maze.METRICS:
            delta = flags[key][:, :, IDS.index(a)].astype(np.int8) - flags[key][:, :, IDS.index(b)]
            gains, losses = int((delta > 0).sum()), int((delta < 0).sum())
            comparisons.append(dict(a=a, b=b, metric=key, delta_pp=100*(gains-losses)/size,
                                    gains=gains, losses=losses,
                                    by_fit_pp=(100*delta.mean(1)).tolist()))
    return dict(rows=rows, pairs=comparisons)


@torch.no_grad()
def generate(base, solver, reader, nets, tokens, seed, timings, tick, run):
    blocks = (N + BATCH - 1) // BATCH
    padded = torch.cat((tokens, tokens[:blocks * BATCH - N]), 0)
    answers = np.empty((N, len(IDS), 900), np.uint8)
    picks = np.empty((N, len(IDS)), np.uint8)
    for i, x in enumerate(padded.split(BATCH)):
        start = i * BATCH
        real = min(BATCH, N - start)
        draw = STREAMS[seed] + 100*i
        reference = None
        for offset in range(len(IDS)):
            k = (i + offset + SEEDS.index(seed)*2) % len(IDS)
            key = IDS[k]
            arm, models = unpack(key, nets)
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            origin = maze.clock()
            result, panel, choice, scores = base.execute(solver, reader, models, x, draw, arm)
            elapsed = maze.clock() - origin
            peak = torch.cuda.max_memory_allocated()
            timings[seed][key].append(dict(seconds=elapsed, real=real, draw=draw,
                                          extra_bytes=peak-pre, peak_bytes=peak))
            maze.validate_outputs(result, (scores,), BATCH)
            require(panel.shape == (BATCH, 8 if key == "width8" else 12, 900),
                    "wrong number of candidates")
            require(torch.equal(result, panel[torch.arange(BATCH, device=x.device), choice]),
                    "chosen grid differs from returned grid")
            if reference is None:
                reference = panel[:, :8].clone()
            else:
                require(torch.equal(reference, panel[:, :8]), "unmatched eight originals")
            answers[start:start+real, k] = result[:real].cpu().numpy()
            picks[start:start+real, k] = choice[:real].cpu().numpy()
            del result, panel, choice, scores
        if not i or (i+1) % 4 == 0 or i+1 == blocks:
            done = SEEDS.index(seed) * blocks + i + 1
            remaining = (time.perf_counter() - tick) / done * (len(SEEDS) * blocks - done)
            print("timed batches", done, "/", len(SEEDS)*blocks, "fit", seed,
                  "estimated solver minutes left", round(remaining / 60, 1), flush=True)
            base.save_json(run/"timing.json", timings)
    return answers, picks


@torch.no_grad()
def main(root, run, path):
    import backbone
    import evaluate as budget
    from branches import SEEDS as solvers
    from feedback import SCORER
    from io_utils import digest, save_json, start
    from models import energy as upstream
    base = budget.base
    start(run, maze.START)
    base.verify()
    require(digest(Path(upstream.__file__)) == maze.ENERGY and backbone.ALPHABET == "# SGo",
            "wrong upstream EBR")
    require((base.BATCH, base.DEPTH, base.READS, base.K) == (BATCH, 42, (18, 30, 42), 4),
            "changed revision kernels")
    origin = time.perf_counter()
    code = budget.code()
    wanted = base.read(HERE/"editor_fits.json")
    data = root/"data"
    inputs = maze.field(path, "question")
    tokens = torch.as_tensor(inputs, dtype=torch.int64, device="cuda")
    dev = base.table(data, "dev", "question")[768:784]
    timings = {seed: {key: [] for key in IDS} for seed in SEEDS}
    predictions, choices, fits = [], [], {}
    for i, seed in enumerate(SEEDS):
        # The original evaluator locates each frozen fit relative to jobs/SEED.
        nets, receipt = budget.restore(root/"jobs"/str(seed)/run.name, seed, LONG[seed])
        require(receipt == wanted[str(seed)], "unexpected editor checkpoint")
        fits[seed] = receipt
        solver = base.load_base(data, seed).cuda().eval()
        cfg = solver.config.model_dump()
        reader = base.frozen(root/"readers", seed)
        with torch.enable_grad():
            base.prime(solver)
        budget.shared(solver, reader, nets, dev, STREAMS[seed]+50000, parity=True)
        print("verified 5 standalone deployments on development data", seed, flush=True)
        if not i:
            tick = maze.clock()
        y, selected = generate(base, solver, reader, nets, tokens, seed, timings, tick, run)
        predictions.append(y)
        choices.append(selected)
        del nets, solver, reader
    np.savez_compressed(run/"private.npz", answers=np.stack(predictions), choices=np.stack(choices))
    provenance = dict(job=run.name, task="Maze", dataset="Maze-Hard", dataset_id=maze.DATASET,
                      n=N, seeds=SEEDS, streams=STREAMS, batch=BATCH, padded=8, table=maze.TEST,
                      fits=fits, reader_sha=base.READERS, public_sha=backbone.WEIGHTS,
                      continued_sha={s: solvers[s][1] for s in SEEDS},
                      solver_source=maze.ENERGY, scorer=SCORER, code=code, columns=IDS,
                      config=cfg,
                      environment=base.read(run/"environment.json"),
                      private_sha=digest(run/"private.npz"), timing_sha=digest(run/"timing.json"),
                      rules=[specification(k) for k in IDS], warmup="one generated batch per method and fit",
                      paired_methods=PAIRS, primary="exact", test_split_reused=True,
                      parity="first eight original answers identical across all methods on all rows")
    save_json(run/"sealed.json", provenance)
    seal = digest(run/"sealed.json")
    print("sealed all returned answers", seal, flush=True)
    require(digest(run/"private.npz") == provenance["private_sha"]
            and digest(run/"timing.json") == provenance["timing_sha"]
            and digest(run/"sealed.json") == seal, "receipt drift")
    from evaluators import maze_path
    from metrics import score
    labels = maze.field(path, "answer")
    with np.load(run/"private.npz", allow_pickle=False) as archive:
        flags = score(archive["answers"], inputs, labels, maze_path)
    outcomes = {k: flags[k] for k in maze.METRICS}
    np.savez_compressed(run/"outcomes.npz", **outcomes)
    report = summarize(outcomes, timings)
    save_json(run/"score.json", dict(**provenance, **report, sealed_sha=seal,
                                     outcomes_sha=digest(run/"outcomes.npz"),
                                     elapsed_s=time.perf_counter()-origin))
    for row in report["rows"]:
        print(row["id"], "exact", row["exact"], "shortest", row["shortest"], "strict", row["strict"],
              "ms", round(row["ms"], 3), "steps", row["total_steps"], flush=True)
    print("complete", run.name, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
