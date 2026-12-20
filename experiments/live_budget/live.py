"""One fixed generator on a fresh test split. Run only on a GH200 via Slurm."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import backbone
from branches import load_base, prime, SEEDS
from collect import simulate
from feedback import verify, SCORER
from history import model_for, FIT_SEEDS, STEPS
from io_utils import digest, save_json, start, table
from metrics import score
from adaptive import BATCH, EXTEND, METHODS, ROUTES, collect_batch, deploy, columns, summarize


HERE = Path(__file__).resolve().parent
N = 8192
FIT = "9682669"
RECEIPT = "ab0b384a95e8a643996174afc7d7a742b52874ca519e2c50b180fed39bf80c95"
ROOTS = {17: 12000017, 53: 12000053, "released": 12000079}
START = 384157
REPS = 28


def require(ok, message):
    if not ok:
        raise ValueError(message)


def config(path):
    return json.loads(path.read_text())


def sources():
    files = [*HERE.glob("*.py"), *HERE.glob("*.slurm"), HERE/"PLAN.md",
             HERE/"fresh.json", HERE/"validation.json"]
    return {p.name: digest(p) for p in sorted(files)}


def models(root):
    require(root.name == FIT and digest(root/"done.json") == RECEIPT, "reader training receipt")
    cfg = config(root/"config.json")
    done = config(root/"done.json")
    require(cfg == done["config"] and cfg["steps"] == STEPS == 9600 and
            cfg["seeds"] == list(FIT_SEEDS), "wrong reader schedule")
    for name in ("history.py", "reader.py", "backbone.py", "branches.py", "metrics.py",
                 "io_utils.py", "validation.json", "collect.py", "feedback.py", "proposal.py"):
        require(digest(HERE/name) == cfg["code"][name], "training dependency changed: " + name)
    nets, hashes = [], {}
    for seed in FIT_SEEDS:
        path = root/f"{seed}_private_{STEPS}.pt"
        fit, = [v for v in done["fits"] if v["seed"] == seed and v["arm"] == "private"]
        require(fit["steps"] == STEPS and digest(path) == fit["ema_sha"], "wrong private EMA")
        obj = torch.load(path, weights_only=True, map_location="cpu")
        require((obj["config"], obj["schedule"], obj["arm"], obj["seed"], obj["step"]) ==
                (cfg, fit["schedule"], "private", seed, STEPS), "checkpoint provenance")
        net = model_for("private", seed)
        net.load_state_dict(obj["ema"], strict=True)
        nets.append(net.eval().requires_grad_(False))
        hashes[str(seed)] = fit["ema_sha"]
    return nets, hashes


def field(path, key):
    mapping = bytes((backbone.ALPHABET.find(chr(i))+1 for i in range(256)))
    with path.open(newline="") as src:
        body = b"".join(row[key].encode("ascii") for row in csv.DictReader(src))
    values = np.frombuffer(body.translate(mapping), np.uint8).reshape((N, 900))
    require(values.min() > 0, "unknown symbol")
    return values


def parity(base, readers, x, seed):
    """Check original solver, unchanged private scores and all standalone return paths."""
    items = collect_batch(backbone, base, readers, x, seed)
    e, y, _ = simulate(base, x, seed)
    require(torch.equal(y, items["grids"][:, :24]) and torch.equal(e, items["e"][:, :24]),
            "native solver replay")
    for j, model in enumerate(readers):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = model(x, y, e)
        require(torch.equal(ref.choose(), items["choice"][:, METHODS.index("full"), j].long()),
                "full reader identity")
    # Each method is also exercised from cold input with no cached shared prefix.
    for i, method in enumerate(METHODS):
        j = i % len(readers)
        answer = deploy(backbone, base, readers[j], x, seed, method)
        table_ids = torch.tensor(columns(method, j), device=x.device)
        col = table_ids[items["choice"][:, i, j].long()]
        saved = items["grids"][torch.arange(BATCH, device=x.device), col]
        require(torch.equal(saved, answer), "standalone answer mismatch: " + method)
    return dict(seed=seed, native=True, standalone=list(METHODS), full_choices=len(readers),
                early_max_delta=float(items["score_delta"].max()),
                early_changed=int(items["score_choice_changed"].sum()),
                early_routes_changed=int(items["score_route_changed"].sum()),
                compact_grid_changes=int(items["compact_grid_delta"].sum()),
                compact_choice_changes=int(items["compact_choice_delta"].sum()))


def benchmark(base, readers, dev, root):
    """All seven policies start from the same raw input tokens in each timing block."""
    stats = {name: dict(seconds=[], extra_bytes=[]) for name in METHODS}
    torch.cuda.synchronize()
    for i in range(REPS):
        first = i % len(METHODS)
        tokens = dev[BATCH*i:BATCH*(i+1)]
        for name in METHODS[first:] + METHODS[:first]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            result = deploy(backbone, base, readers[i % 4], tokens, root+100*i, name)
            torch.cuda.synchronize()
            stats[name]["seconds"].append(time.perf_counter()-tick)
            stats[name]["extra_bytes"].append(torch.cuda.max_memory_allocated()-pre)
            del result
        if not (i+1) % 7:
            print("timed", i+1, {name: round(np.mean(t["seconds"]), 4) for name, t in stats.items()})
    return stats


@torch.no_grad()
def main(data, run, fit, seed):
    require(seed in ROOTS and fit == FIT, "unexpected solver or reader fit")
    start(run, START)
    source = sources()
    fresh = config(HERE/"fresh.json")["test"]
    path = data/"test.csv"
    require(digest(path) == fresh["sha256"] and fresh["rows"] == N, "wrong fresh split")
    readers, hashes = models(data.parent/"readers"/fit)
    if seed == "released":
        base = backbone.released(data).requires_grad_(False)
        solver_sha = backbone.WEIGHTS
    else:
        base = load_base(data, seed)
        solver_sha = SEEDS[seed][1]
    base = base.cuda().eval()
    with torch.enable_grad():
        prime(base)
    dev = table(data, "dev", "question")
    root = ROOTS[seed]
    audit = parity(base, readers, dev[:BATCH], root+100000)
    print("parity", audit)
    save_json(run/"audit.json", audit)
    timing = benchmark(base, readers, dev, root+110000)
    save_json(run/"timing.json", timing)
    x = field(path, "question")
    tokens = torch.as_tensor(x.copy(), dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    arr = {}
    for i in range(0, N, BATCH):
        draw = root + 100*(i//BATCH)
        batch = collect_batch(backbone, base, readers, tokens[i:i+BATCH], draw)
        for key, matrix in batch.items():
            raw = matrix.cpu().numpy()
            if key not in arr:
                arr[key] = np.empty((N, *raw.shape[1:]), dtype=raw.dtype)
            arr[key][i:i+BATCH] = raw
        del batch
        if (i+BATCH) % 256 == 0 or i == 0:
            print("recorded", i+BATCH, round(time.perf_counter()-tick, 2))
    peak = torch.cuda.max_memory_allocated()
    duration = time.perf_counter()-tick
    pred = arr.pop("grids")
    np.savez_compressed(run/"selections.npz", **arr)
    receipt = digest(run/"selections.npz")
    np.savez_compressed(run/"private.npz", grids=pred)
    grids_sha = digest(run/"private.npz")
    print("locked", receipt, grids_sha)
    # First semantic access to a held-out answer, after both output files are sealed.
    verify()
    from evaluators import maze_path
    target = field(path, "answer")
    outcomes = score(pred[None], x, target, maze_path)
    metrics = summarize({k: v[0] for k, v in outcomes.items()}, arr["choice"], arr["route"])
    np.savez_compressed(run/"groups.npz", **arr, **metrics)
    save_json(run/"score.json", dict(
        seed=seed, solver_sha=solver_sha, n=N, batch=BATCH, continued=EXTEND, job=run.name,
        fit=fit, fit_sha=RECEIPT, ema=hashes, methods=METHODS, routes=ROUTES, readers=FIT_SEEDS,
        table=fresh["sha256"], scorer=SCORER, code=source, root=root, timing=timing, audit=audit,
        seconds=duration, peak_bytes=peak, groups_sha=digest(run/"groups.npz"),
        selections_sha=receipt, grids_sha=grids_sha))
    print("complete", run.name)


if __name__ == "__main__":
    arg = sys.argv[4]
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], arg if arg == "released" else int(arg))
