"""Fresh single-device evaluation. Archive private predictions before opening labels."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
START, N, BATCH, REPS = 461179, 8192, 16, 16
SEEDS = (17, 53)
METHODS = ("mixed", "two", "split", "joint")
TEST = "cb186687f44ad3c96e87ca16426bf45b74ca9f1962c92c11bffaab7fabdc7b15"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def benchmark(ops, bases, readers, dev, stream):
    from engine import deploy
    result = {name: dict(seconds=[], extra_bytes=[], peak_bytes=[]) for name in METHODS}
    torch.cuda.synchronize()
    for i in range(REPS):
        x = dev[i*BATCH:(i+1)*BATCH]
        for offset in range(4):
            arm = (i+offset) % 4
            row = result[METHODS[arm]]
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            y = deploy(ops, bases, readers[i//4], x, stream+100*i, arm)
            torch.cuda.synchronize()
            row["seconds"].append(time.perf_counter()-tick)
            peak = torch.cuda.max_memory_allocated()
            row["peak_bytes"].append(peak)
            row["extra_bytes"].append(peak-pre)
            del y
        if not (i+1) % 4:
            print("timed", i+1, flush=True)
    return result


def generate(ops, bases, readers, tokens, stream):
    from engine import collect
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    arrays = {}
    for i in range(0, N, BATCH):
        draw = stream+100*(i//BATCH)
        batch = collect(ops, bases, readers, tokens[i:i+BATCH], draw)
        for key, tensor in batch.items():
            raw = tensor.cpu().numpy()
            if key not in arrays:
                arrays[key] = np.empty((N, *raw.shape[1:]), dtype=raw.dtype)
            arrays[key][i:i+BATCH] = raw
        del batch, tensor
        if not i or not (i+BATCH) % 512:
            print("recorded", i+BATCH, round(time.monotonic()-tick, 2), flush=True)
    require(set(arrays) == {"grids", "energy", "scores", "choices"}, "wrong outputs")
    require(all(np.isfinite(arrays[k]).all() for k in ("scores", "energy"))
            and arrays["choices"].max() < 8, "invalid reader decision")
    for key in ("grids", "energy", "scores"):
        first = arrays[key][..., :4, :] if key == "grids" else arrays[key][..., :4]
        require(np.array_equal(first[:, 0], first[:, 1])
                and np.array_equal(first[:, 0], first[:, 2]), "anchor changed "+key)
    return arrays, time.monotonic()-tick, torch.cuda.max_memory_allocated()


def seal(run, seed, bases, readers, hashes, code, dev, tokens):
    import backbone
    import live
    from branches import SEEDS as SOLVERS
    from engine import preflight
    from feedback import SCORER
    from io_utils import digest, save_json
    run.mkdir()
    stream = 171000000 + seed*1000000
    print("start", run.name, stream, flush=True)
    check = preflight(backbone, bases, readers, dev[:BATCH], stream+100000)
    require(check["canonical"] and check["joint"] and check["standalone"] == 16, "preflight")
    audit = dict(successful=True, seed=stream+100000, engine=check)
    print("verified", audit, flush=True)
    timing = benchmark(backbone, bases, readers, dev, stream+110000)
    save_json(run/"timing.json", timing)
    arrays, seconds, peak = generate(backbone, bases, readers, tokens, stream)
    np.savez_compressed(run/"private.npz", grids=arrays.pop("grids"))
    np.savez_compressed(run/"decisions.npz", **arrays)
    other, = (s for s in SEEDS if s != seed)
    weights = dict(anchor=SOLVERS[seed][1], release=backbone.WEIGHTS, other=SOLVERS[other][1])
    info = dict(job=run.parent.name, seed=seed, root=stream, readers=live.FIT_SEEDS,
                n=N, batch=BATCH, table=TEST, fit=live.FIT, fit_sha=live.RECEIPT, ema=hashes,
                solver_sha=weights, scorer=SCORER, code=code, timing=timing, audit=audit,
                seconds=seconds, peak_bytes=peak, methods=METHODS, clocks=[42],
                decisions_sha=digest(run/"decisions.npz"), grids_sha=digest(run/"private.npz"))
    save_json(run/"sealed.json", info)
    print("sealed", run.name, info["decisions_sha"], info["grids_sha"], flush=True)
    return digest(run/"sealed.json")


def local_first(grids):
    """First equal eligible lane within each four-lane source."""
    n, arms, k, p = grids.shape
    require(arms == 3 and k == 8 and p == 900, "wrong partition")
    grouped = grids.reshape(n, arms, 2, 4, p)
    first = np.empty((n, arms, 2, 4), dtype=np.uint8)
    for lane in range(4):
        equals = (grouped[:, :, :, :lane+1] == grouped[:, :, :, lane:lane+1]).all(-1)
        first[..., lane] = equals.argmax(-1)
    first[:, :, 1] += 4
    return first.reshape(n, arms, 8)


def drift(pred, choices):
    """Changed candidate grids and selected answers, same weights under split vs joint."""
    rows = np.arange(len(pred))[:, None]
    a, b = [pred[rows, arm, choices[:, arm]] for arm in (2, 3)]
    return dict(changed_lanes=int((pred[:, 2] != pred[:, 3]).any(-1).sum()),
                changed_answers=int((a != b).any(-1).sum()))


def grade(run, receipt, x, y):
    from evaluators import maze_path
    from io_utils import digest, save_json
    from live import config
    from metrics import score
    require(digest(run/"sealed.json") == receipt, "seal changed")
    info = config(run/"sealed.json")
    require(digest(run/"decisions.npz") == info["decisions_sha"]
            and digest(run/"private.npz") == info["grids_sha"], "selection or grids changed")
    with np.load(run/"decisions.npz", allow_pickle=False) as a:
        arr = dict(a)
    with np.load(run/"private.npz", allow_pickle=False) as g:
        pred = g["grids"]
    require(pred.shape == (N, 4, 8, 900) and pred.dtype == np.uint8, "bad grids")
    flags = score(pred.transpose(1, 0, 2, 3), x, y, maze_path)
    arr.update({k: v.transpose(1, 0, 2) for k, v in flags.items()})
    arr["first"] = arr["first"].astype(np.uint8)
    arr["first"][:, :3] = local_first(pred[:, :3])
    np.savez_compressed(run/"selections.npz", **arr)
    save_json(run/"score.json", dict(**info, **drift(pred, arr["choices"]),
                                     selections_sha=digest(run/"selections.npz")))
    print("scored", run.name, flush=True)


@torch.no_grad()
def main(root, top):
    import backbone
    import live
    from branches import load_base, prime
    from feedback import verify
    from io_utils import digest, save_json, start, table
    start(top, START)
    verify()
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != "hashes.txt")
    code = {p.name: digest(p) for p in files}
    data = root/"data"
    path = data/"test.csv"
    fresh = live.config(HERE/"fresh.json")["test"]
    require(fresh["sha256"] == digest(path) == TEST and fresh["rows"] == N == live.N
            and fresh["seed"] == 8059631 and fresh["excludes"] == 283672
            and BATCH == live.BATCH and live.FIT_SEEDS == (17, 53, 79, 107), "wrong panel")
    readers, hashes = live.models(root/"readers"/live.FIT)
    models = {seed: load_base(data, seed).cuda().eval() for seed in SEEDS}
    released = backbone.released(data).requires_grad_(False).cuda().eval()
    with torch.enable_grad():
        for base in (*models.values(), released):
            prime(base)
    dev = table(data, "dev", "question")
    x = live.field(path, "question")
    tokens = torch.as_tensor(x.copy(), dtype=torch.int64, device="cuda")
    seals = {}
    for seed, other in (SEEDS, SEEDS[::-1]):
        bases = (models[seed], released, models[other])
        seals[str(seed)] = seal(top/str(seed), seed, bases, readers, hashes, code, dev, tokens)
    save_json(top/"seals.json", seals)
    # First semantic access to a held-out answer, after both anchor deployments.
    target = live.field(path, "answer")
    for name, sha in seals.items():
        grade(top/name, sha, x, target)
    print("complete", top.name, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
