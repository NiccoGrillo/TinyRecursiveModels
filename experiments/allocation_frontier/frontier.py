"""Fresh held-out confirmation. The flat worker reads only frozen artifacts."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import backbone
import live
import rollout
from adaptive import BATCH, EXTEND, Bank
from branches import load_base, prime, SEEDS
from feedback import SCORER, verify
from history import FIT_SEEDS
from io_utils import digest, save_json, start, table
from live import FIT, RECEIPT, N, config, require
from metrics import score
from priority import FEATURES, STATS, weights
from paths import (CAPACITY, METHODS, POLICY, REPS, ROOTS, ROUTES, START, TEST,
                   collect, deploy, selected)

HERE = Path(__file__).resolve().parent


def frozen(hashes):
    path = HERE/"policy.json"
    require(digest(path) == POLICY, "wrong frozen policy")
    obj = config(path)
    require(obj["reader_fit"] == FIT and obj["receipt"] == RECEIPT and obj["ema"] == hashes
            and obj["seeds"] == list(FIT_SEEDS) and obj["features"] == list(FEATURES)
            and obj["components"] == list(STATS) and len(obj["policies"]) == 4,
            "wrong reader alignment or features")
    return [weights(q, "cuda") for q in obj["policies"]]


def preflight(base, readers, params, x, seed):
    items = collect(backbone, base, readers, x, seed, params)
    e, y, _ = live.simulate(base, x, seed)
    require(torch.equal(y, items["grids"][:, :24]) and torch.equal(e, items["energy"][:, :24]),
            "native solver replay")
    start = Bank(e[:, :8].contiguous(), y[:, :8].contiguous())
    for j, model in enumerate(readers):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = model(x, y, e)
        require(torch.equal(ref.choose(), items["choice"][:, METHODS.index("full"), j].long()),
                "full reader identity")
        idx, f, p, priority, subsets = rollout.early(model, x, start, params[j])
        require(torch.equal(idx, items["choice"][:, 0, j].long())
                and torch.equal(f, items["features"][:, j])
                and torch.equal(p, items["probs"][:, j])
                and torch.allclose(priority[:, :2], items["priority"][:, :, j],
                                   rtol=1e-12, atol=1e-12), "frozen prefix mismatch")
        masks = torch.zeros((BATCH, 2), dtype=torch.bool, device=x.device)
        masks.scatter_(0, subsets[:2].T, True)
        require(torch.equal(masks, items["route"][:, :, j]), "wrong routing")
        for method in METHODS:
            result = deploy(backbone, base, model, x, seed, params[j], method)
            require(torch.equal(result, selected(items, method, j)), "standalone parity "+method)
    for j, name in enumerate(("gain", "risk", "wide16")):
        old = rollout.deploy(backbone, base, readers[j], x, seed, params[j],
                             "wide" if name == "wide16" else name)
        require(torch.equal(old, selected(items, name, j)), "previous implementation "+name)
    grids = items["grids"]
    return dict(seed=seed, native=True, standalone=METHODS, reader_checks=len(readers),
                previous=["gain", "risk", "wide16"], compact_drift=int(items["compact_drift"].sum()),
                wide16_drift=int((grids[:, :8] != grids[:, 24:32]).any(-1).sum()),
                wide18_drift=int((grids[:, 24:40] != grids[:, 40:56]).any(-1).sum()))


def benchmark(base, readers, params, dev, root):
    timing = {k: dict(seconds=[], extra_bytes=[], peak_bytes=[]) for k in METHODS}
    torch.cuda.synchronize()
    for i in range(REPS):
        first, j = i % len(METHODS), (i+i//len(METHODS)) % 4
        x = dev[i*BATCH:(i+1)*BATCH]
        for name in METHODS[first:]+METHODS[:first]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            result = deploy(backbone, base, readers[j], x, root+100*i, params[j], name)
            torch.cuda.synchronize()
            timing[name]["seconds"].append(time.perf_counter()-tick)
            peak = torch.cuda.max_memory_allocated()
            timing[name]["extra_bytes"].append(peak-pre)
            timing[name]["peak_bytes"].append(peak)
            del result
        if (i+1) % len(METHODS) == 0:
            print("timed", i+1, flush=True)
    return timing


@torch.no_grad()
def main(root, run, seed):
    require(seed in ROOTS and len(FIT_SEEDS) == 4, "unregistered evaluation")
    start(run, START)
    source = live.sources()
    source["policy.json"] = digest(HERE/"policy.json")
    readers, hashes = live.models(root/"readers"/FIT)
    verify()
    params = frozen(hashes)
    data = root/"data"
    path = data/"test.csv"
    fresh = config(HERE/"fresh.json")["test"]
    require(fresh["sha256"] == digest(path) == TEST and fresh["rows"] == N == 8192
            and fresh["seed"] == 8056631 and fresh["excludes"] == 242712
            and not (data/"train.csv").exists(), "wrong fresh test")
    base = load_base(data, seed).cuda().eval()
    with torch.enable_grad():
        prime(base)
    stream = ROOTS[seed]
    dev = table(data, "dev", "question")
    audit = preflight(base, readers, params, dev[:BATCH], stream+100000)
    save_json(run/"audit.json", audit)
    print("verified", audit, flush=True)
    timing = benchmark(base, readers, params, dev, stream+110000)
    save_json(run/"timing.json", timing)

    x = live.field(path, "question")
    tokens = torch.as_tensor(x.copy(), dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    arr = {}
    for i in range(0, N, BATCH):
        draw = stream+100*(i//BATCH)
        batch = collect(backbone, base, readers, tokens[i:i+BATCH], draw, params)
        for key, tensor in batch.items():
            raw = tensor.cpu().numpy()
            if key not in arr:
                arr[key] = np.empty((N, *raw.shape[1:]), dtype=raw.dtype)
            arr[key][i:i+BATCH] = raw
        del batch
        if i == 0 or (i+BATCH) % 256 == 0:
            print("recorded", i+BATCH, round(time.monotonic()-tick, 2), flush=True)
    duration = time.monotonic()-tick
    peak = torch.cuda.max_memory_allocated()
    pred = arr.pop("grids")
    require(pred.shape == (N, CAPACITY, 900) and pred.dtype == np.uint8
            and all(np.isfinite(v).all() for v in arr.values()), "invalid predictions")
    np.savez_compressed(run/"selections.npz", **arr)
    receipt = digest(run/"selections.npz")
    np.savez_compressed(run/"private.npz", grids=pred)
    grids_sha = digest(run/"private.npz")
    print("locked", receipt, grids_sha, flush=True)

    from evaluators import maze_path
    target = live.field(path, "answer")
    out = score(pred[None], x, target, maze_path)
    np.savez_compressed(run/"groups.npz", **{k: v[0] for k, v in out.items()})
    save_json(run/"score.json", dict(
        job=run.name, seed=seed, solver_sha=SEEDS[seed][1], root=stream,
        policy_sha=POLICY, readers=FIT_SEEDS, fit=FIT, fit_sha=RECEIPT, ema=hashes, table=TEST,
        n=N, batch=BATCH, continued=EXTEND, methods=METHODS, routes=ROUTES,
        code=source, scorer=SCORER, timing=timing, audit=audit, peak_bytes=peak,
        seconds=duration, selections_sha=receipt, grids_sha=grids_sha,
        groups_sha=digest(run/"groups.npz")))
    print("complete", run.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
