"""One Isambard job per continued EBR. Fit on old panels, freeze, evaluate live."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import backbone
import live
from adaptive import BATCH, EXTEND, Bank, read
from branches import load_base, prime, SEEDS
from feedback import SCORER, verify
from history import FIT_SEEDS
from io_utils import digest, save_json, start, table, manifest
from live import FIT, RECEIPT, N, config, require
from metrics import score
from priority import (FEATURES, STATS, METHODS, ROUTES, PENALTIES, RARE, FOLDS,
                      early_features, fit_policy, weights, forecasts)
from rollout import collect, deploy

HERE = Path(__file__).resolve().parent
BANK = "9673365"
DIGEST = "90af5c665c3519a435eed989103ce7ae3dbf57badfc1f6e326cee8e8c1a384c6"
TEST = "92db265f3cae4edfa0a431a35ff0efe8875aad52ff02cb0cb70c821e91076af6"
ROOTS = {17: 15100017, 53: 15100053}
REPS, START = 24, 451687


def load_panels(root, split, readers):
    """Bank-only extraction. No access to new layouts, future features or a pooled reader."""
    receipt = root/"summary.json"
    require(root.name == BANK and digest(receipt) == DIGEST, "wrong generation archive")
    summary = config(receipt)
    require(summary["scorer"] == SCORER and summary["times"] == [42, 84, 168], "bank identity")
    size, offset = {"train": (8192, 0), "dev": (256, 256)}[split]
    result = []
    for i, seed in enumerate((17, 53)):
        info, = [v for v in summary["rows"] if v["split"] == split and v["seed"] == seed]
        path = root/f"{split}_{seed}.npz"
        require(info["first"] == offset+i*size and info["n"] == size
                and info["sha"] == digest(path) and info["data"] == manifest(split)["sha256"],
                "inconsistent collector receipt")
        with np.load(path, allow_pickle=False) as archive:
            x, y, e, hit = [torch.as_tensor(archive[k], device="cuda")
                            for k in ("x", "grids", "energy", "strict")]
        require(x.shape == (size, 900) and y.shape == (size, 24, 900)
                and e.shape == hit.shape == (size, 24) and hit.dtype == torch.bool
                and torch.isfinite(e).all().item(), "wrong training shape or dtype")
        for j in range(0, size, BATCH):
            sl = slice(j, j+BATCH)
            tokens, truth = x[sl].long(), hit[sl]
            prefix = Bank(e[sl, :8].contiguous(), y[sl, :8].contiguous())
            bank = Bank(e[sl], y[sl])
            f, short, full = [], [], []
            for model in readers:
                d = read(model, tokens, prefix, 8, 42)
                idx = d.choose()
                f.append(early_features(prefix, d, idx))
                short.append(truth.gather(1, idx[:, None]).squeeze(1))
                end = read(model, tokens, bank, 8, 168).choose()
                full.append(truth.gather(1, end[:, None]).squeeze(1))
            result.append(tuple(torch.stack(v, 1).cpu().numpy() for v in (f, short, full)))
        print("bank", split, seed, size, flush=True)
    return tuple(np.concatenate(a, 0) for a in zip(*result, strict=True))


def train(bank, run, readers, hashes):
    t = time.monotonic()
    f, stop, full = load_panels(bank, "train", readers)
    policies = []
    for j, seed in enumerate(FIT_SEEDS):
        policies.append(fit_policy(f[:, j], stop[:, j], full[:, j]))
        print("fit", seed, {key: (row["positives"], row["n"], row["penalty"])
                            for key, row in policies[-1].items()})
    saved = run/"policy.json"
    save_json(saved, dict(reader_fit=FIT, receipt=RECEIPT, ema=hashes, seeds=FIT_SEEDS,
                          bank=BANK, bank_sha=DIGEST, features=FEATURES, components=STATS,
                          penalties=PENALTIES, rare=RARE, folds=FOLDS, policies=policies))
    # Retain exactly the serialized parameters. Development scores do not choose a checkpoint.
    params = [weights(q, "cuda") for q in config(saved)["policies"]]
    df, ds, dl = load_panels(bank, "dev", readers)
    sanity = []
    for j, q in enumerate(params):
        p, priorities = forecasts(torch.as_tensor(df[:, j], device="cuda"), q)
        require(torch.isfinite(priorities).all().item() and torch.isfinite(p).all().item(),
                "invalid development predictions")
        true = dl[:, j].astype(float) - ds[:, j].astype(float)
        predicted = priorities[:, 0].cpu().numpy()
        sanity.append(dict(n=len(df), wrong=int((~ds[:, j]).sum()),
                           gains=int((true > 0).sum()), harms=int((true < 0).sum()),
                           mean_gain=float(true.mean()), predicted_gain=float(predicted.mean()),
                           mean_error_prob=float(p[:, 0].mean())))
    save_json(run/"development.json", sanity)
    return params, digest(saved), time.monotonic()-t


def preflight(base, readers, params, x, seed):
    items = collect(backbone, base, readers, x, seed, params)
    e, y, _ = live.simulate(base, x, seed)
    rows = torch.arange(BATCH, device=x.device)
    for j, reader in enumerate(readers):
        for i, t in enumerate((42, 168)):
            n = 8 if not i else 24
            block = Bank(e[:, :n].contiguous(), y[:, :n].contiguous())
            decision = read(reader, x, block, 8, t)
            idx = decision.choose()
            require(torch.equal(y[rows, idx], items["grids"][:, i, j]), "native reader mismatch")
            if i == 0:
                require(torch.equal(early_features(block, decision, idx), items["features"][:, j]),
                        "prefix parity")
    for i, name in enumerate(METHODS):
        j = i % len(readers)
        answer = deploy(backbone, base, readers[j], x, seed, params[j], name)
        require(torch.equal(answer, items["grids"][:, i, j]), "standalone parity "+name)
    return dict(seed=seed, native=True, standalone=METHODS,
                compact_drift=int(items["compact_drift"].sum()))


def benchmark(base, readers, params, dev, root):
    timing = {k: dict(seconds=[], extra_bytes=[]) for k in METHODS}
    torch.cuda.synchronize()
    for i in range(REPS):
        first, j = i % len(METHODS), i % len(readers)
        x = dev[i*BATCH:(i+1)*BATCH]
        for name in METHODS[first:]+METHODS[:first]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            result = deploy(backbone, base, readers[j], x, root+100*i, params[j], name)
            torch.cuda.synchronize()
            timing[name]["seconds"].append(time.perf_counter()-tick)
            timing[name]["extra_bytes"].append(torch.cuda.max_memory_allocated()-pre)
            del result
        if (i+1) % len(METHODS) == 0:
            print("timed", i+1, flush=True)
    return timing


@torch.no_grad()
def main(root, run, seed):
    require(seed in ROOTS and len(FIT_SEEDS) == 4, "unregistered evaluation")
    start(run, START)
    source = live.sources()
    source.update({name: digest(HERE/name) for name in ("VALUE.md", "value.json")})
    readers, hashes = live.models(root/"readers"/FIT)
    verify()
    params, policy_sha, train_seconds = train(root/"bank"/BANK, run, readers, hashes)
    print("sealed policy", policy_sha, train_seconds, flush=True)

    data = root/"data"
    path = data/"test.csv"
    fresh = config(HERE/"value.json")["test"]
    require(fresh["sha256"] == digest(path) == TEST and fresh["rows"] == N == 8192
            and fresh["seed"] == 8053631 and fresh["excludes"] == 209944, "wrong fresh test")
    base = load_base(data, seed).cuda().eval()
    with torch.enable_grad():
        prime(base)
    stream = ROOTS[seed]
    dev = table(data, "dev", "question")
    audit = preflight(base, readers, params, dev[:BATCH], stream+100000)
    save_json(run/"audit.json", audit)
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
    require(all(np.isfinite(v).all() for v in arr.values()), "invalid predictions")
    np.savez_compressed(run/"selections.npz", **arr)
    receipt = digest(run/"selections.npz")
    np.savez_compressed(run/"private.npz", grids=pred)
    grids_sha = digest(run/"private.npz")
    print("locked", receipt, grids_sha, flush=True)
    from evaluators import maze_path
    target = live.field(path, "answer")
    out = score(pred.reshape(1, N, -1, 900), x, target, maze_path)
    for key in ("strict", "shortest", "exact"):
        arr[key] = out[key].reshape(N, len(METHODS), len(FIT_SEEDS))
    np.savez_compressed(run/"groups.npz", **arr)
    save_json(run/"score.json", dict(
        job=run.name, seed=seed, solver_sha=SEEDS[seed][1], root=stream,
        bank=BANK, bank_sha=DIGEST, policy_sha=policy_sha, train_seconds=train_seconds,
        readers=FIT_SEEDS, fit=FIT, fit_sha=RECEIPT, ema=hashes, table=TEST,
        n=N, batch=BATCH, continued=EXTEND, methods=METHODS, routes=ROUTES,
        code=source, scorer=SCORER, timing=timing, audit=audit, peak_bytes=peak,
        seconds=duration, selections_sha=receipt, grids_sha=grids_sha,
        groups_sha=digest(run/"groups.npz")))
    print("complete", run.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
