"""Full original-order Sudoku-Extreme exact evaluation on one GH200 per shard.

Run once per shard with 'DATA_DIR TEST_CSV RUN --shard I --shards K'. Merge
complete receipts with 'merge REPORT_JSON RUN1 RUN2 ...'. Test data, predictions
and per-row outcomes remain private. All five methods are frozen before scoring.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

N = 422786
BATCH = 64
TEST_REVISION = "58942f96baeb572ca3127e2a9e9c70f330783d6b"
TEST_HASH = "a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8"
CHECKPOINT_REVISION = "256f32fcbe7123e8bf8c449410773a5ad311dbc5"
FILES = {
    "step_16275": "20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf",
    "all_config.yaml": "811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777",
    "train.npz": "6ea14fec339a09f801c212b1c865ebc69d83416c77d4943bf5b800a663a9a189",
}
# Candidates, total macro updates, serial dependency depth.
POLICIES = {
    "serial16": ("TRM-MLP · native 16", 1, 16, 16),
    "serial26": ("TRM-MLP · extended 26", 1, 26, 26),
    "uncertainty": ("Uncertainty forks", 9, 26, 16),
    "views": ("Two equivalent views", 26, 26, 13),
    "hybrid": ("Two views with forks", 6, 26, 11),
}
SEED = 513761
DRAWS = 20000
BOOT_SEED = 27611


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def bounds(shard, shards):
    """Split only at global batch boundaries. Seeds never depend on shard count."""
    blocks = math.ceil(N/BATCH)
    require(0 <= shard < shards <= blocks, "invalid shard index or count")
    return (blocks*shard//shards)*BATCH, min(N, (blocks*(shard+1)//shards)*BATCH)


def column(path, start, stop, answers=False):
    """Same tokenization as dataset/build_sudoku_dataset.py. No row filtering."""
    digits = set("123456789" if answers else "0123456789")
    result = np.empty((stop-start, 81), dtype=np.uint8)
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader, None) == ["source", "question", "answer", "rating"], "header")
        count = 0
        for i, row in enumerate(reader):
            count += 1
            if start <= i < stop:
                require(len(row) == 4, "CSV field count")
                text = row[2] if answers else row[1].replace(".", "0")
                require(len(text) == 81 and not set(text)-digits, f"invalid CSV row {i}")
                result[i-start] = np.frombuffer(text.encode("ascii"), np.uint8) - 47
    require(count == N and 0 <= start < stop <= count, "incorrect official row count")
    if not answers:
        require((result == 1).any(1).all(), "expected at least one blank per board")
    return result


def method_info(method):
    title, candidates, total, depth = POLICIES[method]
    return dict(id=method, name=title, candidates=candidates, depth=depth, total_steps=total,
                module_calls=21*total, block_calls=42*total, module_depth=21*depth,
                block_depth=42*depth, uses_symmetry=method in ("views", "hybrid"))


def matches(predictions, target):
    require(predictions.shape == target.shape and target.shape[1:] == (81,), "grid dimensions")
    require(predictions.dtype == np.uint8 and predictions.max() <= 10, "prediction tokens")
    return (predictions == target).all(1)


def paired(hits):
    """Wins and losses on paired rows. Method order is fixed before scoring."""
    records = []
    for b, a in itertools.combinations(hits, 2):
        records.append(dict(a=a, b=b, wins=int((hits[a] & ~hits[b]).sum()),
                            losses=int((hits[b] & ~hits[a]).sum())))
    return records


def intervals(pair, n):
    # The indicator difference per board is +1, -1 or zero. Multinomial sampling
    # reproduces resampling intact paired boards without a draws × n matrix.
    w, l = pair["wins"], pair["losses"]
    require(min(w, l) >= 0 and w+l <= n, "invalid paired switches")
    bounds95 = [None, None]
    if w+l and max(w, l) != n:
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.multinomial(n, [w/n, l/n, 1-(w+l)/n], size=DRAWS)
        bounds95 = np.quantile(100*(draws[:, 0]-draws[:, 1])/n, [.025, .975]).tolist()
    return dict(pair, n=n, delta=100*(w-l)/n, low=bounds95[0], high=bounds95[1], level=95)


def check_source():
    root = Path(__file__).resolve().parents[2]
    listing = root/"hashes.txt"
    names = {}
    for line in listing.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(name not in names and not Path(name).is_absolute() and ".." not in Path(name).parts,
                "invalid source manifest")
        require(sha(root/name) == digest, "source changed: "+name)
        names[name] = digest
    for name in ("experiments/official_eval/sudoku.py", "experiments/branch_controls/policies.py",
                 "experiments/decision_stability/model.py", "experiments/grid_reader/panel.py",
                 "models/recursive_reasoning/trm.py"):
        require(name in names, "incomplete source manifest")
    return sha(listing)


def parity(model, dev):
    """Require the upstream ACT evaluation wrapper and our full-carry adapter to agree."""
    import torch
    from ..branch_controls.policies import solve
    from ..grid_reader.panel import inputs

    batch = inputs(dev)
    with torch.device(dev.device):
        carry = model.model.initial_carry(batch)
    for _ in range(16):
        carry, result = model.model(carry, batch)
    require(bool(carry.halted.all()) and bool((carry.steps == 16).all()), "native horizon")
    native = result["logits"].argmax(-1).byte()
    require(torch.equal(native, solve(model, dev, "serial16", SEED)), "upstream parity failed")


def now():
    import torch
    torch.cuda.synchronize()
    return time.perf_counter()


def run(args):
    import torch
    from ..branch_controls.policies import BATCH as FROZEN_BATCH, COUNTS, DEV_ROOT, TEST_ROOT, solve
    from ..decision_stability.model import load_model, read_config

    job = os.environ.get("SLURM_JOB_ID", "")
    require(job.isdecimal() and torch.cuda.is_available()
            and "GH200" in torch.cuda.get_device_name(), "expected a GH200 allocation")
    t0 = now()
    data, test, out = args.data, args.test, args.run
    methods = tuple(args.methods)
    require(len(set(methods)) == len(methods), "duplicated method")
    require(BATCH == FROZEN_BATCH and SEED == TEST_ROOT and
            all(COUNTS[m] == POLICIES[m][1:] for m in methods), "changed method schedule")
    start, stop = bounds(args.shard, args.shards)
    n = stop-start
    out.mkdir(parents=True, exist_ok=True)
    require(not any((out/p).exists() for p in ("frozen.json", "predictions.npz", "done.json",
                                              "locked.json", "flags.npz")), "fresh output required")
    print("job", job, "rows", start, "to", stop, "methods", methods, flush=True)
    code = check_source()
    require(args.sha256 == TEST_HASH and sha(test) == TEST_HASH, "wrong Sudoku-Extreme test.csv")
    for key, digest in FILES.items():
        require(sha(data/key) == digest, "unexpected input: "+key)
    cfg = read_config(data/"all_config.yaml", dict(seq_len=81, vocab_size=11,
                                                   num_puzzle_identifiers=1), BATCH)
    require(cfg["halt_max_steps"] == 16 and cfg["forward_dtype"] == "bfloat16" and
            cfg["mlp_t"] and (cfg["H_cycles"], cfg["L_cycles"], cfg["L_layers"]) == (3, 6, 2),
            "TRM-MLP schedule")
    model = load_model(cfg, data/"step_16275", "cuda")
    require((model.module_calls_per_macro, model.block_calls_per_macro) == (21, 42),
            "module count mismatch")
    with np.load(data/"train.npz", allow_pickle=False) as rec:
        dev = torch.as_tensor(rec["x"][32768:32768+3*BATCH], device="cuda", dtype=torch.uint8)
    require(dev.shape == (3*BATCH, 81), "warmup data")
    parity(model, dev[:BATCH])
    print("native ACT parity passed", flush=True)
    warm = {m: [] for m in methods}
    for i, x in enumerate(dev.split(BATCH)):
        for m in methods:
            tick = now()
            solve(model, x, m, DEV_ROOT+100*i)
            warm[m].append(now()-tick)
    prediction = sum(v[-1] for v in warm.values())*math.ceil(n/BATCH)
    meta = dict(job=job, shard=args.shard, shards=args.shards, start=start, stop=stop, n=n,
                dataset="sapientinc/sudoku-extreme", split="test", revision=TEST_REVISION,
                test_sha256=TEST_HASH, model="gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp",
                model_revision=CHECKPOINT_REVISION, files=FILES, code=code, config=cfg,
                batch=BATCH, methods=list(methods), seed=SEED, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), parity=True, warmup_seconds=warm, projected_seconds=prediction)
    save(out/"frozen.json", meta)
    print("locked", methods, "projected minutes", round(prediction/60, 1), flush=True)
    x_np = column(test, start, stop)
    x = torch.as_tensor(x_np, device="cuda")
    predictions = {m: np.empty_like(x_np) for m in methods}
    seconds = {m: 0. for m in methods}
    peaks = {m: 0 for m in methods}
    tick = now()
    for i, batch in enumerate(x.split(BATCH)):
        idx = start//BATCH+i
        offset = idx % len(methods)
        for m in methods[offset:]+methods[:offset]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            begin = now()
            answer = solve(model, batch, m, SEED+100*idx)
            seconds[m] += now()-begin
            peaks[m] = max(peaks[m], torch.cuda.max_memory_allocated()-pre)
            predictions[m][i*BATCH:i*BATCH+len(batch)] = answer.cpu().numpy()
            del answer
        seen = min(n, (i+1)*BATCH)
        if i == 0 or seen % 2048 == 0 or seen == n:
            elapsed = now()-tick
            print(f"recorded {seen}/{n} · {elapsed:.1f} s · {elapsed*(n-seen)/seen/60:.1f} min left",
                  flush=True)
    np.savez(out/"predictions.npz", **predictions)
    frozen = sha(out/"frozen.json")
    locked = sha(out/"predictions.npz")
    save(out/"locked.json", dict(frozen=frozen, predictions=locked))
    print("sealed predictions", locked, flush=True)
    require(sha(test) == TEST_HASH, "test changed")
    target = column(test, start, stop, answers=True)
    require(np.all((x_np == 1) | (x_np == target)), "inconsistent clues")
    hits = {m: matches(predictions[m], target) for m in methods}
    np.savez_compressed(out/"flags.npz", **hits)
    rows = []
    for m in methods:
        solved = int(hits[m].sum())
        rows.append(dict(method_info(m), count=solved, n=n, exact=100*solved/n,
                         seconds=seconds[m], ms=1000*seconds[m]/n, peak_bytes=int(peaks[m])))
    report = dict(meta, locked=locked, frozen=frozen, flags=sha(out/"flags.npz"),
                  rows=rows, comparisons=paired(hits), elapsed=now()-t0)
    save(out/"done.json", report)
    print("finished", job, n, "puzzles", round(report["elapsed"], 1), "seconds", flush=True)


def merge(parts):
    """Combine only matching, complete, disjoint contiguous official row ranges."""
    parts = sorted(parts, key=lambda x: x["shard"])
    k = len(parts)
    require(k and [s["shard"] for s in parts] == list(range(k)), "missing or repeated shard")
    require(len({s["job"] for s in parts}) == k, "repeated job")
    reference = parts[0]
    methods = reference["methods"]
    require(methods and len(methods) == len(set(methods)) and set(methods) <= POLICIES.keys(),
            "policy list")
    shared = {key: reference[key] for key in ("dataset", "split", "revision", "test_sha256",
              "model", "model_revision", "files", "code", "config", "batch", "methods", "seed",
              "gpu", "torch", "parity")}
    require(shared["test_sha256"] == TEST_HASH and shared["files"] == FILES and
            shared["revision"] == TEST_REVISION and shared["model_revision"] == CHECKPOINT_REVISION
            and shared["seed"] == SEED and shared["batch"] == BATCH and shared["parity"] is True,
            "unrecognized inputs or protocol")
    expected = [(a, b) for b, a in itertools.combinations(methods, 2)]
    for i, s in enumerate(parts):
        start, stop = bounds(i, k)
        require(s["shards"] == k and [s["start"], s["stop"], s["n"]] == [start, stop, stop-start],
                "incomplete partition")
        require(all(s[key] == value for key, value in shared.items()), "mixed study conditions")
        require([r["id"] for r in s["rows"]] == methods, "missing method")
        counts = {}
        for r in s["rows"]:
            m = r["id"]
            n, count = r["n"], r["count"]
            require(n == s["n"] and isinstance(count, int) and 0 <= count <= n
                    and all(r[key] == v for key, v in method_info(m).items())
                    and r["seconds"] > 0 and math.isfinite(r["seconds"]) and r["peak_bytes"] >= 0
                    and math.isclose(r["ms"], 1000*r["seconds"]/n)
                    and math.isclose(r["exact"], 100*count/n), "invalid method result")
            counts[m] = count
        require([(v["a"], v["b"]) for v in s["comparisons"]] == expected, "missing paired results")
        for p in s["comparisons"]:
            a, b = counts[p["a"]], counts[p["b"]]
            w, l = p["wins"], p["losses"]
            require(w-l == a-b and 0 <= w <= min(a, s["n"]-b) and 0 <= l <= min(b, s["n"]-a),
                    "paired counts")
    rows = []
    for j, m in enumerate(methods):
        values = [s["rows"][j] for s in parts]
        solved = sum(v["count"] for v in values)
        seconds = sum(v["seconds"] for v in values)
        rows.append(dict(method_info(m), count=solved, n=N, exact=100*solved/N,
                         seconds=seconds, ms=1000*seconds/N, peak_bytes=max(v["peak_bytes"] for v in values)))
    pairs = []
    for j, (a, b) in enumerate(expected):
        wins = sum(s["comparisons"][j]["wins"] for s in parts)
        losses = sum(s["comparisons"][j]["losses"] for s in parts)
        pairs.append(intervals(dict(a=a, b=b, wins=wins, losses=losses), N))
    receipts = [{key: p[key] for key in ("job", "start", "stop", "shard", "frozen", "locked",
                                          "flags", "elapsed")} for p in parts]
    return dict(shared, n=N, jobs=[s["job"] for s in parts], shards=receipts,
                rows=rows, comparisons=pairs, bootstrap_seed=BOOT_SEED, draws=DRAWS,
                timing="Synchronized GH200 wall time from resident inputs to a selected whole grid. "
                       "Each policy ran separately. Includes view transforms and selection. "
                       "Three warmup batches, copies to CPU, storage and scoring excluded. "
                       "Times sum across shards before division by the 422,786 original boards.",
                scope="Public test benchmark with previous project exposure. Third-party checkpoint. "
                      "Raw exact match across all 81 predictions. No validity checker at selection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["merge"]:
        parser.add_argument("out", type=Path)
        parser.add_argument("receipts", nargs="+", type=Path)
        args = parser.parse_args(sys.argv[2:])
        paths = [p/"done.json" if p.is_dir() else p for p in args.receipts]
        report = merge([json.loads(p.read_text()) for p in paths])
        report["receipt_sha256"] = sorted(sha(p) for p in paths)
        require(not args.out.exists(), "use a fresh report path")
        save(args.out, report)
        print([(r["id"], r["exact"], r["ms"]) for r in report["rows"]])
        return
    parser.add_argument("data", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sha256", default=TEST_HASH)
    parser.add_argument("--methods", nargs="+", choices=list(POLICIES), default=list(POLICIES))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    import torch
    with torch.no_grad():
        run(args)


if __name__ == "__main__":
    main()
