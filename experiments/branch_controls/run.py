"""One-GH200 inference job. Save intact predictions and choices before grading."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from ..decision_stability.model import load_model, read_config, sha256
from .policies import BATCH, COUNTS, DEV_ROOT, HALF, METHODS, N, RANDOM, TEST_ROOT, proposals, solve


HERE = Path(__file__).resolve().parent
TRAIN = "6ea14fec339a09f801c212b1c865ebc69d83416c77d4943bf5b800a663a9a189"
CFG = "811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
WEIGHTS = "20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
REPS = 12
TIMED = tuple(m for m in METHODS if m not in RANDOM[1:])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, d):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def provenance(data, run):
    """Check the frozen source, public cohort audit and original solver files."""
    root = HERE.parents[1]
    code = root/"hashes.txt"
    names = {line.split(maxsplit=1)[1].lstrip("*").removeprefix("./"): line.split()[0]
             for line in code.read_text().splitlines() if line}
    for path in [*map(lambda k: HERE/k, ("run.py", "policies.py", "PLAN.md", "cohort.json")),
                 HERE.parent/"grid_reader/panel.py", HERE.parent/"answer_archive/reader.py",
                 HERE.parent/"decision_stability/model.py", root/"models/recursive_reasoning/trm.py"]:
        require(names.get(str(path.relative_to(root))) == sha256(path), "wrong code: "+path.name)
    copied = run/"code.txt"
    if not copied.exists():
        copied.write_bytes(code.read_bytes())
    require(sha256(code) == sha256(copied), "different code receipts")
    cohort = json.loads((HERE/"cohort.json").read_text())
    require(cohort["n"] == N and len(cohort["order"]) == 64, "cohort metadata")
    files = {"all_config.yaml": CFG, "step_16275": WEIGHTS, "train.npz": TRAIN,
             "fresh.npz": cohort["files"]["fresh"]}
    for name, digest in files.items():
        require(sha256(data/name) == digest, "wrong input: "+name)
    return cohort, dict(code=sha256(code), cohort=sha256(HERE/"cohort.json"), files=files,
                        source=sha256(data/"source.sha256"))


def questions(path, cohort):
    """Exclude answer arrays until after all policies' predictions are locked."""
    with np.load(path, allow_pickle=False) as rec:
        x = rec["x"]
        ids = rec["ids"].astype("U").tolist()
    require(x.shape == (N, 81) and x.dtype.kind in "iu" and x.min() >= 1 and x.max() <= 10,
            "token range")
    require(len(ids) == len(set(ids)) == N and all(len(k) == 64 for k in ids)
            and hashlib.sha256("".join(ids).encode("ascii")).hexdigest() == cohort["order"],
            "test membership")
    clues = (x > 1).sum(1)
    require((clues[:HALF] == 26).all() and (clues[HALF:] == 24).all(), "test stratum order")
    return x.astype(np.uint8)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def panels(model, x, seed):
    """One evaluation panel per policy. Serial controls reuse only their exact archive rows."""
    out = {}
    for name in METHODS:
        if name in ("serial16", "serial26"):
            continue
        p = proposals(model, x, name, seed)
        if p.grids.shape != (len(x), COUNTS[name][0], 81):
            raise ValueError("unexpected number of grids")
        out[name] = (p.grids, p.features[..., 0], p.features[..., 2])
    for name, t in (("serial16", 16), ("serial26", 26)):
        out[name] = tuple(v[:, t-1:t] for v in out["archive"])
    records = {}
    for name in METHODS:
        board, avg, q = out[name]
        records["board_"+name] = board
        records["avg_"+name] = avg.float()
        records["q_"+name] = q.float()
        records["choice_"+name] = avg.argmax(1).byte()
        records["halt_"+name] = q.argmax(1).byte()
    return records


@torch.no_grad()
def benchmark(model, x):
    pre = panels(model, x[:BATCH], DEV_ROOT)
    rows = torch.arange(BATCH, device=x.device)
    for name in METHODS:
        observed = solve(model, x[:BATCH], name, DEV_ROOT)
        idx = pre["choice_"+name].long()
        require(torch.equal(observed, pre["board_"+name][rows, idx]), "standalone "+name)
    require(torch.equal(pre["board_uncertainty"][:, ::3], pre["board_archive"][:, [5, 9, 13]]),
            "parent parity")
    del pre
    stats = {k: dict(seconds=[], extra_bytes=[]) for k in TIMED}
    for i in range(REPS):
        z = x[(i+1)*BATCH:(i+2)*BATCH]
        start = i % len(TIMED)
        for k in TIMED[start:]+TIMED[:start]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = now()
            answer = solve(model, z, k, DEV_ROOT+100*(i+1))
            elapsed = now()-tick
            stats[k]["seconds"].append(elapsed)
            stats[k]["extra_bytes"].append(torch.cuda.max_memory_allocated()-pre)
            del answer
    return stats


def grade(records, y):
    """A complete grid must match all 81 target tokens, including the original clues."""
    out = {}
    for name in METHODS:
        grids = records["board_"+name]
        hits = (grids == y[:, None]).all(-1)
        out["hit_"+name] = hits
        out["different_"+name] = (grids != grids[:, :1]).any((1, 2))
        for key in ("avg_", "q_", "choice_", "halt_"):
            out[key+name] = records[key+name]
    return out


@torch.no_grad()
def main(data, run):
    job = os.environ.get("SLURM_JOB_ID", "")
    require(job.isdecimal() and torch.cuda.is_available()
            and "GH200" in torch.cuda.get_device_name(), "expected Isambard GH200 allocation")
    run.mkdir(parents=True, exist_ok=True)
    require(not any((run/k).exists() for k in ("frozen.json", "choices.npz", "flags.npz", "done.json")),
            "new execution needs a fresh result directory")
    t0 = now()
    cohort, source = provenance(data, run)
    cfg = read_config(data/"all_config.yaml", dict(seq_len=81, vocab_size=11,
                                                   num_puzzle_identifiers=1), BATCH)
    require(cfg["halt_max_steps"] == 16 and cfg["forward_dtype"] == "bfloat16", "native horizon")
    model = load_model(cfg, data/"step_16275", "cuda")
    with np.load(data/"train.npz", allow_pickle=False) as rec:
        dev = torch.as_tensor(rec["x"][32768:36864], device="cuda", dtype=torch.uint8)
    require(dev.shape == (4096, 81), "development slice")
    stats = benchmark(model, dev)
    frozen = dict(job=job, config=cfg, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  source=source, counts=COUNTS, test=N, batch=BATCH, methods=METHODS,
                  random=RANDOM, stream=TEST_ROOT, dev_stream=DEV_ROOT, blocks=REPS,
                  parity=METHODS, times=stats, setup_seconds=now()-t0)
    save(run/"frozen.json", frozen)
    print("locked method", {k: float(1000*np.mean(v["seconds"])/BATCH) for k, v in stats.items()},
          flush=True)

    x_np = questions(data/"fresh.npz", cohort)
    x = torch.as_tensor(x_np, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    tick = now()
    records = {}
    for offset in range(0, N, BATCH):
        block = panels(model, x[offset:offset+BATCH], TEST_ROOT+100*(offset//BATCH))
        for name, v in block.items():
            value = v.cpu().numpy()
            if name not in records:
                records[name] = np.empty((N, *value.shape[1:]), dtype=value.dtype)
            records[name][offset:offset+BATCH] = value
        if offset == 0 or (offset+BATCH) % 512 == 0:
            print("recorded", offset+BATCH, round(now()-tick, 2), flush=True)
    duration, peak = now()-tick, torch.cuda.max_memory_allocated()
    require(all(np.isfinite(v).all() for v in records.values()), "invalid output")
    np.savez_compressed(run/"choices.npz", **records)
    receipt = sha256(run/"choices.npz")
    save(run/"locked.json", dict(choices=receipt, frozen=sha256(run/"frozen.json")))
    print("sealed choices", receipt, flush=True)

    with np.load(data/"fresh.npz", allow_pickle=False) as rec:
        target = rec["y"]
    require(target.shape == x_np.shape and target.dtype.kind in "iu"
            and target.min() >= 2 and target.max() <= 10
            and ((x_np == 1) | (x_np == target)).all(), "invalid target")
    flags = grade(records, target)
    np.savez_compressed(run/"flags.npz", **flags)
    counts = {m: int(flags["hit_"+m][np.arange(N), flags["choice_"+m]].sum()) for m in METHODS}
    save(run/"done.json", dict(frozen, locked=receipt, flags=sha256(run/"flags.npz"),
                               selected=counts, scoring_seconds=duration, peak_bytes=peak,
                               elapsed=now()-t0))
    print("selected", counts, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
