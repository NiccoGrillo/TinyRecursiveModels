"""C6 training-only bank. Each global block fixes all draws and replay boundaries.

Flat stage CLI: python -Bu c6_mine.py DATA PARENTS CASES SHARD RUN PRIOR DEADLINE
PRIOR is 'none' or an interrupted job directory. DEADLINE is Unix seconds.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

SEED, DRAW, BATCH, BLOCK, STRIDE = 17, 510000000, 16, 1024, 256
SHARDS, ROWS, LENGTH = 4, 131072, 900
FIELDS = ("grid", "p", "valid")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for page in iter(lambda: f.read(2**20), b""):
            h.update(page)
    return h.hexdigest()


def inputs(cases, shard):
    manifest = cases / "manifest.json"
    cfg = json.loads(manifest.read_text())
    require(0 <= shard < SHARDS and len(cfg["shards"]) == SHARDS
            and cfg["total_rows"] == SHARDS*ROWS and cfg["rows_per_shard"] == ROWS
            and not (cases/"test.csv").exists(), "unexpected training pool")
    entry = cfg["shards"][shard]
    name = f"train-{shard}.bin"
    require(entry["file"] == name and entry["index"] == shard and entry["rows"] == ROWS,
            "wrong shard")
    path = cases / name
    require(path.stat().st_size == 2*ROWS*LENGTH and digest(path) == entry["sha256"],
            "changed training shard")
    xy = np.fromfile(path, dtype=np.uint8).reshape(ROWS, 2, LENGTH)
    x, y = xy[:, 0], xy[:, 1]
    require(x.min() >= 1 and x.max() <= 4 and np.all((x == 3).sum(1) == 1)
            and np.all((x == 4).sum(1) == 1)
            and np.all((x == y) | ((x == 2) & (y == 5)))
            and np.all((y == 5).any(1)), "invalid training tokens")
    require(len({hashlib.sha256(row).digest() for row in x}) == ROWS, "duplicate training layout")
    return torch.from_numpy(xy), digest(manifest), entry["sha256"]


def control_mask(start, n):
    """One uniformly preselected example per disjoint 256 rows."""
    require(start % BLOCK == 0 and 0 < n <= BLOCK, "unaligned block")
    gen = torch.Generator().manual_seed(519000000 + start//BLOCK)
    size = torch.arange(0, n, STRIDE)
    picks = size + torch.randint(STRIDE, (len(size),), generator=gen)
    if n % STRIDE:
        picks[-1] = size[-1] + torch.randint(n % STRIDE, (), generator=gen)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[picks] = True
    return mask


def draw(start, batch, retry):
    require(start % BLOCK == 0 and 0 <= batch < BLOCK//BATCH, "invalid draw")
    return DRAW + 40*(start//BATCH + batch) + (10 if retry else 0)


@torch.no_grad()
def wave(x, y, base, k, start, source_bank, strict, audit, log=None):
    records = []
    for i, lo in enumerate(range(0, len(x), BATCH)):
        batch = x[lo:lo+BATCH]
        # Fixed CUDA shapes for both solvers. Throw away padded lanes before scoring.
        n = len(batch)
        if n < BATCH:
            batch = torch.cat((batch, batch[-1:].expand(BATCH-n, -1)))
        seed = draw(start, i, k == 3)
        out = source_bank(base, batch, seed, k)
        if audit and i == 0:
            check = source_bank(base, batch, seed, k)
            require(all(torch.equal(v, check[key]) for key, v in out.items()), "native replay")
        p, grid = out["p"][:n], out["grid"][:n]
        require(p.shape == (n, k, LENGTH, 3, 6) and p.dtype == torch.float16
                and grid.shape == (n, k, LENGTH) and grid.dtype == torch.uint8
                and torch.isfinite(p).all() and torch.isfinite(out["energy"]).all(),
                "invalid native records")
        valid = strict(batch[:n], y[lo:lo+n], grid.transpose(0, 1)[None])[0].T.contiguous()
        require(valid.dtype == torch.bool and valid.shape == (n, k), "invalid scorer output")
        records.append(dict(grid=grid, p=p, valid=valid))
        if log is not None:
            log(lo+n)
    return {k: torch.cat([v[k] for v in records]) for k in FIELDS}


@torch.no_grad()
def mine_block(xy, start, source, retry, source_bank, strict, audit=False, log=None):
    """Never use reference labels or validity flags as solver features."""
    n = len(xy)
    control = control_mask(start, n).to(xy.device)
    x, y = (t.long().contiguous() for t in xy.unbind(1))
    first = wave(x, y, source, 4, start, source_bank, strict, audit, log)
    failed = ~first["valid"].any(1)
    ids = torch.where(failed | control)[0]
    second = wave(x[ids], y[ids], retry, 3, start, source_bank, strict, audit)
    merged = {k: torch.cat((first[k][ids], second[k]), 1) for k in FIELDS}
    misses = ~merged["valid"].any(1)
    keep = misses | control[ids]
    kept = ids[keep]
    out = dict(x=x[kept], y=y[kept], ids=kept + start,
               **{k: v[keep] for k, v in merged.items()})
    labels = strict(out["x"], out["y"], out["grid"].transpose(0, 1)[None])[0].T
    require(torch.equal(labels, out["valid"]), "merged history validity mismatch")
    stats = dict(start=start, rows=n, original_failed=int(failed.sum()), retried=len(ids),
                 controls=int(control.sum()), misses=int(misses.sum()),
                 covered=int((~misses & keep).sum()))
    return {k: t.cpu() for k, t in out.items()}, stats


def restore(config, run, prior):
    """Copy only committed complete blocks with matching source and training identities."""
    (run/"chunks").mkdir()
    if prior is None:
        return [], 0.0
    prev = json.loads((prior/"progress.json").read_text())
    require(config == prev["config"] and digest(prior/"code.txt") == config["code"]
            and prior.name == prev["job"], "incompatible prior")
    entries = prev["files"]
    require(len(entries) <= (ROWS+BLOCK-1)//BLOCK, "prior size")
    for e, lo in zip(entries, range(0, ROWS, BLOCK)):
        start = config["shard"]*ROWS + lo
        name = f"block-{start}.pt"
        require(e["start"] == start and e["rows"] == min(BLOCK, ROWS-lo)
                and e["file"] == name, "incomplete prior coverage")
        dest = run/"chunks"/name
        shutil.copyfile(prior/"chunks"/name, dest)
        require(digest(dest) == e["sha256"], "changed prior block")
    return entries, float(prev["seconds"])


def assemble(files, run, xy, shard):
    parts = []
    for e, lo in zip(files, range(0, ROWS, BLOCK), strict=True):
        f = run/"chunks"/e["file"]
        require(digest(f) == e["sha256"], "changed chunk")
        d = torch.load(f, weights_only=True, map_location="cpu")
        local = d["ids"] - shard*ROWS
        require(e["start"] == shard*ROWS + lo and e["rows"] == min(BLOCK, ROWS-lo)
                and local.min() >= lo and local.max() < lo + e["rows"]
                and (local[1:] > local[:-1]).all(), "unordered rows")
        selected = control_mask(e["start"], e["rows"])[local-lo]
        covered = d["valid"].any(1)
        require(torch.equal(xy[local, 0].long(), d["x"]) and torch.equal(xy[local, 1].long(), d["y"])
                and selected.sum() == e["controls"] and (selected | ~covered).all()
                and covered.sum() == e["covered"] and (~covered).sum() == e["misses"],
                "inconsistent block")
        parts.append(d)
    return {k: torch.cat([d[k] for d in parts]) for k in parts[0]}


def solvers(data, parents, c3, frozen):
    # The frozen EBR initialization probes an attention derivative.
    with torch.enable_grad():
        source = c3.load_base(data, SEED).cuda().eval()
        c3.prime(source)
        retry, _ = frozen(data, parents, "private")
    return source, retry.eval()


def mine(data, parents, cases, shard, run, prior, deadline):
    import c3train as c3
    from c4_train import frozen, PARENTS
    from pg_cache import source_bank
    from io_utils import start, save_json
    start(run, SEED)
    c3.verify()
    require(not (data/"test.csv").exists(), "wrong data root")
    xy, manifest, sha = inputs(cases, shard)
    config = dict(shard=shard, seed=SEED, code=digest(run/"code.txt"), manifest_sha=manifest,
                  input_sha=sha, source=list(c3.SEEDS[SEED]), private=list(PARENTS["private"]),
                  batch=BATCH, block=BLOCK, stride=STRIDE, origin=DRAW)
    save_json(run/"config.json", config)
    files, elapsed = restore(config, run, prior)
    source, retry = solvers(data, parents, c3, frozen)
    begin = time.monotonic()
    offset = len(files)*BLOCK

    def seconds():
        return round(elapsed + time.monotonic() - begin, 3)

    def checkpoint():
        totals = {k: sum(e[k] for e in files) for k in
                  ("rows", "original_failed", "retried", "misses", "covered", "controls")}
        summary = dict(**config, **totals, job=run.name, seconds=seconds(),
                       prior=prior.name if prior else None, blocks=len(files))
        save_json(run/"progress.json", dict(**summary, files=files, config=config))
        return summary

    def log(rows):
        if rows in (16, 16*BATCH) and lo == offset:
            print("warmup included", "source rows", rows, "seconds", seconds()-elapsed, flush=True)

    status = checkpoint()
    for lo in range(offset, ROWS, BLOCK):
        if time.time() >= deadline:
            print("deadline guard", status, flush=True)
            raise SystemExit(75)
        first = shard*ROWS + lo
        out, e = mine_block(xy[lo:lo+BLOCK].cuda(), first, source, retry, source_bank,
                            c3.strict, audit=(lo == offset), log=log)
        name = f"block-{first}.pt"
        e.update(file=name, sha256=c3.write(run/"chunks", name, out))
        files.append(e)
        status = checkpoint()
        if lo == offset or len(files)%2 == 0 or status["rows"] == ROWS:
            print("rows", status["rows"], "of", ROWS, "seconds", status["seconds"],
                  "original_failed", status["original_failed"], "misses", status["misses"],
                  "covered", status["covered"], flush=True)
    bank = assemble(files, run, xy, shard)
    require(status["rows"] == ROWS and len(bank["ids"]) == status["misses"]+status["covered"],
            "incomplete shard")
    status.update(sha256=c3.write(run, "bank.pt", bank), seconds=seconds(),
                  progress_sha=digest(run/"progress.json"), peak_bytes=torch.cuda.max_memory_allocated())
    save_json(run/"done.json", status)
    print("C6 shard complete", status, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("parents", type=Path)
    cli.add_argument("cases", type=Path)
    cli.add_argument("shard", type=int)
    cli.add_argument("run", type=Path)
    cli.add_argument("prior")
    cli.add_argument("deadline", type=int)
    args = cli.parse_args()
    mine(args.data, args.parents, args.cases, args.shard, args.run,
         None if args.prior == "none" else Path(args.prior), args.deadline)
