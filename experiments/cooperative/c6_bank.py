"""Verify C6 mining receipts against the independent audit and load one matched bank."""
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import c6_mine as mine, c6_pool as pool
else:
    import c6_mine as mine
    import c6_pool as pool

digest, require = mine.digest, mine.require


def read(path):
    return json.loads(path.read_text())


def audited(training):
    audit = read(training)
    prev, tables = audit["previous"], audit["tables"]
    require(audit["d4_disjoint"] is True and prev["layouts"] == pool.PREVIOUS
            and prev["generator"] == pool.SOURCE and prev["c5"] == pool.C5
            and set(tables) == {f"train-{i}" for i in range(mine.SHARDS)}, "incomplete audit")
    rows = [tables[f"train-{i}"] for i in range(mine.SHARDS)]
    require(len({t["encoded_sha256"] for t in rows}) == mine.SHARDS, "duplicate training shards")
    for i, t in enumerate(rows):
        require(t["rows"] == mine.ROWS and t["seed"] == pool.OFFSET+i
                and t["excludes"] == pool.PREVIOUS+i*mine.ROWS, "wrong audit coverage")
    return rows


def check_inputs(path, i, table):
    """The audit row is independent of the node's input file and manifest."""
    manifest = path/"cases"/"manifest.json"
    binary = manifest.parent/f"train-{i}.bin"
    require(digest(manifest) == table["manifest_sha"], "unexpected shard manifest")
    meta = read(manifest)
    item = meta["shards"][i]
    require(meta["generator"] == pool.SOURCE and meta["local_shard"] == i
            and meta["rows_per_shard"] == mine.ROWS and meta["total_rows"] == mine.ROWS*mine.SHARDS
            and item["file"] == binary.name and item["index"] == i and item["rows"] == mine.ROWS
            and item["csv_sha"] == table["sha256"] and item["seed"] == pool.OFFSET+i
            and binary.stat().st_size == 2*mine.LENGTH*mine.ROWS
            and item["sha256"] == table["encoded_sha256"] == digest(binary), "wrong encoded rows")
    return binary


def verify_bank(bank, binary, done, files, strict):
    """Reconstruct inclusion strata and regrade all retained grids on CPU."""
    n = done["misses"] + done["covered"]
    length = mine.LENGTH
    expected = {"x": (torch.long, (n, length)), "y": (torch.long, (n, length)),
                "ids": (torch.long, (n,)), "valid": (torch.bool, (n, 7)),
                "grid": (torch.uint8, (n, 7, length)), "p": (torch.float16, (n, 7, length, 3, 6))}
    require(n > 0 and {k:(v.dtype, tuple(v.shape)) for k,v in bank.items()} == expected,
            "invalid C6 bank schema")
    local = bank["ids"] - done["shard"]*mine.ROWS
    require(local.min() >= 0 and local.max() < mine.ROWS and (local[1:] > local[:-1]).all(),
            "unordered or duplicate bank rows")
    xy = np.memmap(binary, mode="r", dtype=np.uint8, shape=(mine.ROWS, 2, length))
    pairs = torch.from_numpy(xy[local.numpy()])
    x, y = bank["x"], bank["y"]
    require(torch.equal(pairs[:, 0].long(), x) and torch.equal(pairs[:, 1].long(), y),
            "retained layouts differ from audit")
    flags, grids = bank["valid"], bank["grid"]
    require(grids.max() <= 5, "invalid answer token")
    for lo in range(0, n, 64):
        block = slice(lo, lo+64)
        p = bank["p"][block]
        require(torch.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
                and (p.float().sum(-1)-1).abs().max() < .002, "invalid history probabilities")
        labels = strict(x[block], y[block], grids[block].transpose(0, 1)[None])[0].T
        require(torch.equal(flags[block], labels), "incorrect candidate validity")
    for e, lo in zip(files, range(0, mine.ROWS, mine.BLOCK), strict=True):
        start = done["shard"]*mine.ROWS+lo
        rows = min(mine.BLOCK, mine.ROWS-lo)
        here = (local >= lo) & (local < lo+rows)
        controls = mine.control_mask(start, rows)
        selected = controls[local[here]-lo]
        covered = flags[here].any(1)
        require(e["start"] == start and e["rows"] == rows
                and e["controls"] == int(controls.sum()) == int(selected.sum())
                and (selected | ~covered).all() and e["covered"] == int(covered.sum())
                and e["misses"] == int((~covered).sum())
                and e["misses"] <= e["original_failed"] <= e["retried"] <= rows
                and e["retried"] == e["original_failed"] + int(flags[here, :4].any(1).sum()),
                "incorrect control or failure counts")


def load(root, jobs, training):
    import c3train as c3
    from c4_train import PARENTS
    require(len(jobs) == mine.SHARDS == len(set(jobs)) and all(j.isdecimal() for j in jobs),
            "expected one distinct mining job per shard")
    tables = audited(training)
    c3.verify()
    source, private = list(c3.SEEDS[mine.SEED]), list(PARENTS["private"])
    shards, parts = [], []
    code = digest(root/"jobs"/jobs[0]/"code.txt")
    for i, (job, table) in enumerate(zip(jobs, tables, strict=True)):
        run = root/"jobs"/job
        require(digest(run/"code.txt") == code, "different mining stages")
        files = {f:sha for sha,f in (s.split() for s in (run/"code.txt").read_text().splitlines())}
        for mod in (mine, pool):
            file = Path(mod.__file__)
            require(files.get(file.name) == digest(file), "different miner or generator")
        binary = check_inputs(run, i, table)
        cfg, progress, done = (read(run/f"{name}.json") for name in ("config","progress","done"))
        expected = dict(shard=i, seed=mine.SEED, code=code, manifest_sha=table["manifest_sha"],
                        input_sha=table["encoded_sha256"], source=source, private=private,
                        batch=mine.BATCH, block=mine.BLOCK, stride=mine.STRIDE, origin=mine.DRAW)
        require(cfg == expected == progress["config"] and done["job"] == progress["job"] == job
                and all(done[k] == progress[k] == v for k,v in expected.items())
                and done["progress_sha"] == digest(run/"progress.json")
                and done["blocks"] == len(progress["files"])
                and done["rows"] == mine.ROWS, "changed mining provenance")
        for field in ("rows", "original_failed", "misses", "covered", "controls", "retried"):
            require(done[field] == progress[field] == sum(e[field] for e in progress["files"]),
                    "inconsistent mining totals")
        require(done["sha256"] == digest(run/"bank.pt"), "changed bank file")
        data = torch.load(run/"bank.pt", map_location="cpu", weights_only=True)
        verify_bank(data, binary, done, progress["files"], c3.strict)
        parts.append(data)
        keys = ("job", "shard", "code", "input_sha", "manifest_sha", "sha256", "progress_sha",
                "rows", "original_failed", "misses", "covered", "controls", "retried")
        shards.append(dict(**{k:done[k] for k in keys}, done_sha=digest(run/"done.json")))
    bank = {k: torch.cat([d[k] for d in parts]).cuda() for k in parts[0]}
    spec = dict(training_sha=digest(training), code=code, source=source, private=private,
                shards=shards, retained=len(bank["ids"]),
                **{k:sum(d[k] for d in shards) for k in ("rows","misses","covered","original_failed")})
    return bank, spec
