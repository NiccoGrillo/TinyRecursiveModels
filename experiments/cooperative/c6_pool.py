"""Assemble the C6 training corpus and audit wall geometry before admitting fits.

The node packs only its own shard. No held-out grid or target is staged.
Local verification independently regenerates and grades each table.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROWS, SHARDS, OFFSET = 131072, 4, 62230017
FIXED = {"dev": (62230117, 65536), "confirm": (62230217, 262144)}
PREVIOUS = 394264
C5 = "ffe05fe8be85c359bc07c688fcea41b96581f809a0e5b9ee3e20be9cfa0a42a6"
SOURCE = "a720352dfb619b3c55c19a0644b3c73fc0590422941e7caeb0f41d5d57cf16e5"
TOKENS = bytes.maketrans(b"# SGo", bytes([1, 2, 3, 4, 5]))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")
    os.replace(tmp, path)


def historical(root, dst):
    from . import c5_fresh as c5
    seen, counts = c5.exclusions(root)
    path = root/"cooperative/c5-eval/test.csv"
    if sha(path) != C5 or sha(c5.maze.SOURCE) != SOURCE:
        raise ValueError("unregistered C5 or generator")
    with path.open("rb") as f:
        if f.readline() != c5.audit.HEADER:
            raise ValueError("C5 schema")
        for line in f:
            seen.add(c5.maze.key(line.split(b",")[1].decode("ascii")))
    if len(seen) != PREVIOUS:
        raise ValueError("incomplete exclusions")
    (dst/"previous.bin").write_bytes(b"".join(sorted(seen)))
    write(dst/"previous.json", dict(layouts=len(seen),sha256=sha(dst/"previous.bin"),
                                    c5=C5, earlier=counts, generator=SOURCE))


def pack(path, encoded, rows):
    h = hashlib.sha256()
    count = 0
    with path.open("rb") as f:
        if f.readline() != b"source,question,answer,rating\n":
            raise ValueError("CSV schema")
        for line in f:
            source, x, y, rating = line.split(b",")
            if (source or len(x) != 900 or x.strip(b"# SG") or y.replace(b"o", b" ") != x
                    or x.count(b"S") != 1 or x.count(b"G") != 1
                    or y.count(b"o")+2 != int(rating) or int(rating)<110):
                raise ValueError("unexpected maze tokens")
            pair = (x+y).translate(TOKENS)
            h.update(pair)
            if encoded is not None:
                encoded.write(pair)
            count += 1
    if count != rows:
        raise ValueError("wrong number of rows")
    return h.hexdigest()


def manifest(shard, path, encoded=None):
    if not 0 <= shard < SHARDS:
        raise ValueError("wrong shard")
    entries = [dict(index=i, seed=OFFSET+i, rows=ROWS, file=f"train-{i}.bin")
               for i in range(SHARDS)]
    entries[shard].update(csv_sha=sha(path), sha256=pack(path, encoded, ROWS))
    return dict(generator=SOURCE, total_rows=ROWS*SHARDS, rows_per_shard=ROWS,
                local_shard=shard, shards=entries)


def node(dst, shard):
    with (dst/f"train-{shard}.bin").open("xb") as stream:
        data = manifest(shard, dst/f"train-{shard}.csv", stream)
    write(dst/"manifest.json", data)
    print("prepared", data["shards"][shard], flush=True)


def audit_tables(dst, wait=False):
    from . import c5_fresh as c5
    previous = json.loads((dst/"previous.json").read_text())
    path = dst/"previous.bin"
    if (previous["sha256"] != sha(path) or previous["layouts"] != PREVIOUS
            or sha(c5.maze.SOURCE) != SOURCE or previous["c5"] != C5):
        raise ValueError("bad exclusions")
    with path.open("rb") as f:
        seen = set(iter(lambda: f.read(32), b""))
    if len(seen)!=PREVIOUS:
        raise ValueError("wrong wall count")
    reports = {}
    for i, name in enumerate([f"train-{j}" for j in range(SHARDS)]+list(FIXED)):
        path = dst/(name+".csv")
        while wait and not path.exists():
            time.sleep(10)
        seed, rows = (OFFSET+i,ROWS) if i<SHARDS else FIXED[name]
        report, masks, _ = c5.audit.audit_file(path, set(), rows=rows)
        unique = {hashlib.sha256(mask).digest() for mask in masks}
        del masks
        if len(unique)!=rows or not seen.isdisjoint(unique):
            raise ValueError(f"{name} wall overlap")
        report.update(excludes=len(seen),seed=seed)
        seen.update(unique)
        if i<SHARDS:
            info = manifest(i,path)
            report["encoded_sha256"] = info["shards"][i]["sha256"]
            write(dst/(name+".json"),info)
            report["manifest_sha"] = sha(dst/(name+".json"))
        reports[name] = report
        print(name,rows,report["sha256"],"previous",report["excludes"],flush=True)
        if i==SHARDS-1:
            write(dst/"training.json", dict(previous=previous, tables=reports, d4_disjoint=True))
    write(dst/"audited.json",dict(previous=previous, tables=reports, d4_disjoint=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("previous","node","audit"))
    cli.add_argument("directory",type=Path)
    cli.add_argument("--shard",type=int)
    cli.add_argument("--wait",action="store_true")
    args=cli.parse_args()
    if args.task=="previous":
        from .c5_fresh import maze
        historical(maze.DATA, args.directory)
    elif args.task=="node":
        node(args.directory,args.shard)
    else:
        audit_tables(args.directory,args.wait)
