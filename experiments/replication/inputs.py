"""Certify a newly generated, stress-enriched Sudoku set before seeing model outputs."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from ..dual_retry.inputs import history, verify_ids
from ..grid_reader.inputs import EXTRA, SOURCE
from ..grid_reader.report import membership
from ..parallel_hypotheses_worlds.generate import canonical, digest, sha, valid
from ..released_digits.cohort import WORLD_FILES, HERE as RELEASED

HERE = Path(__file__).parent
TARGET = HERE.parent/"branch_controls"
SIZE = 8192


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def uid(a):
    return hashlib.sha256(bytes(a)).hexdigest()


def key(a):
    return bytes(canonical(a))


def certified(src, enumerator):
    lines = src.read_text().splitlines()
    check(len(lines) == 5*SIZE, "candidate count")
    rows = []
    for i in range(0, len(lines), 1024):
        pairs = [line.split() for line in lines[i:i+1024]]
        query = "".join(x+" 0 10000000\n" for x, _ in pairs)
        result = subprocess.run([str(enumerator), "2"], input=query,
                                capture_output=True, check=True, text=True)
        for (x, y), reply in zip(pairs, result.stdout.splitlines(), strict=True):
            capped, nodes, count, *answers = reply.split()
            check((capped, count, answers) == ("0", "1", [y]), "unique solution")
            check(x.count("0") == (55 if i < SIZE else 57), "clues")
            a, b = bytes(map(int, x)), bytes(map(int, y))
            check(valid(list(b), list(a)), "bad answer")
            rows.append((uid(a), a, b, int(nodes)))
    return rows


def exclusions(args, prior, selected):
    ids, _, _ = history()
    ids.update(verify_ids())
    membership()
    grid = HERE.parent/"grid_reader"
    ids.update(json.loads(gzip.decompress((grid/"ids.json.gz").read_bytes()))["fresh"])
    check(len(ids) == 1007616, "previous splits")
    check(sha(args.matched/"cohort.json") == prior["membership"] and
          sha(args.matched/"residual/train.npz") == prior["training"], "previous archive")
    previous = json.loads((args.matched/"cohort.json").read_text())
    sealed = set(previous["heldout_ids"])
    check(len(sealed) == 1024, "protected IDs")
    ids.update(sealed | set(previous["dev_ids"]+previous["original_ids"]))
    for name in prior["previous"]:
        ids.update(json.loads((RELEASED.parent/name).read_text())["ids"])
    new_ids = {row[0] for row in selected}
    forms = {key(v) for row in selected for v in row[1:3]}
    check(len(forms) == 4*SIZE and len(new_ids) == 2*SIZE, "self overlap")
    with np.load(args.matched/"residual/train.npz", allow_pickle=False) as t:
        ids.update(t["ids"].tolist())
        for data in (t["x"], t["y"]+1):
            check(not any(key(a.tolist()) in forms for a in data), "matched overlap")
    for name in WORLD_FILES:
        for record in json.loads((args.private/(name+".json")).read_text()):
            if record["id"] in sealed:
                continue
            ids.add(record["id"])
            for values in [record["board"], *record.get("solutions", [record.get("solution")])]:
                check(key(values) not in forms, "world overlap")
    check(new_ids.isdisjoint(ids), "prior ID overlap")
    check(sha(args.prefix) == SOURCE and sha(args.extra) == EXTRA, "CSV source")
    raw = args.prefix.read_bytes()+args.extra.read_bytes()
    scanned = 0
    for row in csv.DictReader(raw[:raw.rfind(b"\n")+1].decode().splitlines()):
        a = bytes(map(int, row["question"].replace(".", "0")))
        if uid(a) in sealed:
            continue
        check(key(a) not in forms and key(bytes(map(int, row["answer"]))) not in forms, "CSV overlap")
        scanned += 1
    return dict(blocked_ids=len(ids), sealed_ids=len(sealed), scanned=scanned,
                prefix=SOURCE, extra=EXTRA, reference=sha(grid/"cohort.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("private", "matched", "prefix", "extra", "dir", "enumerator"):
        parser.add_argument("--"+name, type=Path, required=True)
    arg = parser.parse_args()
    prior = json.loads((RELEASED/"cohort.json").read_text())
    check(sha(arg.enumerator) == prior["enumerator"], "enumerator")
    source = arg.dir/"boards"
    rows = certified(source, arg.enumerator)
    chosen = rows[:SIZE]+sorted(rows[SIZE:], key=lambda x: (-x[-1], x[0]))[:SIZE]
    # Break any ordering by CPU search cost inside the second stratum.
    chosen[SIZE:] = sorted(chosen[SIZE:], key=lambda x: digest("order/24/"+x[0]))
    names, x, y, clocks = zip(*chosen)
    print("verified", len(chosen), "search counts", np.median(clocks[:SIZE]), np.median(clocks[SIZE:]), flush=True)
    lineage = exclusions(arg, prior, chosen)
    file = arg.dir/"fresh.npz"
    np.savez_compressed(file, ids=np.asarray(names),
                        x=np.asarray(list(map(list, x)), np.uint8)+1,
                        y=np.asarray(list(map(list, y)), np.uint8)+1)
    npz = TARGET/"evidence/metadata.npz"
    np.savez_compressed(npz, uids=np.asarray(names, dtype="S64"), nodes=np.array(clocks, dtype="i8"))
    report = dict(n=len(names), order=digest("".join(names)), files=dict(fresh=sha(file)),
                  provenance=lineage, generator=sha(HERE/"generate.cpp"), candidates=sha(source),
                  enumerator=sha(arg.enumerator), metadata=sha(npz), selector=sha(Path(__file__)),
                  strata=[dict(clues=k, pool=n, selected=SIZE, min=min(v),
                               median=float(np.median(v)), max=max(v))
                          for k, n, v in [(26, SIZE, clocks[:SIZE]), (24, 4*SIZE, clocks[SIZE:])]])
    (TARGET/"cohort.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
