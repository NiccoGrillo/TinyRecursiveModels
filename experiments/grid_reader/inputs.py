"""A fresh, certified Sudoku holdout for the cross-task reader study."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.released_digits.cohort import (HERE as PREV, WORLD_FILES, certify,
                                              digest, form, sha)
from experiments.released_digits.report import membership


from experiments.dual_retry.inputs import history, verify_ids, SOURCE

HERE = Path(__file__).parent
CUT = 1252311
SALT = "private-grid/v1/"
N = 32768
EXTRA = "95b09f84d15c03a69066bee7d549c68811acadcd92ecef303a4668183e57589b"


def main():
    parser = argparse.ArgumentParser()
    for name in ("private", "matched", "enumerator", "source", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("The original uniqueness certifier requires Python assertions")
    ids, prior, _ = history()
    ids.update(verify_ids())
    lineage = dict(source_commit=prior["source_commit"], prefix=SOURCE, extra=EXTRA, cut=CUT,
                   excluded_ids=len(ids), enumerator=prior["enumerator"], salt=SALT,
                   previous=sha(HERE.parent/"dual_retry"/"cohort.json"))
    if sha(a.enumerator) != prior["enumerator"]:
        raise ValueError("Wrong uniqueness certifier")
    if (sha(a.matched/"cohort.json") != prior["membership"]
            or sha(a.matched/"residual/train.npz") != prior["training"]):
        raise ValueError("Unexpected matched membership or training archive")
    previous = json.loads((a.matched/"cohort.json").read_text())
    sealed = set(previous["heldout_ids"])
    # The matched archive reserves 1,024 IDs. Exclude all, including the 896 still sealed.
    if len(sealed) != 1024 or not sealed.isdisjoint(ids):
        raise ValueError("Unexpected protected membership")
    blocked = set(previous["dev_ids"]+previous["original_ids"]) | sealed | ids
    forms = set()
    with np.load(a.matched/"residual/train.npz", allow_pickle=False) as t:
        training_ids = t["ids"].tolist()
        if not sealed.isdisjoint(training_ids):
            raise ValueError("Protected ID in training archive")
        blocked.update(training_ids)
        for arr in (t["x"], t["y"]+1):
            forms.update(form(v.tolist()) for v in arr)
    for name in WORLD_FILES:
        for r in json.loads((a.private/(name+".json")).read_text()):
            if r["id"] in sealed:
                continue
            blocked.add(r["id"])
            forms.update(form(v) for v in [r["board"], *r.get("solutions", [r.get("solution")])])
    for name in prior["previous"]:
        blocked.update(json.loads((PREV.parent/name).read_text())["ids"])

    prefix = a.source.read_bytes()
    if hashlib.sha256(prefix).hexdigest() != SOURCE or prefix.count(b"\n")-1 != CUT:
        raise ValueError("Incorrect 224 MiB prefix or record boundary")
    extra = (a.out/"sudoku-extra.part").read_bytes()
    if hashlib.sha256(extra).hexdigest() != EXTRA:
        raise ValueError("Incorrect extension")
    raw = prefix+extra
    records, seen = {}, set()
    for i, r in enumerate(csv.DictReader(raw[:raw.rfind(b"\n")+1].decode().splitlines())):
        x = bytes(map(int, r["question"].replace(".", "0")))
        uid = hashlib.sha256(x).hexdigest()
        if uid in sealed:
            continue
        y = bytes(map(int, r["answer"]))
        if uid in ids:
            seen.add(uid)
        if i < CUT or uid in blocked:
            forms.update((form(x), form(y)))
            blocked.add(uid)
        else:
            records[uid] = (x, y, r["source"])
    if seen != ids:
        raise ValueError(f"Only {len(seen):,} of {len(ids):,} prior IDs found in the prefix")

    rows = []
    for uid in sorted(records, key=lambda u: digest(SALT+u)):
        x, y, family = records[uid]
        keys = {form(x), form(y)}
        if keys & forms or uid in blocked:
            continue
        if len(x) != 81 or len(y) != 81 or x.count(0) < 17:
            raise ValueError("Invalid Sudoku dimensions or blank count")
        rows.append((uid, list(x), list(y), family))
        forms.update(keys)
        if len(rows) == N:
            break
    print("candidate UIDs", len(records), "selected", len(rows), flush=True)
    if len(rows) != N:
        raise ValueError(f"Only {len(rows):,} eligible puzzles available after exclusions, need {N:,}")
    for k in range(0, N, 2048):
        certify(a.enumerator, rows[k:k+2048], node_limit=10_000_000)
    names, x, y, families = zip(*rows)
    if not blocked.isdisjoint(names) or len(set(names)) != N:
        raise ValueError("Excluded or repeated UID selected")
    target = a.out/"fresh.npz"
    np.savez_compressed(target, ids=np.asarray(names), x=np.asarray(x, np.uint8)+1,
                        y=np.asarray(y, np.uint8)+1)
    path = HERE/"ids.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"fresh": names}, separators=(",", ":")).encode(), mtime=0))
    manifest = dict(lineage, n=N, generator=sha(Path(__file__)), ids=sha(path),
                    order=digest("".join(names)), sizes={"fresh": N}, files={"fresh": sha(target)},
                    families=Counter(families))
    (HERE/"cohort.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
