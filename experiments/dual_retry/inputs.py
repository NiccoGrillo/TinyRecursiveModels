"""Use the remainder of the parked-trial prefix for the locked dual retry."""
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


HERE = Path(__file__).parent
SYMBOL = HERE.parent/"symbol_pairing"
LIVE = HERE.parent/"live_pairing"
OLD = HERE.parent/"recurrent_repair"
PREVIOUS = HERE.parent/"consequence_reader"
PARKED = HERE.parent/"parked_trial"
SIZES = dict(dual=81920)
N = sum(SIZES.values())
SALT = "dual-retry/v1/"
SOURCE = "a3e5128979d2d3e2334da9433f655c1ce36b79b5354d92a8fbd39ee4df255400"
CUT = 1073240


def history():
    """Collect all public exclusions, including the previous draw from this suffix."""
    prior = json.loads((PREV/"cohort.json").read_text())
    ids = set().union(*membership().values())
    if len(ids) != 73728:
        raise ValueError("Unexpected released-digits membership")

    def add(folder, expected, manifest="cohort.json", archive="ids.json.gz", key=None):
        meta = json.loads((folder/manifest).read_text())
        path = folder/archive
        if sha(path) != meta["ids"]:
            raise ValueError(f"{path}: membership digest mismatch")
        rows = json.loads(gzip.decompress(path.read_bytes()))
        if key is not None:
            rows = rows[key]
        elif isinstance(rows, dict):
            rows = [uid for part in rows.values() for uid in part]
        before = len(ids)
        ids.update(rows)
        if len(ids) != expected or len(rows) != expected-before:
            raise ValueError(f"{path}: duplicate, overlapping or missing prior IDs")
        return meta

    symbol = add(SYMBOL, 122880)
    live = add(LIVE, 172032)
    repair = add(OLD, 434176)
    replica = add(OLD, 483328, "replica.json", "replica.json.gz", "replica")
    controls = add(OLD, 516096, "controls.json", "controls.json.gz", "controls")
    effects = add(PREVIOUS, 811008)
    parked = add(PARKED, 892928, key="revisit")
    if (parked["source"] != SOURCE or parked["prefix"] != effects["source"]
            or parked["cut"] != CUT or parked["n"] != 81920):
        raise ValueError("Unexpected parked-trial prefix or sample")
    lineage = dict(source_commit=prior["source_commit"], source=SOURCE, cut=CUT,
                   prefix=effects["source"], parked=sha(PARKED/"cohort.json"), parked_ids=parked["ids"],
                   effects=sha(PREVIOUS/"cohort.json"), effect_ids=effects["ids"],
                   controls=sha(OLD/"controls.json"), control_ids=controls["ids"],
                   replication=sha(OLD/"replica.json"), replica_ids=replica["ids"],
                   previous_repair=sha(OLD/"cohort.json"), prior_repair_ids=repair["ids"],
                   live=sha(LIVE/"cohort.json"), live_ids=live["ids"],
                   symbol=sha(SYMBOL/"cohort.json"), symbol_ids=symbol["ids"],
                   previous=sha(PREV/"cohort.json"), prior_ids=prior["all_ids"],
                   enumerator=prior["enumerator"], salt=SALT, excluded_ids=len(ids))
    return ids, prior, lineage


def verify_ids():
    """Check public lineage, UID order and disjointness without loading puzzles."""
    excluded, _, lineage = history()
    meta = json.loads((HERE/"cohort.json").read_text())
    path = HERE/"ids.json.gz"
    expected = dict(lineage, n=N, sizes=SIZES, ids=sha(path), generator=sha(Path(__file__)))
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Dual-retry membership or provenance mismatch")
    parts = json.loads(gzip.decompress(path.read_bytes()))
    names = parts["dual"]
    if (set(parts) != {"dual"} or len(names) != N or len(set(names)) != N
            or not excluded.isdisjoint(names) or digest("".join(names)) != meta["order"]
            or names != sorted(names, key=lambda uid: digest(SALT+uid))):
        raise ValueError("Incorrect dual-retry count, order or UID exclusions")
    return names


def main():
    parser = argparse.ArgumentParser()
    for name in ("private", "matched", "enumerator", "source", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("The original uniqueness certifier requires Python assertions")
    ids, prior, lineage = history()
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

    raw = a.source.read_bytes()
    if len(raw) != 224*2**20 or hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Expected the pinned 224 MiB training prefix")
    prefix = raw[:192*2**20]
    if hashlib.sha256(prefix).hexdigest() != lineage["prefix"] or prefix.count(b"\n")-1 != CUT:
        raise ValueError("Incorrect 192 MiB prefix or record boundary")
    records, seen = {}, set()
    for i, r in enumerate(csv.DictReader(raw[:raw.rfind(b"\n")+1].decode().splitlines())):
        x = bytes(map(int, r["question"].replace(".", "0")))
        uid = hashlib.sha256(x).hexdigest()
        if uid in sealed:
            continue
        y = bytes(map(int, r["answer"]))
        if uid in ids:
            seen.add(uid)
        # Some parked records occur *after* possible new selections. Finish
        # collecting their canonical boards and answers before filtering.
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
    target = a.out/"dual.npz"
    np.savez_compressed(target, ids=np.asarray(names), x=np.asarray(x, np.uint8)+1,
                        y=np.asarray(y, np.uint8)+1)
    path = HERE/"ids.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"dual": names}, separators=(",", ":")).encode(), mtime=0))
    manifest = dict(lineage, n=N, generator=sha(Path(__file__)), ids=sha(path),
                    order=digest("".join(names)), sizes=SIZES, files={"dual": sha(target)},
                    families=Counter(families))
    (HERE/"cohort.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
