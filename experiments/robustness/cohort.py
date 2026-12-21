"""Choose and certify two fresh Sudoku stress strata without model outputs."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from ..replication.inputs import SIZE, RELEASED, check, sha, digest, valid, uid, key, exclusions

HERE = Path(__file__).parent
PREVIOUS = HERE.parent/"branch_controls"
POOL = 4*SIZE
OFFICIAL = "a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8"


def unresolved(x):
    """Count blanks after all naked and hidden singles, in parallel across boards."""
    cells = np.arange(81).reshape(9, 9)
    units = (cells, cells.T, cells.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9))
    digits = np.arange(1, 10)
    a = x.copy()
    rows = np.arange(len(a))
    result = np.empty(len(a), dtype=int)
    while len(rows):
        opts = (a[..., None] == digits)
        for group in units:
            occupied = opts[:, group].any(2, keepdims=True)
            opts_group = np.broadcast_to(occupied, (len(rows), 9, 9, 9))
            if group is cells:
                taken = np.zeros_like(opts)
            taken[:, group] |= opts_group
        allowed = (a == 0)[..., None] & ~taken
        forced = allowed & (allowed.sum(2, keepdims=True) == 1)
        for group in units:
            pool = allowed[:, group]
            forced[:, group] |= pool & (pool.sum(2, keepdims=True) == 1)
        check(forced.sum(2).max() <= 1, "contradictory singles")
        more = forced.any((1, 2))
        result[rows[~more]] = (a[~more] == 0).sum(1)
        a = (a+(forced*digits).sum(2))[more]
        rows = rows[more]
    return result


def choose(path, enumerator):
    lines = path.read_text().splitlines()
    check(len(lines) == 2*POOL, "candidate count")
    rows = []
    for i in range(0, len(lines), 1024):
        pairs = [line.split() for line in lines[i:i+1024]]
        query = "".join(x+" 0 10000000\n" for x, _ in pairs)
        log = subprocess.run([str(enumerator), "2"], input=query,
                             capture_output=True, check=True, text=True)
        stuck = unresolved(np.asarray([list(x) for x, _ in pairs], dtype=np.uint8))
        for (x, y), reply, blanks in zip(pairs, log.stdout.splitlines(), stuck, strict=True):
            capped, nodes, count, *answers = reply.split()
            check((capped, count, answers) == ("0", "1", [y]), "unique solution")
            check(x.count("0") == (57 if i < POOL else 58), "clue count")
            a, b = bytes(map(int, x)), bytes(map(int, y))
            check(valid(list(b), list(a)), "bad solution")
            rows.append((uid(a), a, b, int(nodes), int(blanks)))
    chosen, groups = [], []
    for index in (0, 1):
        pool = rows[index*POOL:(index+1)*POOL]
        keep = sorted(pool, key=lambda r: (-r[4], -r[3], r[0]))[:SIZE]
        chosen.extend(sorted(keep, key=lambda r: digest("robust-order/"+r[0])))
        groups.append(dict(clues=24-index, pool=POOL, selected=SIZE,
                           min_blanks=min(r[4] for r in keep),
                           median_blanks=float(np.median([r[4] for r in keep])),
                           stalled=sum(r[4] > 0 for r in keep),
                           median_nodes=float(np.median([r[3] for r in keep]))))
    return chosen, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("private", "matched", "prefix", "extra", "dir", "enumerator", "public", "old"):
        parser.add_argument("--"+name, type=Path, required=True)
    arg = parser.parse_args()
    prior = json.loads((RELEASED/"cohort.json").read_text())
    check(sha(arg.enumerator) == prior["enumerator"], "enumerator")
    source = arg.dir/"boards"
    chosen, groups = choose(source, arg.enumerator)
    print(groups, flush=True)
    lineage = exclusions(arg, prior, chosen)
    forms = {key(v) for row in chosen for v in row[1:3]}
    check(sha(arg.old) == json.loads((PREVIOUS/"cohort.json").read_text())["files"]["fresh"],
          "old generated split")
    with np.load(arg.old, allow_pickle=False) as rec:
        for name in ("x", "y"):
            check(not any(key(a.tolist()) in forms for a in rec[name]-1), "prior generator overlap")
    check(sha(arg.public) == OFFICIAL, "official test")
    scanned = 0
    with arg.public.open(newline="") as stream:
        for record in csv.DictReader(stream):
            for name in ("question", "answer"):
                check(key(bytes(map(int, record[name].replace(".", "0")))) not in forms,
                      "public overlap")
            scanned += 1
    check(scanned == 422786, "official size")
    names, x, y, _, _ = zip(*chosen)
    dst = arg.dir/"stress.npz"
    np.savez_compressed(dst, x=np.asarray(list(map(list, x)), np.uint8),
                        y=np.asarray(list(map(list, y)), np.uint8),
                        strata=np.repeat([0, 1], SIZE))
    result = dict(n=len(names), order=digest("".join(names)), files=dict(stress=sha(dst)),
                  prior=sha(arg.old), public=OFFICIAL, public_scanned=scanned, provenance=lineage,
                  generator=sha(arg.dir/"robust.cpp"), candidates=sha(source),
                  enumerator=sha(arg.enumerator), selector=sha(Path(__file__)), strata=groups)
    (HERE/"evidence/cohort.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
