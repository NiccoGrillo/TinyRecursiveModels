"""Check private receipts before exporting only whole-public-split aggregates."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from . import maze_verify, sudoku

DEST = Path(__file__).parent / "evidence"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_files(folder):
    expected = {"done.json", "frozen.json", "locked.json"} if (folder/"done.json").is_file() else {
        "score.json", "timing.json", "sealed.json", "environment.json"}
    expected.update(["actual.slurm", "code.txt"])
    manifest = {}
    for line in (folder / "receipts.sha256").read_text().splitlines():
        checksum, name = line.split()
        sudoku.require(name in expected and name not in manifest, "unknown or duplicate receipt")
        sudoku.require(digest(folder/name) == checksum, "changed receipt")
        manifest[name] = checksum
    sudoku.require(expected == set(manifest), "missing receipts")
    return manifest


def verify_sudoku(folder):
    part = read(folder/"done.json")
    frozen = read(folder/"frozen.json")
    locked = read(folder/"locked.json")
    sudoku.require(part["job"] == folder.name and all(part[k] == v for k,v in frozen.items()), "changed metadata")
    sudoku.require(part["code"] == digest(folder/"code.txt") and
                   digest(folder/"frozen.json") == part["frozen"] == locked["frozen"] and
                   part["locked"] == locked["predictions"] and
                   digest(folder/"flags.npz") == part["flags"], "changed seal")
    sudoku.require(part["methods"] == list(sudoku.POLICIES), "missing planned methods")
    with np.load(folder/"flags.npz", allow_pickle=False) as flags:
        hits = {m:flags[m] for m in part["methods"]}
    for row in part["rows"]:
        mask = hits[row["id"]]
        sudoku.require(mask.shape == (part["n"],) and mask.dtype == np.bool_
                       and int(mask.sum()) == row["count"], "incorrect Sudoku count")
    sudoku.require(sudoku.paired(hits) == part["comparisons"], "paired counts")
    return part


def maze_intervals(report, outcomes, draws=20000):
    """Descriptive paired reanalysis. Keep both deployment outcomes on a layout together."""
    seed = 27611
    report["uncertainty"] = dict(seed=seed, draws=draws, level=95, fixed_fits=True,
                                 exploratory=True, multiple_comparison_correction=False)
    names = [row["id"] for row in report["rows"]]
    with np.load(outcomes, allow_pickle=False) as archive:
        flags = {k:v.astype(np.int8) for k,v in archive.items()}
    # Retain the original table separately. Additional contrasts support the
    # viewer's baseline selector without changing the registered comparisons.
    original = {(frozenset((p["a"],p["b"])),p["metric"]) for p in report["pairs"]}
    report["extra_pairs"] = []
    for (i,b),(j,a) in itertools.combinations(enumerate(names),2):
        for metric, correct in flags.items():
            if (frozenset((a,b)),metric) in original:
                continue
            delta = correct[:,:,j] - correct[:,:,i]
            report["extra_pairs"].append(dict(a=a,b=b,metric=metric,exploratory=True,
                delta_pp=float(100*delta.mean()), gains=int((delta>0).sum()),losses=int((delta<0).sum())))
    for pair in report["pairs"] + report["extra_pairs"]:
        a, b = pair["a"], pair["b"]
        rng = np.random.default_rng(seed)
        correct = flags[pair["metric"]]
        diff = (correct[:, :, names.index(a)] - correct[:, :, names.index(b)]).sum(0)
        sudoku.require(diff.shape == (1000,) and diff.sum() == pair["gains"]-pair["losses"],
                       "wrong paired decisions")
        if "continued_gain" in (a, b):
            # Allocation depends on neighbours, so keep each intact batch, including the final eight.
            starts = np.arange(0, 1000, 16)
            totals = np.add.reduceat(diff, starts)
            sizes = np.minimum(16, 1000-starts)
            idx = rng.integers(len(starts), size=(draws,len(starts)))
            changes = 100*totals[idx].sum(1)/(2*sizes[idx].sum(1))
            unit = "batch"
        else:
            counts = np.bincount(diff+2, minlength=5)
            changes = 100*(rng.multinomial(1000, counts/1000., size=draws) @ np.arange(-2,3))/2000
            unit = "maze"
        lo, hi = np.quantile(changes, [.025,.975]) if np.any(diff) else (None,None)
        pair.update(low=lo, high=hi, level=95, resampling_unit=unit)


def publish(key, directories):
    manifest = read(DEST/"jobs.json")["jobs"]
    jobs = [j for j in manifest if j["group"] == key]
    sudoku.require(jobs and len(jobs)==len(directories)
                   and {j["id"] for j in jobs} == {d.name for d in directories}
                   and all(j["state"] == "COMPLETED" and j["exit"]=="0:0" for j in jobs),
                   "require all successful scheduler records")
    hashes = {d.name:verify_files(d) for d in directories}
    if key == "sudoku":
        sudoku.require(len(jobs)==3, "expected three Sudoku jobs")
        report = sudoku.merge([verify_sudoku(d) for d in directories])
    else:
        sudoku.require(len(jobs)==1, "expected one Maze job per protocol")
        report = maze_verify.verify(directories[0])
        sudoku.require(report["job"] == jobs[0]["id"], "wrong Maze receipt")
        maze_intervals(report, directories[0]/"outcomes.npz")
    plan = read(DEST/"design.json")[key]
    sudoku.require(len(report["rows"])==len(plan) and all(all(row[k]==v for k,v in p.items())
                   for row,p in zip(report["rows"],plan)), "changed inference settings")
    report["receipts"] = hashes
    path = DEST / (key+".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    tmp.replace(path)
    for row in report["rows"]:
        print(row["id"], f'{row["exact"]:.3f}% exact', f'{row["ms"]:.3f} ms')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=["sudoku", "maze", "editor"])
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    publish(args.key, args.directories)
