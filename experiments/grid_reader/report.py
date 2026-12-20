"""Recompute the Sudoku reader comparisons from ordered flags only."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..conditional_paths.report import read, sha
from ..dual_retry.inputs import verify_ids
from ..prefix_memory.metrics import paired
from ..released_digits.cohort import digest
from .inputs import EXTRA, SALT, SOURCE

HERE = Path(__file__).parent
N = 32768
SEEDS = (17, 53)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def membership():
    path = HERE/"ids.json.gz"
    meta = read(HERE/"cohort.json")
    before = set(verify_ids())
    require(meta["prefix"] == SOURCE and meta["extra"] == EXTRA and meta["ids"] == sha(path) and
            meta["generator"] == sha(HERE/"inputs.py") and
            meta["previous"] == sha(HERE.parent/"dual_retry"/"cohort.json"), "cohort provenance")
    names = json.loads(gzip.decompress(path.read_bytes()))["fresh"]
    require(len(names) == len(set(names)) == meta["n"] == N and
            before.isdisjoint(names) and digest("".join(names)) == meta["order"] and
            sorted(names, key=lambda uid: digest(SALT+uid)) == names, "test membership")
    return meta["files"]["fresh"]


def report(job):
    data = read(job/"done.json")
    require(data["job"] == job.name and data["code"] == sha(job/"code.txt") and
            data["flags"] == sha(job/"flags.npz") and data["test"] == N and
            data["steps"] == 4800 and data["seeds"] == list(SEEDS) and
            data["config"]["halt_max_steps"] == 16 and
            membership()+"  fresh.npz" in data["inputs"], "result provenance")
    frozen = read(job/"frozen.json")
    require(all(data.get(k) == v for k, v in frozen.items()) and
            "locked" not in frozen and "counts" not in frozen and len(frozen["fits"]) == 4,
            "fit receipt")
    require(sha(job/"code.txt") == sha(HERE.parent/"decision_campaign/packages/grid1.sha256"),
            "unexpected package")
    for name in ("run.py", "panel.py", "PLAN.md", "cohort.json"):
        require(sha(HERE/name)+"  experiments/grid_reader/"+name in (job/"code.txt").read_text(),
                "changed source "+name)
    with np.load(job/"flags.npz", allow_pickle=False) as archive:
        flags = {k: archive[k] for k in archive.files}
    hit = flags["hits"]
    require(hit.shape == (N, 9) and hit.dtype == np.bool_, "candidate flags")
    for name, count in data["counts"].items():
        v = flags[name]
        require(v.shape == (N,) and v.dtype == np.bool_ and v.sum() == count, "flags "+name)
        if "index_"+name in flags:
            idx = flags["index_"+name]
            require(idx.shape == (N,) and idx.min() >= 0 and idx.max() < 9 and
                    np.array_equal(v, hit[np.arange(N), idx]), "choice "+name)
    require(np.array_equal(flags["available"], hit.any(1)) and
            np.array_equal(flags["parents"], hit[:, ::3].any(1)) and
            np.array_equal(flags["mixed"], hit.any(1) & ~hit.all(1)), "availability")

    def both(name):
        return np.stack([flags[name+str(i)] if name in ("grid", "scalar")
                         else flags[name] for i in SEEDS])

    methods = ["scalar", "mean", "minimum", "halt", "vote", "last", "serial16",
               "serial26", "parents", "available"]
    contrast = {name: paired(both("grid"), both(name)) for name in methods}
    win = contrast["scalar"]
    passed = win["low_pp"] is not None and win["low_pp"] > 0 and min(win["by_fit_pp"]) > 0
    # Post hoc availability diagnostics. Removing a column changes the work.
    early = hit[:, :6].any(1)
    late = hit[:, 6:].any(1)
    rescued = hit.any(1) & ~flags["serial26"]
    rank1, rank2 = hit[:, 1::3].any(1), hit[:, 2::3].any(1)
    require(not (hit[:, ::3].any(1) & ~flags["serial26"]).any(), "serial comparison")
    extra = dict(
        rescued_by_first_digit_only=int((rescued & rank1 & ~rank2).sum()),
        rescued_by_second_digit_only=int((rescued & rank2 & ~rank1).sum()),
        rescued_by_both=int((rescued & rank2 & rank1).sum()),
        rescued_with_unique_answer_index=int((rescued & (hit.sum(-1) == 1)).sum()),
        first_two_only=int((early & ~late).sum()), last_only=int((late & ~early).sum()),
        both=int((late & early).sum()), neither=int((~late & ~early).sum()),
        diverse_failures=int((~hit.any(1) & flags["different"]).sum()),
        selected_index_diff_mean={k: int((flags["index_"+k] != flags["index_mean"]).sum())
                                  for k in ("grid17", "grid53", "scalar17", "scalar53", "minimum", "halt")},
        by_time=[int(hit[:, i:i+3].any(1).sum()) for i in (0, 3, 6)],
        individual=hit.sum(0).tolist())
    return dict(job=job.name, test=N, cohort=sha(HERE/"cohort.json"), diagnostic=extra,
                accuracy_pct={m: 100*both(m).mean() for m in ["grid", *methods]},
                primary_pass=bool(passed), grid_minus=contrast,
                count=data["counts"], training_mixed=data["train_mixed"],
                serial_depth=16, work=26, batch=data["batch"],
                ms_per_board={m: float(1000*np.mean(t)/data["batch"]) for m, t in data["times"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(args.job), indent=2, allow_nan=False)+"\n")
