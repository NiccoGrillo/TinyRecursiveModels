"""Verify Sudoku receipts and return paired per-puzzle outcomes without selecting a seed.

Call load_runs([job1, job2, ...]) within one cohort. Pop 'available' from
metadata before publication. If the private predictions and the test file are
provided, also replay exact scoring and verify all shared candidate grids.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.official_eval import sudoku_stage
from experiments.robustness import sudoku as s
from experiments.robustness.sudoku import require, sha

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_ORDER = "23d637f1c3f625649b7b05e6381eb7d78aa47c02b8b8fceaef9a48b3f6d97aa6"
COMMON = ("size", "sample", "test_sha256", "order_sha256", "sampler", "model",
          "model_revision", "files", "code", "config", "batch", "methods", "seed",
          "gpu", "torch", "numpy", "parity")


def check_manifest(folder, expected):
    checks = (folder/"receipts.sha256").read_text().splitlines()
    required = {"done.json", "frozen.json", "locked.json", "flags.npz", "code.txt", "actual.slurm"}
    for line in checks:
        digest, name = line.split()
        require(name in required and sha(folder/name) == digest, "changed or unknown receipt")
        required.remove(name)
    require(not required, "missing receipt")
    path = folder/"code.txt"
    require(sha(path) == expected, "source manifest mismatch")
    files = (*sudoku_stage.FILES, "experiments/robustness/sudoku.py")
    records = [line.split(maxsplit=1) for line in path.read_text().splitlines()]
    names = {name: digest for digest,name in records}
    require(len(names) == len(records) and set(names) == set(files) |
            {"PLAN.md", "evaluate.slurm", "queue.sh"}, "source manifest incomplete")
    for name in files:
        require(names[name] == sha(ROOT/name), "source changed: "+name)
    for name in ("PLAN.md", "evaluate.slurm", "queue.sh"):
        require(names[name] == sha(Path(__file__).with_name(name)), name+" changed")
    require(names["evaluate.slurm"] == sha(folder/"actual.slurm"), "executed script changed")


def check_setup(shared):
    baseline = json.loads((ROOT/"experiments/official_eval/evidence/sudoku.json").read_text())
    for key in ("config", "model", "model_revision", "files", "batch"):
        require(shared[key] == baseline[key], "unexpected "+key)
    require(len(shared["code"]) == 64, "source hash")
    require(shared["seed"] == s.ROOT and shared["sampler"] == s.SAMPLER
            and shared["methods"] == list(s.ARMS) and shared["parity"] is True
            and "GH200" in shared["gpu"], "protocol or checkpoint mismatch")
    if shared["sample"] == "official":
        require(shared["size"] == s.N and shared["test_sha256"] == s.official.TEST_HASH
                and shared["order_sha256"] == PUBLIC_ORDER, "wrong public test or sample")
    else:
        cohort = json.loads((Path(__file__).parent/"evidence/cohort.json").read_text())
        require(shared["sample"] == "fresh" and shared["size"] == cohort["n"] == 16384
                and shared["test_sha256"] == cohort["files"]["stress"], "wrong fresh cohort")


def check_prediction(path, part, data, target):
    """Validate all reusable grid identities, then optionally rescore from scratch."""
    require(sha(path) == part["locked"], "changed predictions")
    with np.load(path, allow_pickle=False) as rec:
        for key in ("indices", "strata"):
            require(np.array_equal(rec[key], data[key]), "changed rows")
        selected = {m: rec[m] for m in s.ARMS}
        banks = {m: rec["bank_"+m] for m in s.ARMS}
    archive = banks["archive"]
    require(np.array_equal(archive[:, -1], selected["serial"]), "serial changed")
    require(np.array_equal(archive[:, [5,7,7,9,11,11,13,15,15]], banks["noop"]), "no-op changed")
    for group in ("uncertainty", "random0", "random1", "random2"):
        require(np.array_equal(banks[group][:, ::3], archive[:, [5,9,13]]), "parent changed")
    for i in range(3):
        views = banks[f"views{i}"]
        require(np.array_equal(views[:, :13], archive[:, :13]), "original view changed")
        for group in ("hybrid", "hybrid_random"):
            require(np.array_equal(banks[f"{group}{i}"][:, ::3], views[:, [8,21]]),
                    "views differ across arms")
    if target is not None:
        exact, available = s.flags(selected, banks, target)
        require(np.array_equal(exact, data["exact"]) and
                np.array_equal(available, data["available"]), "replay disagrees")


def check_part(folder, part, target=None):
    seal = json.loads((folder/"locked.json").read_text())
    frozen = json.loads((folder/"frozen.json").read_text())
    require(all(part[k] == v for k, v in frozen.items()) and
            set(frozen) == set(part)-{"locked","frozen","flags","rows","elapsed"},
            "changed preregistered setup")
    require(sha(folder/"frozen.json") == part["frozen"] == seal["frozen"] and
            seal["predictions"] == part["locked"] and len(part["locked"]) == 64 and
            sha(folder/"flags.npz") == part["flags"], "changed seal")
    check_manifest(folder, part["code"])
    with np.load(folder/"flags.npz", allow_pickle=False) as rec:
        data = dict(rec)
    n = part["n"]
    require(data["names"].tolist() == list(s.ARMS) == [r["id"] for r in part["rows"]],
            "columns out of order")
    for key in ("strata", "indices"):
        require(data[key].shape == (n,) and data[key].dtype.kind in "iu", "row labels")
    for key in ("exact", "available"):
        require(data[key].shape == (n,len(s.ARMS)) and data[key].dtype == np.bool_, "outcome shapes")
    hit, avail = data["exact"], data["available"]
    require((hit <= avail).all() and np.array_equal(hit[:, 0], avail[:, 0])
            and (avail[:, 0] <= avail[:, 1]).all() and (avail[:, 2] <= avail[:, 1]).all(),
            "impossible availability")
    for j, row in enumerate(part["rows"]):
        name = row["id"]
        require(all(row[k] == v for k,v in s.info(name).items()) and row["n"] == n and
                row["count"] == int(hit[:, j].sum()) and row["available"] == int(avail[:, j].sum())
                and math.isclose(row["exact"], 100*row["count"]/n), "method count mismatch")
        warm = part["warmup_seconds"][name]
        require(len(warm) == 3 and all(math.isfinite(v) and v > 0 for v in [*warm,row["seconds"]])
                and math.isclose(row["ms"], 1000*row["seconds"]/n) and row["peak_bytes"] >= 0,
                "timing or memory")
    used = sum(row["seconds"] for row in part["rows"])+sum(map(sum,part["warmup_seconds"].values()))
    expected = sum(v[-1] for v in part["warmup_seconds"].values())*math.ceil(n/s.BATCH)
    require(used <= part["elapsed"] < math.inf and math.isclose(expected,part["projected_seconds"]),
            "inconsistent run clock")
    if (folder/"predictions.npz").is_file():
        check_prediction(folder/"predictions.npz", part, data, target)
    return data


def summaries(parts, n):
    rows, groups, warnings = [], {}, []
    for j, name in enumerate(s.ARMS):
        draws = [part["rows"][j] for part in parts]
        seconds = sum(r["seconds"] for r in draws)
        count = sum(r["count"] for r in draws)
        times = [r["ms"] for r in draws]
        if max(times)/min(times) > 1.15:
            warnings.append(f"{name} shard timing spread above 15%")
        rows.append(dict(s.info(name), count=count, n=n, exact=100*count/n,
                         available=sum(r["available"] for r in draws), seconds=seconds,
                         ms=1000*seconds/n, peak_bytes=max(r["peak_bytes"] for r in draws),
                         shard_ms=times))
    for group in s.GROUPS:
        draws = [r for r in rows if r["group"] == group]
        total = n*len(draws)
        count = sum(r["count"] for r in draws)
        available = sum(r["available"] for r in draws)
        seconds = sum(r["seconds"] for r in draws)
        groups[group] = dict(id=group, n=n, draws=len(draws), total_steps=26,
                             candidates=draws[0]["candidates"], depth=draws[0]["depth"],
                             count=count/len(draws), available=available/len(draws),
                             exact=100*count/total, available_pct=100*available/total,
                             ms=1000*seconds/total, seconds=seconds/len(draws),
                             scanned=total, successes=count, available_total=available)
    return rows, groups, warnings


def load_runs(paths, test=None):
    """Return metadata (including per-arm availability masks), exact masks, strata."""
    folders = [Path(p) for p in paths]
    runs = [(folder, json.loads((folder/"done.json").read_text())) for folder in folders]
    runs.sort(key=lambda pair: pair[1]["shard"])
    k = len(runs)
    require(k and [p["shard"] for _,p in runs] == list(range(k)), "missing or repeated shard")
    shared = {key: runs[0][1][key] for key in COMMON}
    check_setup(shared)
    n = shared["size"]
    ids, strata, all_data, receipts = [], [], [], []
    y = None
    if test is not None:
        test = Path(test)
        require(sha(test) == shared["test_sha256"], "changed test file")
        _, selected, labels = s.sample_inputs(test, shared["sample"])
        y = s.targets(test, shared["sample"], selected, n)
    for i,(folder, part) in enumerate(runs):
        start, stop = s.bounds(n, i, k)
        require(part["shards"] == k and [part["start"],part["stop"],part["n"]]
                == [start,stop,stop-start] and part["job"].isdecimal(), "invalid partition")
        require(all(part[key] == v for key,v in shared.items()), "mixed study conditions")
        data = check_part(folder, part, None if y is None else y[start:stop])
        ids.append(data["indices"])
        strata.append(data["strata"])
        all_data.append(data)
        receipt = {key:part[key] for key in ("job","shard","start","stop","frozen","locked","flags","elapsed")}
        receipt.update(done=sha(folder/"done.json"), banks_verified=(folder/"predictions.npz").is_file(),
                       receipts=sha(folder/"receipts.sha256"))
        receipts.append(receipt)
    ids, strata = np.concatenate(ids), np.concatenate(strata)
    digest = hashlib.sha256(np.stack((ids,strata)).astype("<i8").tobytes()).hexdigest()
    require(len(set(ids)) == n and digest == shared["order_sha256"], "row order mismatch")
    if shared["sample"] == "fresh":
        require(np.array_equal(ids, np.arange(n)) and
                np.array_equal(strata, np.repeat([0,1], n//2)), "fresh cohort order")
    if y is not None:
        require(np.array_equal(ids, selected) and np.array_equal(strata, labels), "test rows mismatch")
    jobs = [r["job"] for r in receipts]
    require(len(set(jobs)) == k, "duplicate job")
    rows, groups, warnings = summaries([p for _,p in runs], n)
    def masks(key):
        matrix = np.concatenate([d[key] for d in all_data])
        return {name:matrix[:,j] for j,name in enumerate(s.ARMS)}
    exact, available = masks("exact"), masks("available")
    for g in s.GROUPS:
        if groups[g]["draws"] > 1 and all(np.array_equal(exact[g+"0"],exact[g+str(i)])
                                         for i in (1,2)):
            warnings.append(f"identical exact masks across all three {g} draws")
    meta = dict(shared, n=n, jobs=jobs, shards=receipts, rows=rows, groups=groups,
                warnings=warnings, available=available,
                replayed=y is not None and all(r["banks_verified"] for r in receipts))
    return meta, exact, strata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()
    meta, _, _ = load_runs(args.paths, test=args.test)
    meta.pop("available")
    print(json.dumps(meta, indent=2, allow_nan=False))
