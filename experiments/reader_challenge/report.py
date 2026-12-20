"""Audit fitted checkpoints and join the sealed choices to the old Maze outcomes."""
import argparse
from pathlib import Path
import json

import numpy as np

from ..prefix_memory.metrics import paired
from .challenge import (ARMS, BATCH, DEEP, FIT_SEEDS, HALF, METHODS, REFERENCE, SHARDS, START, STEPS,
                        TABLE, config, digest, outcomes, read, require)
from .challengers import CHEAP, NO_COUNTS, NO_ENERGY

HERE = Path(__file__).parent
ORIGINAL = HERE.parent/"history_control/evidence/jobs"
SOLVERS = (17, 53)
METRICS = ("strict", "shortest", "exact")
INDEX = {a: i for i, a in enumerate(METHODS)}


def sources():
    files = [HERE/"challenge.py", HERE/"challengers.py", HERE/"PLAN.md",
             HERE.parent/"answer_archive/reader.py", HERE.parent/"answer_archive/budget.py",
             HERE.parent/"history_control/history.py"]
    return {f.name: digest(f) for f in files}


def environment(root, job):
    env = read(root/"environment.json")
    require(env["job"] == job and job.isdecimal() and env["seed"] == START and "GH200" in env["gpu"]
            and env["precision"] == "bf16 autocast, high FP32 matmul", "environment identity")


def parameter_counts(name):
    if name in ("native", "mode"):
        return 0, 0
    if name == "private" or name in DEEP:
        # The disabled residual parameter and its 48 head inputs per scalar.
        disabled = 49*(int(name in NO_ENERGY)+6*int(name in NO_COUNTS))
        return 44260, 44260-disabled
    channels = 3 + int(name not in NO_ENERGY) + 6*int(name not in NO_COUNTS)
    inputs = channels + 36*int(name == "histogram") + 24*int(name == "patch")
    patch = (12*9+1)*32 + 33*32 + 33*8 if name == "patch" else 0
    count = (inputs+1)*64 + 65*64 + 65 + patch + channels-3
    return count, count


def timing(stats):
    rows = {}
    require(set(stats) == set(METHODS), "selector timing methods")
    for name in METHODS:
        item = stats[name]
        times, extra = [np.asarray(item[key]) for key in ("seconds", "extra_bytes")]
        params = parameter_counts(name)
        require(times.shape == extra.shape == (4*len(METHODS),) and np.isfinite(times).all()
                and (times > 0).all() and (extra > 0).all() and extra.dtype.kind in "iu"
                and params == (item["parameters"], item["active"]), "timing or parameter count")
        rows[name] = dict(ms_per_layout=float(times.mean()*1000/BATCH),
                          median_batch_ms=float(np.median(times)*1000), peak_bytes=int(extra.max()),
                          parameters=params[0], connected_parameters=params[1])
    return rows


def training(root):
    done = read(root/"done.json")
    environment(root, done["job"])
    cfg = config(sources())
    require(cfg == done["config"] == read(root/"config.json"), "training configuration")
    private = read(ORIGINAL/"9682669/done.json", REFERENCE)
    refs = {f["seed"]: f for f in private["fits"] if f["arm"] == "private"}
    expected = [(s, a) for s in FIT_SEEDS for a in ARMS]
    schedule = [1, 20, *range(200, STEPS+1, 200)]
    log = [json.loads(v) for v in (root/"train.jsonl").read_text().splitlines()]
    require([(r["seed"], r["arm"], r["step"]) for r in log] ==
            [(s, a, step) for s, a in expected for step in schedule], "missing optimizer records")
    time = {"private": [refs[s]["seconds"] for s in FIT_SEEDS], **{a: [] for a in ARMS}}
    dev = {"private": [done["private"][str(s)]["selected"] for s in FIT_SEEDS], **{a: [] for a in ARMS}}
    for (s, a), fit in zip(expected, done["fits"], strict=True):
        records = [r for r in log if (r["seed"], r["arm"]) == (s, a)]
        require((fit["seed"], fit["arm"], fit["schedule"], fit["steps"]) ==
                (s, a, refs[s]["schedule"], STEPS) and len(bytes.fromhex(fit["ema_sha"])) == 32
                and (a not in DEEP or fit["initialization"] == refs[s]["initialization"]),
                "fit schedule, initialization or receipt")
        require(records[-1]["dev"] == fit["dev"] and fit["dev"]["n"] == 512
                and sum(r["updates"] for r in records) == STEPS
                and all(len(r["mean"]) == 5 and np.isfinite(r["mean"]).all() for r in records)
                and fit["seconds"] > 0 and fit["peak_bytes"] > 0, "incomplete training")
        weight = root/f"{s}_{a}_{STEPS}.pt"
        if weight.exists():
            require(digest(weight) == fit["ema_sha"], "wrong final weight")
        time[a].append(fit["seconds"])
        dev[a].append(fit["dev"]["selected"])
    return dict(job=done["job"], sha=digest(root/"done.json"), dev_by_seed=dev, seconds_by_seed=time,
                new_fit_seconds=sum(sum(time[a]) for a in ARMS), selector=timing(done["timing"]))


def join(root, job, row):
    original = ORIGINAL/job
    meta = read(original/"score.json", SHARDS[job])
    require((meta["job"], meta["seed"], meta["part"], meta["table"], meta["n"], meta["fit_sha"]) ==
            (job, row["seed"], row["part"], TABLE, HALF, REFERENCE)
            and meta["offset"] == (0 if row["part"] == "first" else HALF)
            and row["shard_sha"] == SHARDS[job], "archive identity")
    files = [(original/"groups.npz", meta["groups_sha"]),
             (root/f"choices_{job}.npz", row["choices_sha"]), (root/f"groups_{job}.npz", row["groups_sha"])]
    require(all(digest(f) == stamp for f, stamp in files), "archive, sealed choice or label hash")
    with np.load(files[1][0], allow_pickle=False) as inp:
        choice = inp["choice"]
    with np.load(files[0][0], allow_pickle=False) as inp:
        labels = {m: inp[m][:, :8] for m in METRICS}
        ref = inp["short"]
        native = inp["e"][:, :8].argmin(1)
    require(choice.shape == (HALF, len(METHODS), len(FIT_SEEDS)) and choice.dtype == np.uint8
            and choice.max() < 8 and (choice[:, INDEX["native"]] == native[:, None]).all()
            and (choice[:, INDEX["mode"]] == choice[:, INDEX["mode"], :1]).all(),
            "bad or nondeterministic baseline")
    require(not (labels["exact"] & ~labels["strict"]).any()
            and not (labels["strict"] & ~labels["shortest"]).any(), "incoherent original labels")
    results = {m: outcomes(choice, v) for m, v in labels.items()}
    with np.load(files[2][0], allow_pickle=False) as inp:
        require(set(inp.files) == set(results) and all(inp[m].dtype == np.bool_ and
                np.array_equal(inp[m], v) for m, v in results.items()), "new label assignment")
    delta = choice[:, INDEX["private"]] != ref
    prev = labels["strict"][np.arange(HALF)[:, None], ref]
    drift = results["strict"][:, INDEX["private"]] != prev
    require(row["private_choice_delta"] == delta.sum() and row["private_strict_delta"] == drift.sum()
            and row["available"] == labels["strict"].any(1).sum()
            and row["selected"] == results["strict"].sum(0).tolist(), "summary count")
    return dict(**results, bank=labels["strict"], choice=choice, drift=drift, slot_delta=delta)


def collect(roots, fit_sha):
    sets, jobs = {}, []
    for root in roots:
        receipt = read(root/"score.json")
        locked = read(root/"locked.json")
        environment(root, receipt["job"])
        require(receipt["fit_sha"] == fit_sha and receipt["config"] == config(sources())
                and set(locked) == set(receipt) and all(receipt[k] == v for k, v in locked.items() if k != "rows")
                and set(locked["rows"]) == set(receipt["rows"]), "scoring configuration")
        jobs.append(receipt["job"])
        for job, row in receipt["rows"].items():
            before = locked["rows"][job]
            require(set(before) == {"seed", "part", "shard_sha", "choices_sha", "seconds"}
                    and all(row[k] == v for k, v in before.items()) and job in SHARDS, "sealed state")
            key = row["seed"], row["part"]
            require(key not in sets, "duplicate solver shard")
            sets[key] = join(root, job, row)
    require(set(sets) == {(s, p) for s in SOLVERS for p in ("first", "last")}, "missing shard")
    def assemble(name):
        return np.stack([np.concatenate([sets[s, part][name] for part in ("first", "last")]) for s in SOLVERS])
    return {k: assemble(k) for k in next(iter(sets.values()))}, jobs


def contrast(x, y):
    """Inputs have axes solver, layout, reader. The bootstrap unit is the layout."""
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError("unpaired methods")
    def matrix(a):
        return a.transpose(0, 2, 1).reshape(-1, a.shape[1])
    q = paired(matrix(x), matrix(y))
    d = x.astype(float)-y
    return dict(change_pp=float(q["change_pp"]),
                low_pp=None if q["low_pp"] is None else float(q["low_pp"]),
                high_pp=None if q["high_pp"] is None else float(q["high_pp"]),
                solver_pp=(d.mean((1, 2))*100).tolist(), reader_pp=(d.mean((0, 1))*100).tolist(),
                gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                gains_by_fit=(d > 0).sum(1).tolist(), losses_by_fit=(d < 0).sum(1).tolist())


def analyze(d):
    # For each unique panel the supplied metric allows several distinct solutions.
    success = d["strict"]
    available = d["bank"].any(2)
    mixed = available & ~d["bank"].all(2)
    n = len(available[0])
    scores = {}
    native = success[:, :, INDEX["native"]]
    for name, i in INDEX.items():
        h = success[:, :, i]
        possible = available[:, :, None]
        require(not (h & ~possible).any(), "impossible selected hit")
        scores[name] = dict(strict_pct=float(h.mean()*100), shortest_pct=float(d["shortest"][:, :, i].mean()*100),
                            exact_pct=float(d["exact"][:, :, i].mean()*100), by_fit=h.sum(1).tolist(),
                            mixed_pct=float(h[mixed].mean()*100) if mixed.any() else None,
                            overlooked=int((possible & ~h).sum()), repaired=int((h & ~native).sum()),
                            displaced=int((native & ~h).sum()))
    pairs = [("private", k) for k in METHODS if k != "private"]
    pairs += [(a, "native") for a in METHODS if a not in ("private", "native")]
    pairs += [("patch", "combined"), ("patch", "histogram"), ("histogram", "combined"),
              ("combined", "calibrated"), ("combined", "counts"), ("no_counts", "neither"),
              ("no_energy", "neither")]
    comparisons = {a+"-"+b: contrast(success[:, :, INDEX[a]], success[:, :, INDEX[b]]) for a, b in pairs}
    main = comparisons["private-patch"]
    def positive(a):
        v = comparisons["private-"+a]["low_pp"]
        return v is not None and v > 0
    gates = dict(strict_parity=not bool(d["drift"].any()), patch_bounds=positive("patch"),
                 all_cheap_bounds=all(positive(a) for a in CHEAP),
                 patch_by_solver=min(main["solver_pp"]) > 0, patch_by_reader=min(main["reader_pp"]) > 0)
    return dict(layouts=n, panels=int(available.size), decisions_per_arm=int(native.size),
                available_pct=float(available.mean()*100), mixed_panels=int(mixed.sum()),
                available_by_solver=available.sum(1).tolist(), mixed_by_solver=mixed.sum(1).tolist(),
                private_slot_changes=int(d["slot_delta"].sum()), private_strict_changes=int(d["drift"].sum()),
                scores=scores, contrasts=comparisons, primary=main, gates=gates,
                beats_all_cheap=all(gates.values()))


def report(train, score):
    fit = training(train)
    data, jobs = collect(score, fit["sha"])
    result = analyze(data)
    return dict(**result, solvers=list(SOLVERS), readers=list(FIT_SEEDS), fit=fit, scoring_jobs=jobs,
                test_sha=TABLE, notes=[
                    "The reused history-control layouts served both solver generators. These are diagnostic results.",
                    "Each system uses a single fitted scorer. Counts pool all eight deployments per layout.",
                    "The 95% intervals resample paired layouts across the fixed deployments 20,000 times.",
                    "Missing intervals indicate no observed variation, without establishing equivalence.",
                    "One shared workload of 336 solver descents is excluded from all selector timings.",
                    "The private fit times refer to the original training run. Other fit times refer to this run.",
                    "Ablations remove explicit features. Spatial networks can still infer counts internally."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("score", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    arg = cli.parse_args()
    res = report(arg.train, arg.score)
    arg.out.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False)+"\n")
    print("private-patch", res["primary"], "gates", res["gates"])
