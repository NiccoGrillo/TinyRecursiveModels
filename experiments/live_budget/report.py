"""Reproduce the live Maze allocation study from compact CPU outcome records."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..conditional_paths.checks import require
from ..conditional_paths.report import read, sha
from ..prefix_memory.metrics import paired
from .adaptive import BATCH, EXTEND, METHODS, ROUTES, columns, summarize


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
JOBS = EVIDENCE/"jobs"
N, REPS, READER_SEEDS = 8192, 28, (17, 53, 79, 107)
FIT = "9682669"
RECEIPT = "ab0b384a95e8a643996174afc7d7a742b52874ca519e2c50b180fed39bf80c95"
TABLE = "823b99612fed3e8c0a3b12e694b619e519c085e91938183d2f68f87b548e69d7"
SCORER = "4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585"
SOLVERS = {
    17: (12000017, "d9ed5b1bd6d9008b6b66fff7660fd11a3716da3739f0b92f071d0b68de16ff09"),
    53: (12000053, "f241d33f07ce3deb8256c4548a0ab273223844fbabcbe6c438c2de189225d577"),
    "released": (12000079, "812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde"),
}
DESCENTS = dict(short=336, depth=672, full=1344, wide=672, reader=651, energy=651, narrow=336)
METRICS = ("strict", "shortest", "exact")
INDEX = {name: i for i, name in enumerate(METHODS)}


def code():
    packages = {"live_budget": ("live.py", "adaptive.py", "PLAN.md", "evidence/fresh.json"),
                "history_control": ("history.py",), "alternative_descent": ("backbone.py",),
                "conditional_paths": ("branches.py", "proposal.py", "feedback.py", "evidence/validation.json"),
                "prefix_memory": ("io_utils.py", "metrics.py"),
                "answer_archive": ("collect.py", "reader.py", "budget.py"),
                "decision_campaign": ("decision.slurm",)}
    return {Path(file).name: sha(HERE.parent/package/file)
            for package, files in packages.items() for file in files}


def ledger(root=EVIDENCE):
    with (root/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    records = {e["JobIDRaw"]: e for e in entries}
    require(len(entries) == len(records), "duplicate accounting record")
    result, total, failures = {}, 0, []
    for line in (root/"jobs.txt").read_text().splitlines():
        job, _, limit, stage, fit, name = line.split()
        require(job.isdecimal() and job in records and stage == "live" and fit == FIT,
                "unexpected evaluation entry")
        row = records.pop(job)
        seed = int(name) if name.isdecimal() else name
        require(seed in SOLVERS and int(row["TimelimitRaw"]) == int(limit) <= 540,
                "wrong solver or job limit")
        elapsed = int(row["ElapsedRaw"])
        require(0 <= elapsed <= int(limit)*60 + 60, "elapsed time outside allocation")
        total += elapsed
        if row["State"].split()[0] in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"):
            failures.append(dict(job=job, seconds=elapsed, state=row["State"]))
            continue
        require(row["State"] == "COMPLETED" and row["ExitCode"] == "0:0" and elapsed > 0
                and "gres/gpu=1" in row["AllocTRES"].split(","), "incomplete live evaluation")
        require(seed not in result, "duplicate successful solver")
        result[seed] = (job, elapsed)
    require(not records and set(result) == set(SOLVERS), "missing or unaccounted solver")
    return result, total, failures


def schema(n):
    b = (n, len(METHODS), 4)
    shape = dict(choice=(b, np.uint8), route=((n, 2, 4), bool),
                 e=((n, 128), np.float32), min_energy=((n,), np.float32),
                 early_score=((n, 4), np.float32), score_delta=((n, 4), np.float32),
                 score_choice_changed=((n, 4), bool), score_route_changed=((n, 4), bool),
                 width_grid_delta=((n, 2), np.uint8))
    for k, dtype in (("grid", np.uint8), ("energy", np.float32), ("answer", bool), ("choice", bool)):
        shape[f"compact_{k}_delta"] = ((n, 2, 4), dtype)
    for k in METRICS:
        shape[k] = (b, bool)
        shape["available" if k == "strict" else "available_"+k] = (b, bool)
        shape["bank_"+k] = ((n, 128), bool)
    return shape


def allocate(values):
    """Independent reconstruction of the GPU sort, retaining input order on ties."""
    panels = values.reshape(-1, BATCH, 4)
    low = np.argsort(panels, axis=1, kind="stable")[:, :EXTEND]
    take = np.zeros_like(panels, dtype=bool)
    np.put_along_axis(take, low, True, axis=1)
    return take.reshape(values.shape)


def validate(a, n=N):
    shape = schema(n)
    require(n > 0 and n % BATCH == 0 and set(a) == set(shape), "incomplete arrays")
    for k, (dims, dtype) in shape.items():
        require(a[k].shape == dims and a[k].dtype == dtype and np.isfinite(a[k]).all(),
                "invalid values or shape in "+k)
    masks, choice, e = a["route"], a["choice"], a["e"]
    require(np.array_equal(e[:, :8].min(1), a["min_energy"]), "early energy")
    require(np.array_equal(masks[:, 0], allocate(a["early_score"])), "wrong reader allocation")
    energy = -np.broadcast_to(a["min_energy"][:, None], (n, 4))
    require(np.array_equal(masks[:, 1], allocate(energy)), "wrong energy allocation")
    require((a["score_delta"] >= 0).all() and
            not (a["score_choice_changed"] & (a["score_delta"] == 0)).any(),
            "early score discrepancy")
    changed = a["score_route_changed"].reshape(-1, BATCH, 4)
    require(not (changed.any(1) & (a["score_delta"].reshape(-1, BATCH, 4).max(1) == 0)).any()
            and (changed.sum(1) % 2 == 0).all() and (changed.sum(1) <= 2*EXTEND).all()
            and ((masks[:, 0] ^ a["score_route_changed"]).reshape(-1, BATCH, 4).sum(1) == EXTEND).all(),
            "early route discrepancy")
    require((a["compact_grid_delta"] <= 16).all() and (a["width_grid_delta"] <= 8).all(),
            "invalid number of grid differences")
    flags = {k: a["bank_"+k] for k in METRICS}
    require(not (flags["exact"] & ~flags["strict"]).any()
            and not (flags["strict"] & ~flags["shortest"]).any(), "inconsistent candidate outcomes")
    for key, v in summarize(flags, choice, masks).items():
        require(np.array_equal(v, a[key]), "choices and flags disagree for "+key)
    for c, method in enumerate(ROUTES):
        i = INDEX[method]
        on = masks[:, c]
        id_diff = (choice[:, i] != choice[:, INDEX["full"]]) & on
        require(np.array_equal(id_diff, a["compact_choice_delta"][:, c]), "choice drift")
        drift = a["compact_answer_delta"][:, c]
        count = a["compact_grid_delta"][:, c]
        require(not (drift & (~on | (~id_diff & (count == 0)))).any() and not count[~on].any(),
                "impossible answer drift")
        for j in range(4):
            tail = columns(method, j)[8:]
            active = on[:, j]
            want = np.abs(e[:, tail] - e[:, 8:24]).max(1)
            require(np.array_equal(np.where(active, want, 0), a["compact_energy_delta"][:, c, j]),
                    "compact energy mismatch")
            require((e[~active][:, tail] == e[~active, :1]).all(), "energy in a padded tail")
            for key, y in flags.items():
                k = y[:, tail]
                require((k[~active] == y[~active, :1]).all(), "outcome in a padded tail")
                require(((k[active] != y[active, 8:24]).sum(1) <= count[active, j]).all(),
                        "flag changed without a grid change")
                unequal = a[key][:, i, j] != a[key][:, INDEX["full"], j]
                require(not (unequal & active & ~drift[:, j]).any(), "impossible compact win or loss")
    for y in flags.values():
        for i, (start, ids) in enumerate(((24, range(8)), (40, [0, 1, 2, 3, 8, 9, 10, 11]))):
            require(((y[:, start:start+8] != y[:, ids]).sum(1) <= a["width_grid_delta"][:, i]).all(),
                    "width prefix flags disagree")


def load(seed, job, seconds, expected):
    folder = JOBS/job
    env = read(folder/"environment.json")
    require(env["seed"] == 384157 and "GH200" in env["gpu"], "device or startup seed")
    obj = read(folder/"score.json")
    require((obj["job"], obj["seed"], obj["root"], obj["solver_sha"]) ==
            (job, seed, *SOLVERS[seed]), "generator identity")
    require(obj["code"] == expected and obj["scorer"] == SCORER and obj["table"] == TABLE,
            "source, scorer or test digest")
    require((obj["batch"], obj["continued"], obj["n"], obj["methods"], obj["routes"], obj["readers"]) ==
            (BATCH, EXTEND, N, list(METHODS), list(ROUTES), list(READER_SEEDS)), "order")
    fits = HERE.parent/"history_control"/"evidence"/"jobs"/FIT/"done.json"
    require(sha(fits) == obj["fit_sha"] == RECEIPT and obj["fit"] == FIT, "fit identity")
    weights = {str(f["seed"]): f["ema_sha"] for f in read(fits)["fits"]
               if f["arm"] == "private" and f["steps"] == 9600}
    require(obj["ema"] == weights and len(weights) == 4, "wrong reader checkpoints")
    audit = obj["audit"]
    require(audit["seed"] == obj["root"]+100000 and audit["native"] is True and
            audit["standalone"] == list(METHODS) and audit["full_choices"] == 4, "startup parity")
    for file, key in (("groups", "groups_sha"), ("selections", "selections_sha"), ("private", "grids_sha")):
        path = folder/(file+".npz")
        require(len(bytes.fromhex(obj[key])) == 32, "invalid file digest")
        if file == "groups" or path.exists():
            require(sha(path) == obj[key], "changed "+file)
    require(0 < obj["seconds"] <= seconds+2 and obj["peak_bytes"] > 0, "selection timing")
    with np.load(folder/"groups.npz", allow_pickle=False) as rec:
        a = dict(rec)
    validate(a)
    if (folder/"selections.npz").exists():
        with np.load(folder/"selections.npz", allow_pickle=False) as f:
            require(set(f.files) == {k for k in a if k not in METRICS and not
                    k.startswith(("bank_", "available"))} and all(np.array_equal(a[k], f[k]) for k in f),
                    "pre-label receipts changed")
    return a, obj


def contrast(x, y):
    """Solver by layout by reader. Every bootstrap unit is an intact native batch."""
    if x.shape != y.shape or x.ndim != 3 or x.shape[1] % BATCH or x.shape[2] != 4:
        raise ValueError("unmatched deployments")
    def blocks(a):
        return a.transpose(0, 2, 1).reshape(len(a)*4, -1, BATCH).mean(2)
    result = paired(blocks(x), blocks(y))
    # Python floats keep subsequent threshold comparisons JSON-serializable.
    for key in ("change_pp", "low_pp", "high_pp"):
        if result[key] is not None:
            result[key] = float(result[key])
    d = x.astype(float)-y
    # The helper's sign counts refer to batch means. Report the individual switches.
    return dict(change_pp=result["change_pp"], low_pp=result["low_pp"], high_pp=result["high_pp"],
                solver_pp=(d.mean((1, 2))*100).tolist(), reader_pp=(d.mean((0, 1))*100).tolist(),
                by_fit_pp=result["by_fit_pp"], gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                gains_by_fit=(d > 0).sum(1).tolist(), losses_by_fit=(d < 0).sum(1).tolist())


def rates(x):
    return dict(pct=float(x.mean()*100), by_fit=x.sum(1).tolist(),
                solver_pct=(x.mean((1, 2))*100).tolist(), reader_pct=(x.mean((0, 1))*100).tolist())


def costs(timing):
    require(set(timing) == set(METHODS), "missing timing control")
    records, values = {}, {}
    for method in METHODS:
        times = np.asarray(timing[method]["seconds"], dtype=float)
        peak = np.asarray(timing[method]["extra_bytes"])
        require(times.shape == peak.shape == (REPS,) and np.isfinite(times).all()
                and (times > 0).all() and (peak > 0).all() and peak.dtype.kind in "iu",
                "invalid standalone measurement")
        values[method] = times
        records[method] = dict(ms_per_layout=float(times.mean()*1000/BATCH),
                               layouts_per_second=float(BATCH/times.mean()),
                               median_batch_ms=float(np.median(times)*1000),
                               p95_batch_ms=float(np.quantile(times, .95)*1000),
                               peak_extra_bytes=int(peak.max()))
    # One common draw of development batches for each pair of standalone policies.
    weights = np.random.default_rng(27611).multinomial(REPS, np.full(REPS, 1/REPS), size=20000)
    means = np.einsum("ab,bc->ac", weights.astype(float),
                      np.stack(list(values.values()), axis=1), optimize=False)
    require((means > 0).all() and np.isfinite(means).all(), "invalid timing resample")
    ratios = {}
    for name in ROUTES:
        ratios[name] = {}
        for ref in ("full", "wide", "depth", "short", "energy" if name == "reader" else "reader"):
            draws = means[:, INDEX[ref]]/means[:, INDEX[name]]
            lo, hi = np.quantile(draws, [.025, .975])
            ratios[name][ref] = dict(speedup=float(values[ref].mean()/values[name].mean()),
                                     low=float(lo), high=float(hi))
    return dict(standalone=records, speedup_vs=ratios)


def diagnostic(a):
    routes = a["route"]
    shared = (routes[:, 0] & routes[:, 1]).sum(0)
    info = dict(early_max_delta=float(a["score_delta"].max()),
                early_nonzero_by_reader=(a["score_delta"] > 0).sum(0).tolist(),
                early_choices_changed=a["score_choice_changed"].sum(0).tolist(),
                early_routes_changed=a["score_route_changed"].sum(0).tolist(),
                shared_slots_by_reader=shared.tolist(),
                slots_per_reader=int(len(routes)//BATCH*EXTEND),
                width_prefix_grid_changes=a["width_grid_delta"].sum(0).tolist())
    for i, method in enumerate(ROUTES):
        info[method] = dict(
            changed_grids=a["compact_grid_delta"][:, i].sum(0).tolist(),
            changed_choices=a["compact_choice_delta"][:, i].sum(0).tolist(),
            changed_answers=a["compact_answer_delta"][:, i].sum(0).tolist(),
            max_energy_delta=float(a["compact_energy_delta"][:, i].max()))
    return info


def metric(data, key):
    """Summarize actual deployed answers. Replay and energy references are additional."""
    def stack(k):
        return np.stack([a[k] for a in data])
    flags = stack("bank_"+key)
    e = stack("e")
    route = stack("route")
    answers = stack(key)
    avail = stack("available" if key == "strict" else "available_"+key)
    y = {method: answers[:, :, i] for i, method in enumerate(METHODS)}
    possible = {method: avail[:, :, i] for i, method in enumerate(METHODS)}
    for method in ("short", "full", "depth", "wide", "narrow", "terminal"):
        idx = list(range(16, 24)) if method == "terminal" else columns(method, 0)
        which = np.asarray(idx)[e[:, :, idx].argmin(-1)]
        hit = np.take_along_axis(flags, which[..., None], axis=-1)
        y["native_"+method] = np.broadcast_to(hit, y["short"].shape)
    for i, method in enumerate(ROUTES):
        y["replay_"+method] = np.where(route[:, :, i], y["full"], y["short"])
    contrasts = [(m, b) for m in ROUTES for b in ("full", "short", "depth", "wide", "replay_"+m)]
    contrasts += [("reader", "energy"), ("full", "short"), ("wide", "depth"),
                  ("narrow", "short"), ("short", "native_full"), ("full", "native_terminal")]
    contrasts += [(m, "native_"+m) for m in ("short", "full", "wide", "depth", "narrow")]
    selected = {m+"-"+b: contrast(y[m], y[b]) for m, b in contrasts}
    ceiling = {m+"-"+b: contrast(possible[m], possible[b]) for m, b in contrasts
               if m in possible and b in possible}
    upper = {m+"-"+b: contrast(y[m], possible[b]) for m in ROUTES for b in ("depth", "wide")}
    expected = y["short"].mean() + EXTEND/BATCH*(y["full"].mean()-y["short"].mean())
    return dict(accuracy={m: rates(a) for m, a in y.items()},
                available={m: rates(a) for m, a in possible.items()},
                overlooked={m: int((a & ~y[m]).sum()) for m, a in possible.items()},
                contrasts=selected, available_contrasts=ceiling, vs_available=upper,
                random_replay_expected_pct=float(100*expected))


def evaluate(seeds, data, timings):
    require(len(seeds) == len(data) == len(timings) and len(data) > 0, "missing estimates")
    n = len(data[0]["e"])
    stats = {key: metric(data, key) for key in METRICS}
    strict = stats["strict"]["contrasts"]
    primary = strict["reader-full"]
    priority = strict["reader-energy"]
    timing = [costs(t) for t in timings]
    speed = [t["speedup_vs"]["reader"]["full"]["speedup"] for t in timing]
    work = DESCENTS["reader"]/DESCENTS["full"]
    gates = dict(work=work <= .5, speed=min(speed) >= 1.5,
                 accuracy=primary["low_pp"] is not None and primary["low_pp"] > -.10)
    learned = (priority["low_pp"] is not None and priority["low_pp"] > 0 and
               min(priority["solver_pp"]) > 0 and min(priority["reader_pp"]) > 0)
    return dict(solvers=list(seeds), readers=list(READER_SEEDS), layouts=n, batches=n//BATCH,
                decisions=n*4*len(data), primary=primary, priority=priority, metrics=stats,
                work_ratio=work, speedup=speed, timing=timing, gates=gates,
                efficiency_pass=all(gates.values()), priority_pass=learned,
                diagnostics=[diagnostic(a) for a in data])


def report():
    jobs, seconds, failures = ledger()
    table = read(EVIDENCE/"fresh.json")["test"]
    require(table["sha256"] == TABLE and table["rows"] == N and table["seed"] == 8051631
            and table["excludes"] == 185368, "fresh split mismatch")
    expected = code()
    arrays, times = {}, {}
    for seed, (job, elapsed) in jobs.items():
        arrays[seed], meta = load(seed, job, elapsed, expected)
        times[seed] = meta["timing"]
    def section(seeds):
        return evaluate(seeds, [arrays[s] for s in seeds], [times[s] for s in seeds])
    return dict(main=section((17, 53)), transfer=section(("released",)), descents=DESCENTS,
                batch=BATCH, continued=EXTEND, test_sha=TABLE, total_gpu_seconds=seconds,
                jobs={str(s): dict(job=v[0], seconds=v[1]) for s, v in jobs.items()},
                failed_attempts=failures, notes=[
                    "Each system runs one reader. Reader and solver pairings repeat the same layouts.",
                    "Intervals use 20,000 draws of 512 complete layout batches at fixed fits. Null bounds mean no observed variation.",
                    "Gains and losses count solver-layout-reader decisions, with rows by solver and columns by reader.",
                    "The main efficiency rule applies to the two ordinary solvers only. Transfer statistics are separate.",
                    "Energy routing continues high minimum energies and still selects with the same learned reader.",
                    "Native policies use energy selection from fixed panels. Replay uses full-batch suffixes under the live routes.",
                    "Random expectation is an unobserved, uniform routing calculation on full-size trajectories.",
                    "Upper bounds concern only the given candidate sets. Strict adds cell preservation to supplied shortest.",
                    "Timing intervals resample 28 paired development batches. Each speedup divides reference time by route time.",
                    "Grid differences for width controls are in wide then narrow order. Four energy masks share the same suffix."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    for group in ("main", "transfer"):
        view = result[group]
        print(group, view["primary"], view["priority"], view["speedup"], view["gates"])
