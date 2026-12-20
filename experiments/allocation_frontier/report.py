"""Reproduce the allocation confirmation using only choices, flags and receipts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..conditional_paths.checks import require
from ..conditional_paths.report import read, sha
from ..live_budget import report as live
from ..live_budget.report import (BATCH, EXTEND, FIT, METRICS, N, READER_SEEDS, RECEIPT,
                                  SCORER, allocate, contrast, rates)
from ..marginal_value.priority import FEATURES, STATS
from ..marginal_value.report import replay
from .paths import (CAPACITY, DESCENTS, METHODS, POLICY, REPS, ROOTS, ROUTES, START,
                    TEST, WIDTH, columns)

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
FROZEN = HERE.parent/"marginal_value/evidence/jobs/9707276/17/9707276/policy.json"
FAMILY = ("risk", "wide16", "wide18")
NAME = {name: i for i, name in enumerate(METHODS)}
SIZES = tuple(len(columns(m, 0)) for m in METHODS)


def code():
    sources = live.code()
    del sources["decision.slurm"]
    for name in ("frontier.py", "paths.py", "PLAN.md"):
        sources[name] = sha(HERE/name)
    for name in ("priority.py", "rollout.py"):
        sources[name] = sha(HERE.parent/"marginal_value"/name)
    sources.update({"run.slurm": sha(HERE.parent/"replication/frontier.slurm"),
                    "fresh.json": sha(EVIDENCE/"fresh.json"), "policy.json": sha(FROZEN)})
    return sources


def ledger(folder):
    with (folder/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    records = {e["JobIDRaw"]: e for e in entries}
    require(len(entries) == len(records), "duplicate accounting record")
    selected, total, failed = {}, 0, []
    for line in (folder/"jobs.txt").read_text().splitlines():
        job, tag, limit, stage, key = line.split()
        require(stage == "score" and job.isdecimal() and job in records
                and tag.startswith("front") and tag[5:].isdecimal(), "request mismatch")
        row, seed = records.pop(job), int(key)
        require(seed in ROOTS and row["JobName"] == f"ph-front-{seed}"
                and int(row["TimelimitRaw"]) == int(limit) == 240, "solver or job limit")
        elapsed = int(row["ElapsedRaw"])
        require(0 <= elapsed <= int(limit)*60 + 60, "excess elapsed time")
        total += elapsed
        if row["State"].split()[0] in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"):
            failed.append(dict(job=job, seconds=elapsed, state=row["State"]))
            continue
        require(seed not in selected and row["State"] == "COMPLETED" and row["ExitCode"] == "0:0"
                and elapsed > 0 and "gres/gpu=1" in row["AllocTRES"].split(","), "invalid execution")
        selected[seed] = (job, elapsed)
    require(not records and set(selected) == set(ROOTS), "missing or unaccounted solver")
    return selected, total, failed


def schema(n):
    return dict(energy=((n, CAPACITY), np.float32), scores=((n, 4, sum(SIZES)), np.float32),
                choice=((n, len(METHODS), 4), np.uint8), route=((n, 2, 4), bool),
                features=((n, 4, len(FEATURES)), np.float32),
                probs=((n, 4, 3), np.float64), priority=((n, 2, 4), np.float64),
                compact_drift=((n, 2, 4), bool), distinct_calls=((n,), np.uint8))


def representatives(ids, energy):
    """Match duplicate grids by their canonical ID. Lowest energy then earliest."""
    c = np.arange(ids.shape[1])
    same = ids[:, :, None] == ids[:, None, :]
    better = (energy[:, :, None] > energy[:, None, :]) | (
        (energy[:, :, None] == energy[:, None, :]) & (c[:, None] > c[None, :]))
    return ~(same & better).any(2)


def verify_forecasts(a, first, policies):
    f, p = a["features"], a["probs"]
    require(len(policies) == 4 and (p >= 0.).all() and (p <= 1.).all(), "invalid probability")
    want = np.stack([replay(f[:, j], model) for j, model in enumerate(policies)], 1)
    require(np.allclose(p, want, atol=1e-12, rtol=1e-12), "forecast mismatch")
    risk, rescue, harm = np.moveaxis(p, 2, 0)
    expected = np.stack((risk*rescue-(1.-risk)*harm, risk), 1)
    require(np.allclose(a["priority"], expected, atol=1e-12, rtol=1e-12), "wrong priority")
    for i, name in enumerate(ROUTES):
        require(np.array_equal(allocate(-a["priority"][:, i]), a["route"][:, i]),
                "route mismatch "+name)
    e = a["energy"][:, :8]
    ids = first[:, :8]
    s = a["scores"][:, :, :8]
    idx = a["choice"][:, 0]
    require((idx < 8).all(), "invalid early choice")
    winner = np.take_along_axis(ids, idx, 1)
    minimum = e.argmin(1)[:, None]
    ranked = np.sort(e, axis=1)
    keep = representatives(ids, e)
    top = np.sort(np.where(keep[:, None], s, -np.inf), axis=2)
    margin = np.where(np.isfinite(top[:, :, -2]), top[:, :, -1]-top[:, :, -2], 0.)
    exact = {0: np.take_along_axis(s, idx[:, :, None], 2).squeeze(2),
             2: np.take_along_axis(e, idx, 1), 3: ranked[:, :1],
             6: ranked[:, 1:2]-ranked[:, :1], 7: margin, 14: keep.sum(1)[:, None],
             15: (ids[:, None] == winner[:, :, None]).sum(2),
             19: winner == np.take_along_axis(ids, minimum, 1)}
    for k, values in exact.items():
        require((f[:, :, k] == values).all(), "early feature "+FEATURES[k])
    for k, values in ((4, e.mean(1)[:, None]), (5, e.std(1)[:, None]),
                      (12, s.mean(2)), (13, s.std(2))):
        require(np.allclose(f[:, :, k], values, atol=.0002, rtol=1e-5), "early feature "+FEATURES[k])


def verify_calls(a, first):
    """Verify that shared masks produce exactly the same recorded continuation."""
    n = len(first)
    tails = [columns(m, j)[8:] for m in ROUTES for j in range(4)]
    for i in range(0, n, BATCH):
        sl = slice(i, i+BATCH)
        unique = {}
        for take, ids in zip(a["route"][sl].reshape(BATCH, -1).T, tails, strict=True):
            prev = unique.setdefault(take.tobytes(), ids)
            if prev != ids:
                for t in (first, a["energy"]):
                    require(np.array_equal(t[sl, ids], t[sl, prev]), "inconsistent shared suffix")
        require((a["distinct_calls"][sl] == len(unique)).all(), "wrong continuation count")


def validate(a, outcomes, policies, n=N):
    """Replay priority, stable allocation, duplicate handling, choices and flags."""
    spec = schema(n)
    require(n > 0 and n % BATCH == 0 and set(a) == set(spec)
            and set(outcomes) == {"first", *METRICS}, "incomplete records")
    for k, (dims, dtype) in spec.items():
        require(a[k].shape == dims and a[k].dtype == dtype and np.isfinite(a[k]).all(),
                "invalid array "+k)
    first, energy = outcomes["first"], a["energy"]
    require(first.shape == (n, CAPACITY) and first.dtype == np.int16 and (first >= 0).all()
            and (first <= np.arange(CAPACITY)).all()
            and np.array_equal(first, np.take_along_axis(first, first, axis=1)), "bad duplicate map")
    for k in METRICS:
        y = outcomes[k]
        require(y.shape == first.shape and y.dtype == bool
                and np.array_equal(y, np.take_along_axis(y, first, 1)), "inconsistent flags "+k)
    require(not (outcomes["exact"] & ~outcomes["strict"]).any()
            and not (outcomes["strict"] & ~outcomes["shortest"]).any(), "inconsistent scoring")
    verify_forecasts(a, first, policies)
    verify_calls(a, first)
    selected, possible = ({k: np.empty_like(a["choice"], dtype=bool) for k in METRICS}
                          for _ in range(2))
    answers = np.empty_like(a["choice"], dtype=np.int16)
    offset = 0
    rows = np.arange(n)
    for i, name in enumerate(METHODS):
        for j in range(4):
            cols = np.asarray(columns(name, j))
            ids, e = first[:, cols], energy[:, cols]
            s = a["scores"][:, j, offset:offset+len(cols)]
            keep = representatives(ids, e)
            pick = a["choice"][:, i, j]
            active = np.ones_like(keep)
            if name in ROUTES:
                on = a["route"][:, ROUTES.index(name), j]
                active[~on, 8:] = False
                require(not ids[~on, 8:].any() and (e[~on, 8:] == e[~on, :1]).all()
                        and not s[~on, 8:].any() and np.array_equal(s[~on, :8], a["scores"][~on, j, :8])
                        and np.array_equal(pick[~on], a["choice"][~on, 0, j]), "halted suffix")
            result = np.where(active & keep, s, -np.inf).argmax(1)
            require(np.array_equal(pick, result), "incorrect winner "+name)
            answers[:, i, j] = ids[rows, pick]
            for k in METRICS:
                y = outcomes[k][:, cols]
                selected[k][:, i, j] = y[rows, pick]
                possible[k][:, i, j] = (y & active).any(1)
        offset += SIZES[i]
    drift = (answers[:, 2:4] != answers[:, 1:2]) & a["route"]
    require(np.array_equal(a["compact_drift"], drift), "unexplained compact drift")
    return dict(selected=selected, possible=possible, answers=answers, first=first, **a)


def load(folder, seed, job, seconds, expected):
    folder = folder/"jobs"/job
    env = read(folder/"environment.json")
    require(env["seed"] == START and "GH200" in env["gpu"], "device or startup seed")
    obj = read(folder/"score.json")
    require((obj["job"], obj["seed"], obj["root"], obj["solver_sha"]) ==
            (job, seed, ROOTS[seed], live.SOLVERS[seed][1]), "solver identity")
    require(obj["code"] == expected and obj["scorer"] == SCORER and obj["table"] == TEST,
            "source, scorer or test digest")
    require((obj["batch"], obj["continued"], obj["n"], obj["methods"], obj["routes"], obj["readers"]) ==
            (BATCH, EXTEND, N, list(METHODS), list(ROUTES), list(READER_SEEDS)), "order")
    fits = HERE.parent/"history_control"/"evidence"/"jobs"/FIT/"done.json"
    require(sha(fits) == obj["fit_sha"] == RECEIPT and obj["fit"] == FIT, "fit identity")
    weights = {str(f["seed"]): f["ema_sha"] for f in read(fits)["fits"]
               if f["arm"] == "private" and f["steps"] == 9600}
    require(obj["policy_sha"] == sha(FROZEN) == POLICY, "wrong frozen policy")
    policy = read(FROZEN)
    require(obj["ema"] == weights == policy["ema"] and len(weights) == 4
            and policy["seeds"] == list(READER_SEEDS) and policy["reader_fit"] == FIT
            and policy["receipt"] == RECEIPT and policy["features"] == list(FEATURES)
            and policy["components"] == list(STATS), "wrong reader alignment")
    audit = obj["audit"]
    require(audit == read(folder/"audit.json") and audit["seed"] == ROOTS[seed]+100000
            and audit["native"] is True and audit["standalone"] == list(METHODS)
            and audit["reader_checks"] == 4 and audit["previous"] == ["gain", "risk", "wide16"],
            "startup parity")
    require(obj["timing"] == read(folder/"timing.json") and 0 < obj["seconds"] <= seconds+2
            and obj["peak_bytes"] > 0, "selection timing")
    for file, key in (("groups", "groups_sha"), ("selections", "selections_sha"), ("private", "grids_sha")):
        path = folder/(file+".npz")
        require(len(bytes.fromhex(obj[key])) == 32, "invalid file digest")
        if file != "private" or path.exists():
            require(sha(path) == obj[key], "changed "+file)
    with (np.load(folder/"selections.npz", allow_pickle=False) as rec,
          np.load(folder/"groups.npz", allow_pickle=False) as flags):
        data = validate(dict(rec), dict(flags), policy["policies"])
    return data, obj


def comparison(x, y, adjusted=False):
    """Same whole-batch percentile method for nominal and family-wise contrasts."""
    row = contrast(x, y)
    if adjusted:
        d = (x.astype(float)-y).transpose(0, 2, 1).reshape(len(x)*4, -1, BATCH).mean((0, 2))
        vals, counts = np.unique(d, return_counts=True)
        lo, hi = None, None
        if len(vals) > 1:
            draws = np.random.default_rng(27611).multinomial(len(d), counts/len(d), size=20000)
            boot = (draws*vals).sum(1)/len(d)
            tail = .025/len(FAMILY)
            lo, hi = [float(q) for q in np.quantile(boot, (tail, 1-tail))*100]
        row.update(adjusted_low_pp=lo, adjusted_high_pp=hi)
    return row


def metric(data, key):
    def stack(field):
        a = np.stack([d[field][key] for d in data])
        return {name: a[:, :, i] for i, name in enumerate(METHODS)}
    selected, possible = stack("selected"), stack("possible")
    routes = np.stack([d["route"] for d in data])
    pairs = [("gain", other) for other in METHODS if other != "gain"]
    pairs.extend((a, b) for a, b in (("risk", "full"), ("risk", "wide16"), ("risk", "wide18"),
                                     ("full", "short"), ("wide16", "short"), ("wide18", "wide16")))
    for i, name in enumerate(ROUTES):
        selected["replay_"+name] = np.where(routes[:, :, i], selected["full"], selected["short"])
        pairs.append((name, "replay_"+name))
    return dict(accuracy={m: rates(y) for m, y in selected.items()},
                available={m: rates(y) for m, y in possible.items()},
                overlooked={m: int((y & ~selected[m]).sum()) for m, y in possible.items()},
                contrasts={a+"-"+b: comparison(selected[a], selected[b],
                           key == "strict" and a == "gain" and b in FAMILY) for a, b in pairs},
                available_contrasts={"gain-"+b: contrast(possible["gain"], possible[b])
                                     for b in ("full", *FAMILY)},
                against_width_oracle={"gain-"+b: contrast(selected["gain"], possible[b]) for b in WIDTH})


def timing(stats):
    require(set(stats) == set(METHODS), "incomplete timing")
    times, records = {}, {}
    for key in METHODS:
        t = np.asarray(stats[key]["seconds"], float)
        extra = np.asarray(stats[key]["extra_bytes"])
        peak = np.asarray(stats[key]["peak_bytes"])
        require(t.shape == extra.shape == peak.shape == (REPS,) and np.isfinite(t).all()
                and (t > 0).all() and (extra > 0).all() and (peak > extra).all()
                and peak.dtype.kind in "iu" and extra.dtype.kind in "iu", "bad benchmark "+key)
        times[key] = t
        records[key] = dict(ms_per_layout=float(t.mean()*1000/BATCH),
                            layouts_per_second=float(BATCH/t.mean()),
                            p95_batch_ms=float(np.quantile(t, .95)*1000),
                            peak_bytes=int(peak.max()), peak_extra_bytes=int(extra.max()))
    w = np.random.default_rng(27611).multinomial(REPS, np.full(REPS, 1./REPS), size=20000)
    totals = np.einsum("ab,bc->ac", w, np.stack(list(times.values()), 1), optimize=False)
    require((totals > 0).all() and np.isfinite(totals).all(), "bad timing resamples")
    ratios = {}
    for name in ROUTES:
        ratios[name] = {}
        for ref in METHODS:
            if name == ref:
                continue
            draws = totals[:, NAME[ref]]/totals[:, NAME[name]]
            lo, hi = np.quantile(draws, [.025, .975])
            ratios[name][ref] = dict(speedup=float(times[ref].mean()/times[name].mean()),
                                     low=float(lo), high=float(hi))
    return dict(standalone=records, speedup_vs=ratios)


def diagnostic(a):
    first, route, e = a["first"], a["route"], a["energy"]
    take, danger = route[:, 0], route[:, 1]
    y = a["selected"]["strict"]
    short, full = y[:, 0], y[:, 1]
    g, r = y[:, NAME["gain"]], y[:, NAME["risk"]]
    groups = {}
    for name, mask in (("both", take & danger), ("gain_only", take & ~danger),
                       ("risk_only", danger & ~take), ("neither", ~take & ~danger)):
        groups[name] = dict(n=int(mask.sum()), early_wrong=int((mask & ~short).sum()),
                            full_rescues=int((mask & ~short & full).sum()),
                            full_regressions=int((mask & short & ~full).sum()),
                            live_gain_wins=int((mask & g & ~r).sum()),
                            live_risk_wins=int((mask & r & ~g).sum()))
    result = dict(routing_overlap=groups, distinct_calls=int(a["distinct_calls"][::BATCH].sum()),
                  wide16_changed_of_8=int((first[:, :8] != first[:, 24:32]).sum()),
                  wide18_changed_of_16=int((first[:, 24:40] != first[:, 40:56]).sum()),
                  shared_slots_by_reader=(take & danger).sum(0).tolist(),
                  slots_per_reader=len(first)//BATCH*EXTEND)
    for i, name in enumerate(ROUTES):
        used, chosen = route[:, i], a["choice"][:, NAME[name]]
        outcome = y[:, NAME[name]]
        delta = y[:, NAME[name]] != full
        grids, energies = [], []
        for j in range(4):
            tail = columns(name, j)[8:]
            on = used[:, j]
            grids.append(int(((first[:, tail] != first[:, 8:24]) & on[:, None]).sum()))
            energies.append(float(np.abs(e[:, tail] - e[:, 8:24])[on].max()))
        result[name] = dict(compact_changed_grids=grids, max_energy_delta=energies,
                            compact_changed_choices=((chosen != a["choice"][:, 1]) & used).sum(0).tolist(),
                            compact_changed_answers=a["compact_drift"][:, i].sum(0).tolist(),
                            compact_changed_success=(delta & used).sum(0).tolist(),
                            full_rescue_skipped=int((~used & ~short & full).sum()),
                            full_regression_skipped=int((~used & short & ~full).sum()),
                            returned_clock_counts=np.bincount((chosen//8).ravel(), minlength=3).tolist(),
                            actual_rescues=int((outcome & ~short).sum()),
                            actual_regressions=int((~outcome & short).sum()))
    return result


def decide(strict, clocks):
    primary = strict["gain-full"]
    speed = [t["speedup_vs"]["gain"]["full"]["speedup"] for t in clocks]
    work = DESCENTS["gain"]/DESCENTS["full"]
    gates = dict(work=work <= .5, speed=min(speed) >= 1.5,
                 accuracy=primary["low_pp"] is not None and primary["low_pp"] > -.10)
    passed = all(gates.values())
    family = {}
    for m in FAMILY:
        row = strict["gain-"+m]
        bound = row["adjusted_low_pp"] is not None and row["adjusted_low_pp"] > 0
        signs = min(row["reader_pp"]+row["solver_pp"]) > 0
        family[m] = dict(positive_adjusted_lower=bound, positive_signs=signs,
                         superiority=passed and bound and signs)
    return dict(primary=primary, gates=gates, efficiency_pass=passed, work_ratio=work,
                speedup=speed, secondary=family)


def report(folder=EVIDENCE):
    selected, total, failed = ledger(folder)
    fresh = read(folder/"fresh.json")["test"]
    require(fresh["sha256"] == TEST and fresh["rows"] == N and fresh["seed"] == 8056631
            and fresh["excludes"] == 242712 and sha(folder/"fresh.json") == sha(EVIDENCE/"fresh.json"),
            "wrong layout table")
    expected = code()
    data, info = zip(*(load(folder, s, *selected[s], expected) for s in ROOTS), strict=True)
    metrics = {k: metric(data, k) for k in METRICS}
    clocks = [timing(r["timing"]) for r in info]
    decision = decide(metrics["strict"]["contrasts"], clocks)
    jobs = {str(s): dict(job=r["job"], seconds=selected[s][1], collection_seconds=r["seconds"],
                         collection_peak_bytes=r["peak_bytes"], selections_sha=r["selections_sha"],
                         groups_sha=r["groups_sha"]) for s, r in zip(ROOTS, info, strict=True)}
    return dict(**decision, solvers=list(ROOTS), readers=list(READER_SEEDS), layouts=N,
                batches=N//BATCH, decisions=N*len(ROOTS)*4, metrics=metrics, timing=clocks,
                diagnostics=[diagnostic(a) for a in data], descents=DESCENTS,
                batch=BATCH, continued=EXTEND, test_sha=TEST, policy_sha=POLICY,
                total_gpu_seconds=total, jobs=jobs, failed_attempts=failed, notes=[
                    "Each system deploys one reader. Layouts repeat across two solvers and four reader fits.",
                    "95% percentile intervals use 20,000 resamples of 512 complete batches at fixed fits.",
                    "Adjusted bounds use two-sided 98 1/3% intervals for three strict comparisons after primary success.",
                    "Null intervals indicate no observed variation. They cannot establish noninferiority or superiority.",
                    "Gains and losses count solver-layout-reader decisions, with rows by solver and columns by reader.",
                    "Full includes clocks 42, 84 and 168. Replay uses full-size suffixes under the live routing decisions.",
                    "Availability is the best possible result within the actual panel. Exact agreement is reference-specific.",
                    "Overlap diagnostics use full-size potential outcomes and actual live gain-versus-risk wins.",
                    "Timing divides reference time by route time on 24 paired development batches. Peak is allocated bytes.",
                    "Timing and diagnostics appear in solver order. Width drift counts changed grids over shared draws."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    result = report(args.evidence)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print("gain minus full", result["primary"], result["speedup"], result["gates"])
    print("adjusted family", result["secondary"])
