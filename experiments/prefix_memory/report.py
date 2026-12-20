"""Offline replay of the locked Maze experiment, requiring only NumPy and public logs.

python -m experiments.prefix_memory.report --out report.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import paired, policies

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
ARMS = ("exchange", "private", "plain")
SEEDS = (17, 53)
DRAWS = {17: 345611, 53: 345643}
SCORES = ("strict", "shortest", "exact")
PAIRS = (("exchange", "private"), ("exchange", "plain"), ("private", "plain"))
PROTECTED = {"self": 1, "cross": 4}
SCORER = "4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585"
RELEASE = "812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde"
# Layout count, packed width, batch, recorded depths, seed offset.
PACKS = {"main": (8192, 8, 16, [42, 84, 168], 0),
         "wide": (1024, 32, 4, [42, 84, 168], 100000),
         "serial": (1024, 1, 16, [168, 336, 672], 200000)}
FIELDS = {"energy": np.float32, "winner": np.uint8, "first": np.int16,
          **dict.fromkeys(SCORES, np.bool_)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def sources(root):
    common = {f: sha(HERE / f) for f in
              ("solver.py", "memory.py", "protocol.py", "io_utils.py", "LOCK.md", "run.slurm")}
    common.update({"validation.json": sha(root / "validation.json"),
                   "backbone.py": sha(HERE.parent / "alternative_descent" / "backbone.py")})
    return ({**common, "fit.py": sha(HERE / "fit.py")},
            {**common, "evaluate.py": sha(HERE / "evaluate.py"), "metrics.py": sha(HERE / "metrics.py")})


def read_arrays(path, names):
    """Check all scores and duplicate references, including the two earlier reads."""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        expected = {f"{name}_{key}" for name in names for key in FIELDS}
        check(set(archive.files) == expected, f"{path}: unexpected or missing arrays")
        for name in names:
            n, k, _, depths, _ = PACKS[name]
            place = f"{path}: {name}"
            a = {}
            for key, dtype in FIELDS.items():
                shape = (len(depths), n) if key == "winner" else (len(depths), n, k)
                x = archive[f"{name}_{key}"]
                check(x.shape == shape and x.dtype == dtype, f"{place}: {key} shape or dtype")
                a[key] = x
            check(np.isfinite(a["energy"]).all(), f"{place}: nonfinite energies")
            check(np.array_equal(a["winner"], a["energy"].argmin(-1)), f"{place}: first minimum")
            check(not ((a["exact"] & ~a["strict"]) | (a["strict"] & ~a["shortest"])).any(),
                  f"{place}: score nesting")
            first = a["first"]
            check(((0 <= first) & (first <= np.arange(k))).all(), f"{place}: duplicate index")
            for key in ("first", *SCORES):
                check(np.array_equal(a[key], np.take_along_axis(a[key], first, axis=-1)),
                      f"{place}: inconsistent duplicate {key}")
            check(((a["exact"] & (first == np.arange(k))).sum(-1) <= 1).all(),
                  f"{place}: multiple distinct references")
            result[name] = a
    return result


def read_prediction(folder, fit, done, mode, test_sha, code):
    meta = read(folder / "predict.json")
    env = read(folder / "environment.json")
    arm, seed = done["arm"], done["seed"]
    path = folder / "outcomes.npz"
    expected = dict(job=folder.name, fit=fit, mode=mode, seed=seed, arm=arm,
                    ema_sha=done["ema_sha"], schedule_sha=done["schedule_sha"],
                    test_sha=test_sha, code=code, scorer=SCORER, scoring=sha(HERE / "SCORING.md"))
    for key, value in expected.items():
        check(meta.get(key) == value, f"{folder}: changed {key}")
    check("GH200" in env["gpu"] and env["seed"] == 9197, f"{folder}: wrong device or seed")
    check(sha(path) == meta["outcomes_sha"], f"{folder}: outcomes digest")
    names = ["main"]
    if mode == "full":
        names.append("wide")
        if arm == "plain":
            names.append("serial")
    for name in names:
        n, k, batch, depths, offset = PACKS[name]
        r = meta[name]
        check((r["rows"], r["k"], r["batch"], r["depths"], r["draw"]) ==
              (n, k, batch, depths, DRAWS[seed] + offset), f"{folder}: {name} packing or draw")
        for w in {1, 4, 8, k}:
            if w <= k:
                check(len(bytes.fromhex(r["prefix_sha"][str(w)])) == 32, f"{folder}: prefix digest")
    return meta, read_arrays(path, names), env


def verify_prefix(full, other, mode):
    """The archived hashes cover original grids AND energy bytes, across all depths."""
    w = PROTECTED[mode]
    check(full[0]["main"]["prefix_sha"][str(w)] == other[0]["main"]["prefix_sha"][str(w)],
          f"{mode}: protected prefix digest changed")
    for key in ("energy", "first", *SCORES):
        a, b = [v[1]["main"][key][..., :w] for v in (full, other)]
        check(np.array_equal(a, b), f"{mode}: protected prefix {key} changed")


def load(root):
    train_code, eval_code = sources(root)
    manifest = read(root / "validation.json")
    check(manifest["test"]["rows"] == PACKS["main"][0], "wrong layout population")
    ledger = {}
    for line in (root / "jobs.txt").read_text().splitlines():
        job, _, _, action, *args = line.split()
        check(job.isdecimal() and job not in ledger, f"invalid job {job}")
        ledger[job] = (action, args)
    fits, results, jobs, schedules = {}, {}, {}, {}
    for job, (action, args) in ledger.items():
        folder = root / "jobs" / job
        if action != "fit" or not (folder / "done.json").is_file():  # cancelled dependencies
            continue
        arm, seed, audit = args
        seed = int(seed)
        done, cfg = read(folder / "done.json"), read(folder / "config.json")
        check(arm in ARMS and seed in SEEDS and (arm, seed) not in fits, f"{job}: unexpected fit")
        check(all((r["arm"], r["seed"], r["steps"]) == (arm, seed, 12000) for r in (cfg, done))
              and str(cfg["audit"]) == audit and cfg["code"] == train_code and cfg["release"] == RELEASE
              and cfg["train"] == manifest["train"]["sha256"] and cfg["dev"] == manifest["dev"]["sha256"],
              f"{job}: training lineage")
        check(schedules.setdefault(seed, done["schedule_sha"]) == done["schedule_sha"],
              f"{job}: training schedule mismatch")
        fits[arm, seed] = (job, done)
        jobs[job] = done
    required = {(arm, s) for arm in ARMS for s in SEEDS}
    check(set(fits) == required, "expected six completed fits")
    for job, (action, args) in ledger.items():
        folder = root / "jobs" / job
        if action != "evaluate" or not (folder / "predict.json").is_file():
            continue
        fit, mode = args
        check(fit in jobs, f"{job}: unknown fit")
        done = jobs[fit]
        arm = done["arm"]
        check(mode == "full" or (mode in PROTECTED and arm == "exchange"), f"{job}: wrong mode")
        key = (arm if mode == "full" else mode, done["seed"])
        check(key not in results, f"{job}: duplicate evaluation {key}")
        results[key] = read_prediction(folder, fit, done, mode, manifest["test"]["sha256"], eval_code)
    check(required <= set(results), f"missing full evaluations {sorted(required - set(results))}")
    for mode, seed in results:
        if mode in PROTECTED:
            verify_prefix(results["exchange", seed], results[mode, seed], mode)
    return fits, results


def ratio(a, b):
    return float(a / b) if b else None


def coverage(v):
    """Pool K=8 by raw exposure with a separate denominator for each question."""
    n, root, hit, lanes, distinct, fail_unique, miss, added = map(int, v)
    check(n == hit + miss and 0 <= root <= hit and hit <= lanes <= 8*hit
          and 0 <= added <= hit-root and miss <= fail_unique <= 8*miss and n <= distinct <= 8*n,
          "inconsistent width-eight counts")
    return dict(n=n, root=root, any=hit, lane_hits=lanes, last_four_add=added, all_miss=miss,
                root_rate=ratio(root, n), any_rate=ratio(hit, n), lane_rate=ratio(lanes, 8*n),
                root_misses_rescued=hit-root, root_rescue_rate=ratio(hit-root, n-root),
                first_four_misses=miss+added, last_four_rescue_rate=ratio(added, miss+added),
                other_lane_rate=ratio(lanes-root, 7*n), correct_per_hit=ratio(lanes, hit),
                distinct=ratio(distinct, n), distinct_given_miss=ratio(fail_unique, miss))


def training_counts(v):
    # The ninth field counts distinct exact references, not all correct lanes.
    check(v[2] == v[8], "multiple distinct references in training")
    return coverage(v[:8])


def endpoint_counts(results, arm, metric):
    """Compare concentration of hits on held-out layouts with the training windows."""
    records = [results[arm, s][1]["main"] for s in SEEDS]
    flags = np.concatenate([r[metric][-1] for r in records])
    distinct = (np.concatenate([r["first"][-1] for r in records]) == np.arange(8)).sum(-1)
    hit = flags.any(-1)
    return coverage((len(flags), flags[:, 0].sum(), hit.sum(), flags.sum(), distinct.sum(),
                     distinct[~hit].sum(), (~hit).sum(), (hit & ~flags[:, :4].any(-1)).sum()))


def training(root, fits):
    windows, seeds = {}, {}
    for (arm, seed), (job, done) in fits.items():
        path = root / "jobs" / job / "train.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        steps = np.array([r["step"] for r in rows])
        bins = np.asarray([r["strata"] for r in rows])
        check(steps.tolist() == [1, 10, *range(100, 12001, 100)]
              and bins.shape == (len(rows), 4, 4, 9) and bins.dtype.kind in "iu" and (bins >= 0).all(),
              f"{job}: incomplete training logs")
        exposures = bins[:, :, 0, 0].sum(1).cumsum()
        lanes = (bins[..., 0].sum(2) @ np.array([1, 2, 4, 8])).cumsum()
        check(exposures[-1] == done["layouts"] and np.array_equal(exposures, [r["layouts"] for r in rows])
              and np.array_equal(lanes, 24*steps) and done["descents"] == lanes[-1]*42
              and np.array_equal(bins[..., 2], bins[..., 8]), f"{job}: training counts")
        w = np.stack([bins[(steps > end-3000) & (steps <= end), 3].sum(0)
                      for end in (3000, 6000, 9000, 12000)])
        windows.setdefault(arm, []).append(w)
        seeds[f"{arm}_{seed}"] = dict(job=job, layouts=done["layouts"], seconds=done["seconds"],
                                      descents=done["descents"], last=training_counts(w[-1].sum(0)))
    pooled = {}
    for arm, runs in windows.items():
        q = np.sum(runs, 0)
        pooled[arm] = dict(windows=[training_counts(t) for t in q.sum(1)],
                           last_by_segment=[training_counts(t) for t in q[-1]])
    return dict(unit="Reference exact, K=8, layout-segments pooled by counts. Rates are fractions.",
                windows_end=[3000, 6000, 9000, 12000], by_arm=pooled, by_fit=seeds)


def curve(results, arm, pack, depth, metric):
    """Preserve both fits, using the exact same layout order in each."""
    d = PACKS[pack][3].index(depth)
    rows = [results[arm, seed][1][pack] for seed in SEEDS]
    arrays = [np.concatenate([r[key][d] for r in rows]) for key in ("energy", metric, "first")]
    p = policies(*arrays)
    return {k: {key: value.reshape(len(SEEDS), -1) for key, value in item.items()}
            for k, item in p.items()}


def counts(x):
    return x.sum(1).tolist()


def describe(p):
    """Counts are in seed order. Ratios pool equal-sized arms, never resampled lanes."""
    s, a = p["selected"], p["available"]
    d = dict(selected=counts(s), available=counts(a), overlooked=counts(p["overlooked"]),
             selected_pct=100*float(s.mean()), available_pct=100*float(a.mean()),
             selected_given_available_pct=ratio(100*s.sum(), a.sum()),
             mean_distinct=float(p["unique"].mean()))
    for key in ("added", "rescued", "displaced"):
        if key in p:
            d[key] = counts(p[key])
    return d


def contrast(a, b):
    return {key: paired(a[key], b[key]) for key in ("selected", "available")}


def panel(results, metric, pack="main"):
    endpoints = {arm: curve(results, arm, pack, 168, metric) for arm in ARMS}
    rows = {arm: {str(k): describe(p) for k, p in group.items()} for arm, group in endpoints.items()}
    comparisons = {}
    for a, b in PAIRS:
        comparisons[f"{a}-{b}"] = {str(k): contrast(p, endpoints[b][k])
                                    for k, p in endpoints[a].items()}

    def change(arm, key):
        p = endpoints[arm]
        return p[8][key].astype(int) - p[4][key].astype(int)

    interaction = {key: paired(change("exchange", key), change("private", key))
                   for key in ("selected", "available")}
    summary = dict(by_width=rows, comparisons=comparisons, exchange_minus_private_8_minus_4=interaction)
    if pack == "main":
        summary["pooled_k8"] = {arm: endpoint_counts(results, arm, metric) for arm in ARMS}
        summary["overlooked_exchange_minus_private"] = paired(endpoints["exchange"][8]["overlooked"],
                                                              endpoints["private"][8]["overlooked"])
    return summary


def examples(results):
    """First qualifying zero-based layout per direction per fit, selected by fixed predicates."""
    panels = {a: curve(results, a, "main", 168, "strict") for a in ("exchange", "private")}
    out = {}
    for a, b in (("exchange", "private"), ("private", "exchange")):
        x, y = panels[a], panels[b]
        win = x[8]["selected"] & ~y[8]["selected"]
        events = dict(selected_win=win,
                      new_solution_only=win & x[8]["added"] & ~y[8]["available"],
                      rival_displaced=win & y[8]["displaced"],
                      both_available=win & y[8]["available"])
        for event, mask in events.items():
            items = []
            for j, s in enumerate(SEEDS):
                ii = np.flatnonzero(mask[j])
                if not ii.size:
                    items.append(None)
                    continue
                i = int(ii[0])
                detail = {}
                for arm, p in panels.items():
                    r = results[arm, s][1]["main"]
                    detail[arm] = dict(valid_lanes=np.flatnonzero(r["strict"][-1, i]).tolist(),
                                       winners_4_8=[int(p[k]["winner"][j, i]) for k in (4, 8)])
                items.append(dict(layout=i, **detail))
            common = np.flatnonzero(mask.all(0))
            out[f"{a}_{event}"] = dict(count=counts(mask), first=items, both_fits=len(common),
                                       first_both_fits=int(common[0]) if common.size else None)
    return out


def interventions(results):
    missing = {mode: [s for s in SEEDS if (mode, s) not in results] for mode in PROTECTED}
    complete = {}
    for mode, w in PROTECTED.items():
        if missing[mode]:
            continue
        grouped = {}
        for metric in SCORES:
            a = curve(results, "exchange", "main", 168, metric)
            b = curve(results, mode, "main", 168, metric)
            # K=8 added is defined relative to that policy's own K=4. Only
            # crossing keeps all four donors identical. Never filter to misses.
            grouped[metric] = dict(intervened=describe(b[8]), full_minus_intervened=contrast(a[8], b[8]),
                                   full_four_misses=counts(~a[4]["available"]),
                                   intervened_four_misses=counts(~b[4]["available"]),
                                   last_four_additions=paired(a[8]["added"], b[8]["added"]))
        complete[mode] = dict(identical_prefix=w, scores=grouped)
    return dict(missing=missing, paired=complete)


def fixed_work(results, pack):
    """Main and wide are independent draws. Serial uses only the wide layout subset."""
    out = {}
    for budget, shapes in ((336, [(2, 168), (4, 84), (8, 42)]), (672, [(4, 168), (8, 84)])):
        serial = None
        if pack == "wide":
            serial = curve(results, "plain", "serial", budget, "strict")[1]
        rows = {}
        for arm in ARMS:
            baseline = None
            for k, depth in shapes:
                p = curve(results, arm, pack, depth, "strict")[k]
                row = describe(p)
                row.update(energy_reads=k, memory_lane_reads=0 if arm == "plain" else k*(depth//6-1))
                if baseline is None:
                    baseline = p
                else:
                    row["vs_narrowest"] = contrast(p, baseline)
                if serial is not None:
                    row["vs_plain_serial"] = contrast(p, serial)
                rows[f"{arm}_{k}x{depth}"] = row
        out[str(budget)] = rows
    return out


def timing(times, n):
    t = np.asarray(times, dtype=float)
    check(t.ndim == 2 and t.shape[1] == 2 and np.isfinite(t).all() and (t > 0).all(),
          "invalid solver/energy times")
    ms = t.sum(0)*1000/n
    return dict(core_ms=float(ms[0]), read_ms=float(ms[1]), total_ms=float(ms.sum()),
                layouts_per_second=float(1000/ms.sum()))


def costs(root, results):
    jobs = {}
    devices = set()
    for (arm, seed), (meta, _, env) in results.items():
        devices.add(env["gpu"])
        info = {k: meta[k] for k in ("job", "fit", "ema_sha", "outcomes_sha")}
        for name, (n, k, batch, depths, _) in PACKS.items():
            if name not in meta:
                continue
            p = meta[name]
            check(len(p["latency_s"]) == len(depths), f"{name}: timing depths")
            info[name] = dict(packed_width=k, batch=batch, peak_bytes=p["peak_bytes"],
                              at_depth={str(d): timing([t], n) for d,t in zip(depths, p["latency_s"])})
        if meta["mode"] == "full":
            standalone = {}
            for k in ("1", "2", "4", "8", "16", "32"):
                v = meta["standalone"][k]
                ts = v["measurements_s"]
                check(v["batch"] == 4 and len(ts) == 12, f"{arm}: standalone timing")
                standalone[k] = dict(**timing(ts, 4*len(ts)), peak_bytes=v["peak_bytes"])
            info["standalone_batch4"] = standalone
        jobs[f"{arm}_{seed}"] = info
    result = dict(devices=sorted(devices), jobs=jobs,
                  unit="ms per layout. Packed core includes earlier descents but excludes intermediate reads. "
                       "Standalone timings use 12 development batches of four at depth 168.")
    path = root / "allocation.psv"
    if path.is_file():
        entries = {}
        for line in path.read_text().splitlines():
            jid, state, _, sec, *_ = line.split("|")
            check(jid not in entries, f"duplicate accounting record {jid}")
            if state.startswith(("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT")):
                entries[jid] = int(sec)
        result["terminal_ledger"] = dict(jobs=len(entries), allocated_seconds=sum(entries.values()),
                                         unrecorded_evaluations=sorted(
                                             v["job"] for v in jobs.values() if v["job"] not in entries))
    return result


def report(root=EVIDENCE):
    root = Path(root)
    fits, results = load(root)
    main = {metric: panel(results, metric) for metric in SCORES}
    primary = main["strict"]["comparisons"]["exchange-private"]["8"]["selected"]
    ordinary = main["strict"]["comparisons"]["exchange-plain"]["8"]["selected"]
    return dict(
        seeds=SEEDS, main_layouts=PACKS["main"][0], wide_layouts=PACKS["wide"][0],
        test_sha=results["plain", SEEDS[0]][0]["test_sha"],
        notes=[
            "Count vectors follow seed order. Layout and lane indices start at zero.",
            "Pooled K=8 rates are fractions across layout-fit observations. Rates conditional on misses may compare different subsets.",
            "Strict adds cell preservation to official shortest. Exact follows the reference tie rule.",
            "Selected is first minimum energy. Available is any hit. Added, rescued and displaced refer to half width.",
            "20,000 paired layout resamples, seed 27611, conditional on fitted seeds. Null bounds mean no variation.",
            "Interaction gains and losses count signs of changes, which can have magnitude two.",
            "Main and wide are separate draws. Serial and wide use the same layouts with separate random streams.",
            "Equal-work comparisons match descent counts only. Earlier packed reads are descriptive.",
        ],
        primary=dict(endpoint="Exchange minus private, selected strict at 8 x 168", **primary,
                     positive_lower_and_both_seeds=bool(primary["low_pp"] is not None and primary["low_pp"] > 0
                                                       and min(primary["by_fit_pp"]) > 0),
                     vs_plain_pp=ordinary["change_pp"]),
        main=main, interventions=interventions(results), examples_strict=examples(results),
        wide={metric: panel(results, metric, "wide") for metric in SCORES},
        plain_serial={str(d): {m: describe(curve(results, "plain", "serial", d, m)[1]) for m in SCORES}
                      for d in PACKS["serial"][3]},
        matched_descents_strict={p: fixed_work(results, p) for p in ("main", "wide")},
        training_k8=training(root, fits), costs=costs(root, results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = report(EVIDENCE)
    args.out.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n")
    print(json.dumps({"primary": data["primary"], "missing": data["interventions"]["missing"]}, indent=2))


if __name__ == "__main__":
    main()
