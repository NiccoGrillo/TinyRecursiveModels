"""Pure NumPy aggregation of the locked A3 selector benchmark.

The caller verifies candidate-bank identity, file order, choices and seals.
Each input vector contains 1,000 Boolean outcomes in canonical layout order.
The 'available' vector marks any correct proposal among all 24 at that metric,
including proposals that none of the five selectors returned.
"""
import numpy as np

from . import paired, transitions


N = 1000
SEEDS = paired.SEEDS
METHODS = ("full", "local", "scalar", "energy", "vote")
METRICS = ("exact", "shortest", "strict")
ARMS = (*METHODS, "available")


def _check_keys(values, required, context):
    if not isinstance(values, dict) or set(values) != set(required):
        raise ValueError(f"{context} requires exactly {required}")


def _outcomes(results):
    _check_keys(results, SEEDS, "solver seeds")
    data = {a: {k: [] for k in METRICS} for a in ARMS}
    for seed in SEEDS:
        _check_keys(results[seed], ARMS, f"seed {seed} methods")
        for arm in ARMS:
            row = results[seed][arm]
            _check_keys(row, METRICS, f"seed {seed} {arm} metrics")
            for k, values in row.items():
                v = np.asarray(values)
                if v.dtype != np.bool_ or v.shape != (N,) or np.ma.isMaskedArray(values):
                    raise ValueError(f"seed {seed} {arm} {k} requires {N} boolean outcomes")
                data[arm][k].append(v)
    flags = {a: {k: np.stack(v) for k, v in row.items()} for a, row in data.items()}
    for a, row in flags.items():
        if (row["exact"] & ~row["strict"]).any() or (row["strict"] & ~row["shortest"]).any():
            raise ValueError(f"impossible metric nesting for {a}")
        for k, v in row.items():
            if (v & ~flags["available"][k]).any():
                raise ValueError(f"{a} selected an unavailable {k} answer")
    return flags


def _rate(outcome, available):
    counts = outcome.sum(1)
    missed = (available & ~outcome).sum(1)
    return dict(correct=int(counts.sum()), counts_by_seed=counts.tolist(),
                percent=100*float(outcome.mean()), by_seed=(100*counts/N).tolist(),
                sample_sd=float(counts.std(ddof=1)*100/N),
                overlooked=int(missed.sum()), overlooked_by_seed=missed.tolist(),
                oracle_regret_pp=100*int(missed.sum())/outcome.size,
                oracle_regret_by_seed_pp=(100*missed/N).tolist())


def _contrast(tested, baseline):
    d = tested.astype(np.int8) - baseline
    counts = d.sum(1)
    return dict(gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                gains_by_seed=(d > 0).sum(1).tolist(), losses_by_seed=(d < 0).sum(1).tolist(),
                change_pp=100*int(counts.sum())/d.size, by_seed_pp=(100*counts/N).tolist(),
                sample_sd_pp=float(counts.std(ddof=1)*100/N),
                paired_ci95_pp=paired.bootstrap(d))


def _switches(tested, baseline):
    """Rows are the rival's outcome class, columns the full reader's class."""
    def grade(arm):
        return transitions.table(arm["exact"], arm["strict"])
    result = transitions.paired(grade(baseline), grade(tested))
    matrix = result["matrix"]
    # Both-reference pairs have identical grids. Both-other pairs need actual
    # grid identities to tell whether the two chosen routes differ.
    result.update(order=list(transitions.ORDER),
                  alternate_to_reference=matrix[1][2], reference_to_alternate=matrix[2][1],
                  known_valid_path_changes=matrix[1][2] + matrix[2][1],
                  both_alternate_unresolved=matrix[1][1])
    return result


def _rows(metrics):
    """A2-compatible rates. Timing must come from the separate execution receipt."""
    rows = []
    for a in METHODS:
        rates = {k: metrics[k]["rates"][a] for k in METRICS}
        fits = [dict(seed=s, n=N, counts={k:r["counts_by_seed"][i] for k,r in rates.items()},
                     **{k:r["by_seed"][i] for k,r in rates.items()}) for i,s in enumerate(SEEDS)]
        rows.append(dict(id=a, n=N, starts=8, depth=168, total_steps=1344, candidates=24,
                         by_seed=fits, mean={k:r["percent"] for k,r in rates.items()},
                         sample_sd={k:r["sample_sd"] for k,r in rates.items()}))
    return rows


def report(results):
    """Return a JSON-ready A3 report. Only full minus local exact is confirmatory."""
    flags = _outcomes(results)
    full = flags["full"]
    comparisons = {}
    for name in METHODS[1:]:
        rival = flags[name]
        comparisons[f"full-{name}"] = dict(
            tested="full", baseline=name, switches=_switches(full, rival),
            metrics={k:_contrast(full[k], rival[k]) for k in METRICS})

    primary = comparisons["full-local"]
    metrics = {}
    for k in METRICS:
        have = flags["available"][k]
        by_seed = have.sum(1)
        metrics[k] = dict(
            decisions=int(have.size), available=int(have.sum()), absent=int((~have).sum()),
            available_by_seed=by_seed.tolist(), available_pct=100*float(have.mean()),
            available_by_seed_pct=(100*by_seed/N).tolist(),
            available_sample_sd=float(by_seed.std(ddof=1)*100/N),
            rates={a:_rate(flags[a][k], have) for a in METHODS},
            **primary["metrics"][k])
    exact = metrics["exact"]
    ci = exact["paired_ci95_pp"]
    positive = min(exact["by_seed_pp"]) > 0
    lower = ci is not None and ci[0] > 0
    return dict(task="Maze-Hard", stage="A3", seeds=list(SEEDS), layouts=N,
                ids=list(METHODS), rows=_rows(metrics), readings=[42,84,168],
                unit="one layout retaining all three paired fits",
                units="Accuracy is in percent. Differences, regret and sample SD are in percentage points.",
                draws=paired.DRAWS, rng=paired.RNG, interval="two-sided 95% paired percentile",
                tested="full", baseline="local", primary="exact",
                metrics=metrics, switches=primary["switches"], comparisons=comparisons,
                gate=dict(positive_every_fit=positive, positive_lower_bound=lower),
                passes=bool(positive and lower),
                notes=[
                    "The gate uses only full minus local exact. All other contrasts are descriptive.",
                    "Intervals condition on the three fits. A null interval indicates constant paired layout differences.",
                    "Exact requires the supplied grid. Strict requires a shortest route preserving all other cells.",
                    "Availability is computed separately for each metric over the same bank of 24 proposals.",
                    "Switch matrices use baseline rows and full-reader columns in the listed class order.",
                    "Two non-reference valid choices may be the same path. Outcome flags cannot distinguish them.",
                    "This previously examined public benchmark cannot establish generalization to fresh layouts."])
