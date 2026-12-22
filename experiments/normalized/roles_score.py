"""Offline C7 comparison on the same 1,000 Maze-Hard layouts as A3.

The caller verifies prediction seals, file order, reader choices, common
draws and byte identity of the protected four grids before passing outcomes.
Boolean flags alone can check only equality of the protected outcome classes.
"""
import numpy as np


SEEDS = (17, 53, 107)
POLICIES = ("base", "targeted", "shuffled", "ordinary")
COMPARATORS = ("ordinary", "shuffled", "base")
METRICS = ("exact", "strict", "shortest")
N, DRAWS, RNG = 1000, 50000, 2145307


def _keys(d, names):
    if not isinstance(d, dict) or set(d) != set(names):
        raise ValueError(f"expected exactly {names}")


def _outcomes(flags):
    _keys(flags, POLICIES)
    shape = (len(SEEDS), N, 8)
    result = {}
    for name in POLICIES:
        f = flags[name]
        _keys(f, (*METRICS, "choice"))
        choice = f["choice"]
        if (not isinstance(choice, np.ndarray) or np.ma.isMaskedArray(choice)
                or choice.shape != shape[:2] or choice.dtype.kind not in "iu"
                or choice.min() < 0 or choice.max() >= shape[-1]):
            raise ValueError("expected one integer choice from 0 to 7 for each anchor and layout")
        result[name] = {}
        for metric in METRICS:
            x = f[metric]
            if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
                    or x.shape != shape or x.dtype != np.bool_):
                raise ValueError("expected boolean candidate flags [3,1000,8]")
            if not np.array_equal(x[..., :4], flags["base"][metric][..., :4]):
                raise ValueError("outcomes of protected four candidates changed")
            returned = np.take_along_axis(x, choice[..., None], axis=2)[..., 0]
            result[name][metric] = dict(
                returned=returned, available=x.any(-1), protected=x[..., :4].any(-1),
                second=x[..., 4:].any(-1), second_slots=x[..., 4:])
        if (f["exact"] & ~f["strict"]).any() or (f["strict"] & ~f["shortest"]).any():
            raise ValueError("exact must imply strict and strict must imply shortest")
    return result


def _rate(success, eligible=None):
    if eligible is None:
        eligible = np.ones_like(success)
    axes = tuple(range(1, success.ndim))
    n = eligible.sum(axis=axes)
    hits = (eligible & success).sum(axis=axes)
    def pct(a, b):
        return 100*int(a)/int(b) if b else None
    return dict(correct=int(hits.sum()), n=int(n.sum()), percent=pct(hits.sum(), n.sum()),
                counts_by_seed=hits.tolist(), n_by_seed=n.tolist(),
                by_seed=[pct(a, b) for a,b in zip(hits, n)])


def _summary(returned, available, protected, second, second_slots):
    missed = available & ~returned
    return dict(returned=_rate(returned), available=_rate(available),
                protected=_rate(protected), second=_rate(second), second_slots=_rate(second_slots),
                conditional_available=_rate(second, ~protected),
                conditional_returned=_rate(returned, ~protected),
                reader_misses=int(missed.sum()), reader_misses_by_seed=missed.sum(1).tolist(),
                overlooked_rescues=int((missed & ~protected).sum()),
                lost_protected=int((protected & ~returned).sum()))


def _bootstrap(d):
    """Same 50k multinomial bootstrap as A3, also usable in a flat offline stage.

    Each layout contributes its paired signed sum across the three anchors.
    Counting draws in the seven possible bins is equivalent in distribution to
    drawing N whole layouts with replacement and retaining all three fits.
    """
    s = d.sum(0)
    if np.ptp(s) == 0:
        return None
    k = len(SEEDS)
    counts = np.bincount(s+k, minlength=2*k+1)
    draws = np.random.default_rng(RNG).multinomial(N, counts/N, size=DRAWS)
    return np.quantile((draws @ np.arange(-k,k+1))*(100./d.size), [.025, .975]).tolist()


def _contrast(tested, baseline):
    d = tested.astype(np.int8) - baseline
    return dict(gains=int((d>0).sum()), losses=int((d<0).sum()), net=int(d.sum()),
                gains_by_seed=(d>0).sum(1).tolist(), losses_by_seed=(d<0).sum(1).tolist(),
                change_pp=100*int(d.sum())/d.size, by_seed_pp=(100*d.sum(1)/N).tolist(),
                paired_ci95_pp=_bootstrap(d))


def _compare(tested, baseline):
    ret = _contrast(tested["returned"], baseline["returned"])
    # Disentangle reader choice from availability. A gain in a panel which
    # already had a solution need not mean that a missing solution was created.
    ret.update(gains_from_unavailable=int((tested["returned"] & ~baseline["available"]).sum()),
               losses_to_unavailable=int((baseline["returned"] & ~tested["available"]).sum()))
    avail = _contrast(tested["available"], baseline["available"])
    n = int((~tested["protected"]).sum())
    # All availability discordances must be among shared protected misses.
    avail.update(conditional_n=n, conditional_change_pp=100*avail["net"]/n if n else None)
    return dict(returned=ret, available=avail)


def _timing(timing):
    if timing is None:
        return None
    _keys(timing, POLICIES)
    result = {}
    for name, values in timing.items():
        t = np.asarray(values)
        if (np.ma.isMaskedArray(values) or t.shape != (len(SEEDS),) or t.dtype.kind not in "iuf"
                or not np.isfinite(t).all() or t.min() <= 0):
            raise ValueError("expected three positive finite ms/maze values per policy")
        result[name] = dict(ms_per_maze=float(t.mean()), by_seed=t.tolist())
    return result


def aggregate(flags, timing=None):
    """Summarize one deployed specialist fit per trained policy.

    flags[policy][metric] is boolean [3,1000,8] with protected slots first.
    flags[policy]["choice"] is an integer array [3,1000] of returned indices.
    Use solver order SEEDS and original file order throughout. Optional
    timing[policy] lists full deployment milliseconds per maze for each seed.
    """
    elapsed = _timing(timing)
    data = _outcomes(flags)
    policies = {name: {metric: _summary(**row) for metric,row in outcomes.items()}
                for name,outcomes in data.items()}
    comparisons = {}
    for name in COMPARATORS:
        metrics = {m: _compare(data["targeted"][m], data[name][m]) for m in METRICS}
        primary = metrics["exact"]["returned"]
        ci = primary["paired_ci95_pp"]
        comparisons[name] = dict(metrics=metrics, passes=bool(
            min(primary["by_seed_pp"]) > 0 and ci is not None and ci[0] > 0))
    return dict(task="Maze-Hard", stage="C7", seeds=list(SEEDS), layouts=N,
                starts=8, depth=42, total_steps=336, protected_slots=4,
                tested="targeted", primary="returned exact", policies=policies,
                comparisons=comparisons, passes=all(c["passes"] for c in comparisons.values()),
                timing=elapsed, draws=DRAWS, rng=RNG,
                notes=[
                    "Each difference is targeted minus the named comparator, in percentage points.",
                    "Each comparator must show strictly positive returned exact differences for every "
                    "anchor and a positive lower bound of the paired two-sided 95% percentile interval.",
                    "The 1,000 resampling units keep all three anchors together. A null interval "
                    "means every paired layout sum was identical. These are fixed models on a "
                    "previously examined benchmark, with one shared correction per trained policy.",
                    "Exact matches the reference grid. Strict requires a shortest route with all "
                    "other cells intact. Shortest allows other changes.",
                    "Conditional rates restrict to misses by slots 1–4 at that metric. Second is "
                    "any success among slots 5–8. Second_slots counts each of those four separately.",
                    "Reader misses count available answers left unreturned. Overlooked rescues "
                    "occur when the first four missed. Lost protected counts the remaining misses."])
