"""C5 paired summaries for one seed and one sampling stratum. NumPy only.

The unit of resampling is a distinct maze. Each of D columns shares all
randomness across methods, including the seven protected attempts except
for all_adapted. Distinct columns need not have the same protected outcomes.
Use separate calls for natural and enriched samples. No labels enter a model.
"""
import numpy as np


REQUIRED = {"full", "private", "release", "retry", "standard"}
OTHER_BANK = "all_adapted"
SEED, REPS = 521907, 50_000


def _validate(protected, results):
    def boolean(a):
        return isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a) and a.dtype == bool

    if not boolean(protected) or protected.ndim != 2 or not protected.size:
        raise ValueError("protected must be a nonempty boolean [layout, draw] array")
    if (not isinstance(results, dict) or not REQUIRED <= results.keys()
            or not all(isinstance(k, str) and k for k in results)):
        raise ValueError("require methods " + ", ".join(sorted(REQUIRED)))
    for arm, x in results.items():
        if not boolean(x) or x.shape != (*protected.shape, 4):
            raise ValueError(f"{arm} requires aligned boolean [layout, draw, 4] results")
        returned, available, worker, exact = np.moveaxis(x, -1, 0)
        if ((exact & ~returned) | (returned & ~available)).any():
            raise ValueError(f"{arm} requires exact implies returned implies available")
        if arm != OTHER_BANK and not np.array_equal(available, protected | worker):
            raise ValueError(f"{arm} availability disagrees with the seven protected slots and worker")


def _rate(value, mask):
    hits = value & mask
    n = int(mask.sum())
    return dict(n=n, hits=int(hits.sum()), pct=100 * int(hits.sum()) / n if n else None,
                n_by_draw=mask.sum(0).tolist(), hits_by_draw=hits.sum(0).tolist())


def _interval(net, eligible):
    """Whole-layout percentile bootstrap of sum(net)/sum(eligible).

    Sample counts of distinct (signed difference, eligible count) pairs.
    This is exactly resampling layouts, including those with no opportunity.
    Ineligible draws are absent from both numerator and denominator.
    """
    keep = eligible > 0
    if not keep.any():
        return dict(ci95_pp=None, interval_status="no_eligible_panels", valid_resamples=0)
    if np.all(net * eligible.sum() == eligible * net.sum()):
        return dict(ci95_pp=None, interval_status="constant_layout_ratio", valid_resamples=0)
    pairs, freq = np.unique(np.column_stack((net, eligible)), axis=0, return_counts=True)
    draws = np.random.default_rng(SEED).multinomial(len(net), freq / len(net), size=REPS)
    gains, totals = (draws @ pairs).T
    ok = totals > 0
    bounds = np.quantile(100 * gains[ok] / totals[ok], [.025, .975]).tolist()
    return dict(ci95_pp=bounds, interval_status="estimated", valid_resamples=int(ok.sum()))


def _counts(diff, n):
    gains, losses = int((diff > 0).sum()), int((diff < 0).sum())
    return dict(n=n, gains=gains, losses=losses, discordant=gains+losses, ties=n-gains-losses,
                net=gains-losses, change_pp=100 * (gains-losses) / n if n else None)


def _contrast(left, right, mask):
    diff = (left.astype(np.int8) - right) * mask
    eligible, net = mask.sum(1), diff.sum(1)
    by_draw = [_counts(d, int(n)) for d, n in zip(diff.T, mask.sum(0))]
    consistent = all(r["net"] > 0 for r in by_draw) if all(r["n"] for r in by_draw) else None
    return dict(**_counts(diff, int(eligible.sum())), by_draw=by_draw,
                positive_each_draw=consistent, eligible_layouts=int((eligible > 0).sum()),
                layouts_any_difference=int(diff.any(1).sum()),
                layout_gains=int((net > 0).sum()), layout_losses=int((net < 0).sum()),
                layout_ties=int(((net == 0) & (eligible > 0)).sum()),
                layouts_both_gains_and_losses=int(((diff > 0).any(1) & (diff < 0).any(1)).sum()),
                **_interval(net, eligible))


def _metrics(x, protected, shared):
    r, a, w, e = np.moveaxis(x, -1, 0)
    all_panels = np.ones_like(protected)
    metrics = {k: (v, all_panels) for k, v in (
        ("returned", r), ("available", a), ("exact", e), ("reader_miss", a & ~r))}
    if shared:
        failed = ~protected
        metrics.update(worker=(w, all_panels), conditional_worker=(w, failed),
                       conditional_returned=(r, failed), protected_harm=(protected & ~r, all_panels))
        # A success on an already covered draw cannot count as a repeat rescue.
        if protected.shape[1] > 1:
            repeated = failed.sum(1, keepdims=True) >= 2
            for name, value in (("worker", w), ("returned", r)):
                hits = (failed & value).sum(1, keepdims=True) >= 2
                metrics["repeated_" + name] = (hits, repeated)
    return metrics


def summarize(protected, results):
    """Return a JSON-ready report. Each row represents one independent layout.

    protected[N,D] is true when any of seven shared candidates is valid.
    results[method][N,D,4] contains boolean flags in the order strict return,
    strict availability, eighth worker valid, exact reference return.
    Methods must include full, private, retry, release and standard.

    methods[arm][metric] reports n, hits, pct and draw counts.
    contrasts[arm][metric] reports full minus arm in percentage points,
    paired gains/losses and layout counts, draw counts and ci95_pp.
    Repeated metrics collapse draws within each layout into one event.
    all_adapted has a different bank and only receives panel metrics.
    """
    _validate(protected, results)
    failed = ~protected
    methods, contrasts = {}, {}
    full = _metrics(results["full"], protected, True)
    states = {k: x[..., 0].astype(np.int8) + x[..., 1] for k, x in results.items()}
    for arm in sorted(results):
        metrics = _metrics(results[arm], protected, arm != OTHER_BANK)
        methods[arm] = {k: _rate(v, mask) for k, (v, mask) in metrics.items()}
        if arm == "full":
            continue
        contrasts[arm] = {k: _contrast(full[k][0], v, mask) for k, (v, mask) in metrics.items()}
        # Separate missing candidates from available answers the reader missed.
        index = 3 * states[arm] + states["full"]
        contrasts[arm]["panel_transitions"] = np.bincount(index.ravel(), minlength=9).reshape(3, 3).tolist()
    return dict(
        layouts=len(protected), draws=protected.shape[1], methods=methods, contrasts=contrasts,
        opportunity=dict(**_rate(failed, np.ones_like(failed)),
                         layouts_with_failure=int(failed.any(1).sum()),
                         layouts_with_repeated_failure=int((failed.sum(1) >= 2).sum())),
        interpretation=dict(
            primary="conditional_worker measures eighth-slot validity when all seven protected attempts fail. "
                    "conditional_returned measures strict returns on those same panels.",
            counts="Unconditional counts use all layout-draw panels. Repeated metrics count layouts with "
                   "at least two rescues among layouts with at least two opportunities.",
            harms="reader_miss counts an available but unreturned valid grid. protected_harm counts an "
                  "incorrect return despite a valid protected candidate. Both use all panels.",
            direction="Full minus comparator in percentage points. For harm metrics a positive change is worse.",
            panel_transitions="Rows comparator, columns full. Order is unavailable, available but missed, correct.",
            all_adapted="Different protected candidates. Only unconditional panel outcomes are comparable.",
            interval=f"Paired percentile bootstrap, {REPS} whole-layout draws with replacement, seed {SEED}. "
                     "Recompute the ratio of totals in each resample, omitting zero denominators. "
                     "No interval for an empty or constant effect. Sparse intervals are unstable. "
                     "Conditional on the fit and sample stratum, without multiplicity adjustment."))
