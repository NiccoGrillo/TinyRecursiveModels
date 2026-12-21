"""Exploratory C4 comparison on one stratum and one fit. NumPy only.

Each row must be a distinct layout. Keep the four protected attempts,
four recipient prefixes and lane order fixed across methods and draws.
Share suffix noise across methods only, independently redrawing it for
the second continuation. Call separately for failed and mixed panels.
"""
import numpy as np


REQUIRED = {"router", "private", "off", "scrambled", "uniform", "single"}
REPS, SEED = 50_000, 421907


def _validate(returned, available, worker):
    maps = returned, available, worker
    if (not all(isinstance(d, dict) for d in maps) or not REQUIRED <= returned.keys()
            or not returned.keys() == available.keys() == worker.keys()
            or not all(isinstance(k, str) and k for k in returned)):
        raise ValueError("need matching method names including " + ", ".join(sorted(REQUIRED)))
    base = returned["router"]
    if not isinstance(base, np.ndarray) or base.ndim != 2 or not len(base):
        raise ValueError("expected at least one aligned layout")
    n = len(base)
    failed, solved = np.zeros((2, n), dtype=bool)
    for arm in sorted(returned):
        r, a, w = (d[arm] for d in maps)
        for arr, shape in ((r, (n, 2)), (a, (n, 2)), (w, (n, 2, 4))):
            if (not isinstance(arr, np.ndarray) or np.ma.isMaskedArray(arr)
                    or arr.dtype != bool or arr.shape != shape):
                raise ValueError(f"{arm} requires boolean outcomes of shape {shape}")
        if ((r | w.any(-1)) & ~a).any():
            raise ValueError(f"{arm} reports success without availability")
        # Donor validity is unobserved when every panel has a good worker.
        failed |= (~a).any(1)
        solved |= (a & ~w.any(-1)).any(1)
    if (failed & solved).any():
        raise ValueError("inconsistent protected outcomes across methods or draws")
    return failed, solved


def _rate(x):
    return dict(n=x.size, hits=int(x.sum()), pct=100 * float(x.mean()),
                hits_by_draw=x.reshape(len(x), 2, -1).sum((0, 2)).tolist())


def _counts(diff):
    gains, losses = int((diff > 0).sum()), int((diff < 0).sum())
    return dict(n=diff.size, gains=gains, losses=losses, ties=diff.size-gains-losses,
                net=gains-losses, change_pp=100 * (gains-losses) / diff.size)


def _interval(net, denominator):
    """Bootstrap entire layout differences via their empirical histogram."""
    values, freq = np.unique(net, return_counts=True)
    if len(values) < 2:
        return None
    counts = np.random.default_rng(SEED).multinomial(len(net), freq / len(net), size=REPS)
    return np.quantile((counts @ values) * (100 / denominator), [.025, .975]).tolist()


def _contrast(router, other):
    diff = router.astype(np.int8) - other
    n = len(diff)
    by_draw = [_counts(diff[:, j]) for j in range(2)]
    totals = diff.reshape(n, 2, -1).sum(2)
    net = totals.sum(1)
    signs = np.sign(totals) + 1
    matrix = np.bincount(3*signs[:, 0]+signs[:, 1], minlength=9).reshape(3, 3)
    discordant = int(diff.reshape(n, -1).any(1).sum())
    # Exact upper limit for zero discordant layouts. This also bounds the
    # absolute mean gain since each layout's signed effect is in [-1, 1].
    upper = 100 * (1 - .05 ** (1 / n)) if discordant == 0 else None
    return dict(**_counts(diff), by_draw=by_draw,
                positive_both_draws=all(x["net"] > 0 for x in by_draw),
                layout_gains=int((net > 0).sum()), layout_losses=int((net < 0).sum()),
                layout_ties=int((net == 0).sum()), layouts_any_difference=discordant,
                layouts_offsetting=discordant - int(np.count_nonzero(net)),
                layout_sign_matrix=matrix.tolist(), ci95_pp=_interval(net, diff.size),
                zero_discordance_upper95_pct=upper)


def _opportunity(data):
    """Variation across supplied rules at identical layout, draw and lane."""
    values = np.stack(list(data.values()))
    any_hit, all_hit = values.any(0), values.all(0)
    varies = any_hit & ~all_hit
    by_layout = varies.reshape(len(varies), 2, -1).any(2)
    return dict(all_failed=_rate(~any_hit), all_succeeded=_rate(all_hit),
                policies_differ=_rate(varies), router_missed_other_hit=_rate(any_hit & ~data["router"]),
                layouts_differ_either_draw=int(by_layout.any(1).sum()),
                layouts_differ_both_draws=int(by_layout.all(1).sum()),
                same_positions_differ_both_draws=int((varies[:, 0] & varies[:, 1]).sum()))


def summarize(returned, available, worker, changed=None):
    """Return JSON-ready descriptive results for one fit.

    Panel success and any-valid flags are bool arrays [layouts, 2].
    Individual worker success has shape [layouts, 2, 4]. Use a single
    correctness definition throughout. 'changed' is reserved and unused.
    """
    failed, solved = _validate(returned, available, worker)
    n = len(failed)
    metrics = dict(returned=returned, available=available, worker=worker)
    methods, contrasts = {}, {}
    for arm in sorted(returned):
        r, a, w = returned[arm], available[arm], worker[arm]
        # Holding the other seven answers fixed, one replacement can affect
        # availability only if all three peers and all four donors fail.
        other_three_fail = w.sum(-1, keepdims=True) == w
        methods[arm] = dict(
            **{name: _rate(d[arm]) for name, d in metrics.items()},
            available_missed=_rate(a & ~r),
            worker_hits_histogram=np.bincount(w.sum(-1).ravel(), minlength=5).tolist(),
            other_three_fail=_rate(other_three_fail),
            other_seven_fail_lower=_rate(other_three_fail & failed[:, None, None]),
            other_seven_fail_upper=_rate(other_three_fail & ~solved[:, None, None]))
        if arm == "router":
            continue
        # States distinguish a change in coverage from a reader win or loss.
        rival_state = a.astype(np.int8) + r
        router_state = available["router"].astype(np.int8) + returned["router"]
        counts = np.bincount((3*rival_state + router_state).ravel(), minlength=9)
        contrasts[arm] = {name: _contrast(d["router"], d[arm]) for name, d in metrics.items()}
        contrasts[arm]["panel_transitions"] = counts.reshape(3, 3).tolist()
    return dict(
        layouts=n, draws=2, workers=4, methods=methods, contrasts=contrasts,
        donor_status=dict(known_failed=int(failed.sum()), known_solved=int(solved.sum()),
                          unknown=int((~(failed | solved)).sum())),
        opportunity={name: _opportunity(d) for name, d in metrics.items()},
        interpretation=dict(
            contrast="Router minus named method. Percentage points average draws and workers within layout.",
            counts="Gains and losses count paired panels or paired worker positions. Layout counts use net changes.",
            layout_sign_matrix="Rows draw 1, columns draw 2. Order is loss, tie, gain by layout total.",
            panel_transitions="Rows comparator, columns router. Order is unavailable, available but missed, correct.",
            inference=f"Exploratory one-fit 95% percentile bootstrap over layouts, {REPS} resamples, seed {SEED}. "
                      "Null interval for constant layout deltas. Sparse intervals can be unreliable. "
                      "No adjustment for multiple comparisons, stratum selection or training variability.",
            zero_discordance="If no layout differs, one-sided 95% upper limit on the percentage of layouts "
                             "with any paired difference, assuming independent draws of layouts within stratum.",
            opportunity="Across supplied policies only. Full action-table opportunity requires separate replay.",
            donors="Bounds reflect unobserved donor success. If all donors failed by design use other_three_fail. "
                   "If any donor succeeded, other_seven_fail is zero."))
