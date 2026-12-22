"""Frozen ranking interventions on identical eight-candidate panels.

The caller supplies unmodified grades and already selected slot indices, checks
layout order and stores the replay separately from the primary evaluation.
"""
import numpy as np

if __package__:
    from . import c9_stats as stats
else:
    import c9_stats as stats


READERS = ("raw", "constant", "aligned")
CLASSES = ("exact", "alternative_valid", "damaged_shortest", "not_shortest")


def _check(flags, picks, panels, keys):
    if not isinstance(panels, str) or not panels.strip():
        raise ValueError("specify the schedule being replayed")
    if (not isinstance(keys, tuple) or keys not in ((17,), stats.SEEDS)
            or any(type(seed) is not int for seed in keys)):
        raise ValueError("expected seed 17 or the three C9 seeds in order")
    if (not isinstance(flags, np.ndarray) or np.ma.isMaskedArray(flags)
            or flags.dtype != np.bool_ or flags.ndim != 6 or flags.shape[1] not in (1, 2)
            or flags.shape != (len(keys), flags.shape[1], stats.REPEATS, stats.N, 8, 3)):
        raise ValueError("expected boolean slot grades [seed, order, draw, maze, 8, 3]")
    if (flags[..., :-1] & ~flags[..., 1:]).any():
        raise ValueError("slot grades violate exact <= strict <= shortest")
    if (not isinstance(picks, np.ndarray) or np.ma.isMaskedArray(picks)
            or picks.dtype.kind not in "iu" or picks.shape != flags.shape[:-2] + (3,)
            or picks.min() < 0 or picks.max() >= 8):
        raise ValueError("expected three integer slot indices in 0..7 per decision")


def _rates(outcomes, available):
    hits = outcomes.sum(axis=(0, 1, 2, 3))
    n = outcomes[..., 0].size
    result = dict(n=n, correct=dict(zip(stats.METRICS, hits.tolist())),
                  percent=dict(zip(stats.METRICS, (100*hits/n).round(6).tolist())))
    if available is None:
        return result

    # Split each metric's errors into absence and mutually exclusive selection
    # errors. A strict alternative is a reference miss but a valid solution.
    exact, strict, shortest = (outcomes[..., j] for j in range(3))
    errors = {}
    for j, metric in enumerate(stats.METRICS[:2]):
        exists = available[..., j]
        counts = dict(absent=int((~exists).sum()),
                      damaged_shortest=int((exists & shortest & ~strict).sum()),
                      not_shortest=int((exists & ~shortest).sum()))
        if metric == "exact":
            counts["alternative_valid"] = int((exists & strict & ~exact).sum())
        if sum(counts.values()) != n - hits[j]:
            raise ValueError("error decomposition does not reconcile")
        errors[metric] = counts
    missed = (available & ~outcomes).sum(axis=(0, 1, 2, 3))
    result.update(errors=errors, reader_misses=missed.tolist(),
                  reader_regret_pp=(100*missed/n).round(6).tolist())
    return result


def _contrast(after, raw, cache):
    # The number of false flags labels each outcome 0..3 in CLASSES order.
    old, new = (3 - x.sum(axis=-1, dtype=np.int64) for x in (raw, after))
    table = np.bincount((4*old + new).ravel(), minlength=16).reshape(4, 4)
    result = dict(n=old.size, transitions=table.tolist())
    for i, metric in enumerate(stats.METRICS):
        d = after[..., i].astype(np.int8) - raw[..., i]
        sums = d.sum(axis=(0, 1, 2))
        result[metric] = dict(
            gains=int((d > 0).sum()), losses=int((d < 0).sum()),
            layouts_improved=int((sums > 0).sum()), layouts_worsened=int((sums < 0).sum()),
            change_pp=round(100*int(sums.sum())/d.size, 6),
            by_anchor_pp=(100*d.mean(axis=(1, 2, 3))).round(6).tolist(),
            by_draw_pp=(100*d.mean(axis=(0, 1, 3))).round(6).tolist(),
            paired_ci95_pp=stats._interval(sums, d.size//stats.N, cache))
    return result


def report(flags, picks, panels, keys):
    """Report each diagnostic against raw using the same evidence for all three.

    flags [seed, order, draw, layout, slot, metric] in exact, strict, shortest
    order. picks [seed, order, draw, layout, reader] in raw, constant 600,
    group-mean aligned order. A slot change need not imply a grid change.
    """
    _check(flags, picks, panels, keys)
    selected = np.take_along_axis(flags, picks[..., None].astype(np.intp), axis=-2)
    available = flags.any(axis=-2)
    rates = {name: _rates(selected[..., i, :], available) for i, name in enumerate(READERS)}
    rates["available"] = _rates(available, None)
    cache = {}
    contrasts = {name+"_vs_raw": _contrast(selected[..., i, :], selected[..., 0, :], cache)
                 for i, name in enumerate(READERS) if i}
    return dict(panels=panels, seeds=list(keys), orders=flags.shape[1],
                layouts=stats.N, draws_per_anchor=stats.REPEATS, n=rates["raw"]["n"],
                metrics=list(stats.METRICS), readers=list(READERS), classes=list(CLASSES),
                bootstrap=dict(draws=stats.DRAWS, rng=stats.RNG, unit="whole layout", level=.95),
                rates=rates, contrasts=contrasts,
                notes=[
                    "Transitions count decisions by raw class (rows) and replay class (columns).",
                    "Absent means no candidate passed that metric. Other error counts require "
                    "a passing candidate. Damaged shortest passes only the published route check.",
                    "Reader misses and regret follow metric order. Intervals condition on the "
                    "fits. Constant differences across layouts have no interval."])
