"""C11 Maze-Hard. Paired inference on whole layouts across seeds and draws.

The scorer seals all predictions and checks grid identities, draws and layout
order before grading. This module can verify the grades of unchanged slots
but cannot tell two different equally graded grids apart.
"""
import numpy as np

if __package__:
    from . import c10_stats as c10
else:
    import c10_stats as c10


N, REPEATS, RNG = c10.N, c10.REPEATS, c10.RNG
DRAWS, CONDITIONAL_DRAWS = c10.DRAWS, c10.CONDITIONAL_DRAWS
METRICS = c10.METRICS
SEEDS = (17, 53, 107)
NAMES = ("original", "next", "previous", "solo", "solo_team", "peer", "peer_team",
         "swap", "repeat", "half", "uniform")
READERS = ("local", "vote", "energy", "constant")
PRIMARY = "peer_team_vs_original"
EXTRA = (("peer_team", "peer"), ("peer_team", "solo_team"), ("peer_team", "swap"),
         ("peer_team", "repeat"), ("peer_team", "uniform"), ("solo_team", "solo"),
         ("peer", "solo"))
_pct = c10._pct


def _check(flags, picks, names, readers):
    if not isinstance(names, tuple) or names != NAMES:
        raise ValueError("unexpected C11 policy order")
    if not isinstance(readers, tuple) or readers != READERS:
        raise ValueError("unexpected C11 reader order")
    sizes = (len(NAMES), len(SEEDS), REPEATS, N)
    if (not isinstance(flags, np.ndarray) or np.ma.isMaskedArray(flags)
            or flags.dtype != np.bool_ or flags.shape != (*sizes, 8, len(METRICS))):
        raise ValueError("expected bool grades [policy, solver seed, draw, layout, slot, metric]")
    if (not isinstance(picks, np.ndarray) or np.ma.isMaskedArray(picks)
            or picks.dtype != np.uint8 or picks.shape != (*sizes, len(READERS)) or picks.max() >= 8):
        raise ValueError("expected uint8 picks 0..7 [policy, solver seed, draw, layout, reader]")
    if (flags[..., :-1] & ~flags[..., 1:]).any():
        raise ValueError("slot grades violate exact <= strict <= shortest")
    if (flags[..., :4, :] != flags[:1, ..., :4, :]).any():
        raise ValueError("protected first four grades changed")
    half, team = flags[names.index("half")], flags[names.index("peer_team")]
    if (not np.array_equal(half[..., :6, :], flags[0, ..., :6, :])
            or not np.array_equal(half[..., 6:, :], team[..., 6:, :])):
        raise ValueError("half must retain six original and the final two peer_team slots")


def _pool(x):
    """Concatenate layouts across anchors for counts only. Keep the draw axis."""
    return x.swapaxes(0, 1).reshape(REPEATS, -1, *x.shape[3:])


def _rates(flags, chosen, picks):
    f, y, p = map(_pool, (flags, chosen, picks))
    return {name: c10._rates(f[..., m], y, p, READERS, m)
            for m, name in enumerate(METRICS)}


def _sums(x):
    # One row per maze, including all slot changes when comparing individual slots.
    return x.reshape(len(SEEDS), REPEATS, N, -1).sum(axis=(0, 1, 3))


def _mean_ci(sums, per_layout, cache):
    """A multinomial over occupied signed totals equals resampling whole mazes."""
    if cache is None or np.ptp(sums) == 0:
        return None
    values, counts = np.unique(sums, return_counts=True)
    key = ("mean", per_layout, values.tobytes(), counts.tobytes())
    if key not in cache:
        draws = np.random.default_rng(RNG).multinomial(N, counts / N, size=DRAWS)
        cache[key] = c10._bounds((draws @ values) * (100. / (N * per_layout)))
    return cache[key]


def _ratio_ci(x, a, y, b, cache):
    """Bootstrap the two conditional rates jointly, allowing distinct denominators."""
    if (cache is None or not a.any() or not b.any()
            or (np.array_equal(x, y) and np.array_equal(a, b))):
        return None
    # Four base-ten digits per maze. Each numerator and denominator is at most 9.
    radix = len(SEEDS) * REPEATS + 1
    weights = radix ** np.arange(3, -1, -1)
    values = np.stack([_sums(col) for col in (x, a, y, b)])
    codes, counts = np.unique(weights @ values, return_counts=True)
    key = ("ratio", codes.tobytes(), counts.tobytes())
    if key not in cache:
        support = (codes[:, None] // weights) % radix
        rng = np.random.default_rng(RNG)
        changes = np.empty(CONDITIONAL_DRAWS)
        for start in range(0, CONDITIONAL_DRAWS, 2048):
            part = changes[start:start + 2048]
            draws = rng.multinomial(N, counts / N, size=len(part))
            u, v, w, z = (draws @ support).T
            if (v == 0).any() or (z == 0).any():
                cache[key] = None
                return None
            part[:] = 100. * (w / z - u / v)
        cache[key] = c10._bounds(changes)
    return cache[key]


def _paired(before, after, cache, eligible=None):
    """Count gains and losses on paired decisions or a common eligible subset."""
    n = before.size
    if eligible is not None:
        before, after = before & eligible, after & eligible
        n = int(eligible.sum())
    delta = after.astype(np.int8) - before
    sums = _sums(delta)
    gains, losses = int((delta > 0).sum()), int((delta < 0).sum())
    ci = (_mean_ci(sums, n // N, cache) if eligible is None
          else _ratio_ci(before, eligible, after, eligible, cache))

    def changes(axis):
        pieces = np.moveaxis(delta, axis, 0)
        if eligible is None:
            return [_pct(d.sum(), d.size) for d in pieces]
        return [_pct(d.sum(), mask.sum()) for d, mask in zip(pieces, np.moveaxis(eligible, axis, 0))]

    return dict(n=n, original=int(before.sum()), current=int(after.sum()),
                gains=gains, losses=losses, net=gains-losses, change_pp=_pct(gains-losses, n),
                layouts_improved=int((sums > 0).sum()), layouts_worsened=int((sums < 0).sum()),
                discordant_layouts=int((_sums(delta != 0) > 0).sum()),
                by_seed_pp=changes(0), by_draw_pp=changes(1), paired_ci95_pp=ci)


def _retrieval(x, a, y, b, cache):
    def diff(u, v, w, z):
        return round(100. * (int(w)/int(z) - int(u)/int(v)), 6) if v and z else None

    cols = (x, a, y, b)

    def changes(axis):
        return [diff(*(part.sum() for part in pieces))
                for pieces in zip(*(np.moveaxis(col, axis, 0) for col in cols))]

    return dict(original_n=int(a.sum()), current_n=int(b.sum()),
                original_pct=_pct(x.sum(), a.sum()), current_pct=_pct(y.sum(), b.sum()),
                change_pp=diff(*(col.sum() for col in cols)), by_seed_pp=changes(0),
                by_draw_pp=changes(1), paired_ci95_pp=_ratio_ci(x, a, y, b, cache))


def _slots(base, treatment, cache):
    """Track baseline successes in slots 4..7, including the two left intact in half."""
    a, b = base[..., 4:], treatment[..., 4:]
    paired = _paired(a, b, cache)
    covered = treatment.any(-1)
    sole = (base.sum(-1) == 1) & a.any(-1)
    kept = sole & (a & b).any(-1)
    paired.update(retained_pct=_pct((a & b).sum(), a.sum()),
                  rescued_pct=_pct(paired["gains"], (~a).sum()),
                  lost_slots_with_surviving_answer=int((a & ~b & covered[..., None]).sum()),
                  sole_last_four_success=dict(n=int(sole.sum()), retained=int(kept.sum()),
                      replaced_elsewhere=int((sole & ~kept & covered).sum()),
                      lost=int((sole & ~covered).sum())))
    return paired


def _contrast(base, treatment, initial, chosen, cache):
    protected = base[..., :4].any(-1)
    a, b = base.any(-1), treatment.any(-1)
    new, lost, common = b & ~a, a & ~b, a & b
    outcomes = {}
    local_delta = chosen[..., 0].astype(np.int8) - initial[..., 0]
    for j, reader in enumerate(READERS):
        x, y = initial[..., j], chosen[..., j]
        returned = _paired(x, y, cache)
        both = _paired(x, y, cache, common)
        fresh, displaced = int((new & y).sum()), int((lost & x).sum())
        rescue = _paired(x, y, cache, ~protected)
        keep = _paired(x, y, cache, protected)
        if (fresh - displaced + both["net"] != returned["net"]
                or rescue["net"] + keep["net"] != returned["net"]):
            raise ValueError("reader gain does not reconcile")
        switches = dict(newly_available=int(new.sum()), newly_available_returned=fresh,
                        lost_available=int(lost.sum()), lost_available_returned=displaced,
                        common_available=both, first_four_miss=rescue, first_four_available=keep)
        result = dict(returned=returned, retrieval=_retrieval(x, a, y, b, cache), switches=switches)
        if j:
            # Each decision contributes -2..2. The unit is still one decision.
            effect = y.astype(np.int8) - x - local_delta
            result["return_change_vs_local"] = dict(change_pp=_pct(effect.sum(), effect.size),
                paired_ci95_pp=_mean_ci(_sums(effect), effect.size // N, cache))
        outcomes[reader] = result
    return dict(available=_paired(a, b, cache), slots=_slots(base, treatment, cache),
                first_four=_paired(a, b, cache, ~protected), readers=outcomes)


def _positive(row):
    bounds = row["paired_ci95_pp"]
    return bounds is not None and bounds[0] > 0 and min(row["by_seed_pp"]) > 0


def report(flags, picks, names, readers):
    """Return descriptive rates and prespecified strict tests on sealed outcomes.

    flags [policy, seed, draw, layout, slot, metric] in exact, strict, shortest order.
    picks [policy, seed, draw, layout, reader] gives a zero-based slot index.
    """
    _check(flags, picks, names, readers)
    selected = np.take_along_axis(flags, picks[..., None], axis=4)
    rates, contrasts, cache = {}, {}, {}
    by_seed = {str(seed): {} for seed in SEEDS}
    for i, name in enumerate(names):
        rates[name] = _rates(flags[i], selected[i], picks[i])
        for s, seed in enumerate(SEEDS):
            by_seed[str(seed)][name] = _rates(flags[i, s:s+1], selected[i, s:s+1], picks[i, s:s+1])

    pairs = tuple((name, "original") for name in names[1:]) + EXTRA
    for left, right in pairs:
        i, j = names.index(left), names.index(right)
        contrasts[left + "_vs_" + right] = {
            metric: _contrast(flags[j, ..., m], flags[i, ..., m],
                              selected[j, ..., m], selected[i, ..., m],
                              cache if metric == "strict" else None)
            for m, metric in enumerate(METRICS)}
    main = contrasts[PRIMARY]["strict"]
    coverage = _positive(main["available"])
    returned = _positive(main["readers"]["local"]["returned"])
    return dict(task="Maze-Hard", stage="C11", layouts=N, draws=REPEATS, seeds=list(SEEDS),
                policies=list(names), readers=list(readers), metrics=list(METRICS),
                protected_grades_match=True, half_grades_match=True, primary=PRIMARY,
                endpoint="strict", positive_coverage=coverage, positive_return=returned,
                system_passes=coverage and returned,
                bootstrap=dict(draws=DRAWS, conditional_draws=CONDITIONAL_DRAWS, rng=RNG,
                               unit="whole layout", level=.95, metrics=["strict"]),
                rates=rates, by_seed=by_seed, contrasts=contrasts, notes=[
                    "A_vs_B uses B as original. Positive changes favor A. Each seed has three draws "
                    "on the same 1,000 layouts. by_seed_pp and by_draw_pp follow seed and draw order.",
                    "Each primary strict test requires a positive lower bound and gains on all "
                    "three frozen solver seeds. A system pass requires both coverage and local returns.",
                    "Bootstrap draws keep all observations of a layout together, conditional on "
                    "these fitted models. Exact and shortest results and secondary tests are descriptive. "
                    "Zero denominators, constant samples and ratios with empty resamples give null.",
                    "Slots count the last four. The first_four comparison conditions on the shared "
                    "first four failing. Rescue and protection switches partition reader changes by "
                    "that event. Common availability holds the eligible decisions fixed.",
                    "Retrieval divides returns by each policy's own availability. Each resample "
                    "recomputes both denominators. return_change_vs_local subtracts the local "
                    "reader's change from the other reader's change."])
