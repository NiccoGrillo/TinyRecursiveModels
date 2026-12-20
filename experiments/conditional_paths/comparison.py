"""Replay the conditional-path contrasts from public endpoint arrays only.

All decision comparisons are paired by layout. The first two axes of each
endpoint extracted below are fit and layout. Never pool them into independent
observations for uncertainty estimates.
"""
from dataclasses import dataclass

import numpy as np

from ..prefix_memory.metrics import paired


METHODS = ("never", "peer", "temporal", "peer_all", "temporal_all", "cross")
BASE = METHODS[:3]
SCORES = ("strict", "shortest", "exact")
PAIRS = (("peer", "temporal"), ("peer", "never"), ("temporal", "never"),
         ("peer", "peer_all"), ("temporal", "temporal_all"), ("peer", "cross"),
         ("peer_all", "temporal_all"), ("peer_all", "never"), ("temporal_all", "never"))


def _check(data, methods, width):
    """The loader handles file provenance. Guard the axes and shared conditioning set."""
    shape = data["strict"].shape
    if len(shape) != 5 or shape[:3] != (2, len(methods), 4) or shape[-1] != width or not shape[3]:
        raise ValueError(f"expected [2, {len(methods)}, 4, layouts, {width}]")
    for key in (*SCORES, "energy", "first", "logit", "take", "changed"):
        expected = shape if key not in ("logit", "take", "changed") else (*shape[:-1], width//2)
        if data[key].shape != expected:
            raise ValueError(f"{key} axes")
    if not np.isfinite(data["energy"]).all():
        raise ValueError("nonfinite energy")
    for key in (*SCORES, "take", "changed"):
        if data[key].dtype != np.bool_:
            raise ValueError(f"expected boolean {key}")
    for key in (*SCORES, "energy"):
        anchors = data[key][..., ::2]
        if not (anchors == anchors[:, :1]).all():
            raise ValueError(f"protected native {key} mismatch")
    return shape[3]


def _counts(x):
    return np.count_nonzero(x.reshape(2, -1), axis=1).tolist()


def _pct(mask):
    return 100*float(mask.mean())


def _rate(n, d):
    return 100*float(n)/float(d) if d else None


@dataclass
class Pool:
    valid: np.ndarray
    winner: np.ndarray
    selected: np.ndarray
    available: np.ndarray
    unique: np.ndarray

    @property
    def overlooked(self):
        return self.available & ~self.selected


def _pools(data, methods, k, depth=168, score="strict"):
    # The stored order A0,B0,A1,B1,... gives the first minimum its locked tie break.
    end = depth//42 - 1
    pools = {}
    for i, method in enumerate(methods):
        flags = data[score][:, i, end, :, :k]
        winner = data["energy"][:, i, end, :, :k].argmin(-1)
        selected = np.take_along_axis(flags, winner[..., None], axis=-1)[..., 0]
        unique = (data["first"][:, i, end, :, :k] == np.arange(k)).sum(-1)
        pools[method] = Pool(flags, winner, selected, flags.any(-1), unique)
    return pools


def _summary(p):
    return dict(selected=_counts(p.selected), available=_counts(p.available),
                selected_pct=_pct(p.selected), available_pct=_pct(p.available),
                overlooked=_counts(p.overlooked), lane_success_pct=_pct(p.valid),
                mean_distinct=float(p.unique.mean()))


def _contrast(a, b):
    return dict(selected=paired(a.selected, b.selected), available=paired(a.available, b.available))


def _partition(a, b):
    """Distinguish wins with a missing candidate from two pools with a valid grid."""
    win, loss = a.selected & ~b.selected, b.selected & ~a.selected
    return dict(wins_rival_empty=_counts(win & ~b.available),
                losses_own_empty=_counts(loss & ~a.available),
                wins_both_available=_counts(win & b.available),
                losses_both_available=_counts(loss & a.available),
                overlooked=paired(a.overlooked, b.overlooked))


def _conditional(a, b, mask):
    """Percentage point difference among eligible fit-layout rows.

    Eligibility can vary by fit. Draw entire layouts with replacement, reusing
    their two counts jointly. Compress identical (numerator, denominator)
    pairs as in metrics.paired. A fixed denominator or two independent seed
    bootstraps would be wrong here.
    """
    wins = mask & a & ~b
    losses = mask & b & ~a
    numerator = wins.sum(0) - losses.sum(0)
    denominator = mask.sum(0)
    eligible = denominator.sum()
    delta = _rate(numerator.sum(), eligible)
    low = high = None
    if eligible and np.any(numerator*eligible != denominator*numerator.sum()):
        rows, freq = np.unique(np.stack((numerator, denominator), axis=1),
                               axis=0, return_counts=True)
        draws = np.random.default_rng(27611).multinomial(len(denominator),
                                                        freq / len(denominator), size=20000)
        num, den = (draws @ rows).T
        if (den > 0).all():
            low, high = (100*np.quantile(num/den, [.025, .975])).tolist()
    return dict(gains=_counts(wins), losses=_counts(losses), change_pp=delta,
                by_fit_pp=[_rate(m.sum(), e.sum()) for m, e in
                           zip(wins.astype(int)-losses.astype(int), mask)],
                low_pp=low, high_pp=high)


def _subset(pools, mask):
    """All methods use the very same never-edit eligibility mask."""
    counts = {}
    for name, p in pools.items():
        sel, avail = p.selected & mask, p.available & mask
        counts[name] = dict(selected=_counts(sel), available=_counts(avail),
                            selected_pct=_rate(sel.sum(), mask.sum()),
                            available_pct=_rate(avail.sum(), mask.sum()))
    a, b = pools["peer"], pools["temporal"]
    return dict(eligible=_counts(mask), methods=counts,
                peer_minus_temporal=dict(selected=_conditional(a.selected, b.selected, mask),
                                         available=_conditional(a.available, b.available, mask)),
                contribution_all_layouts=paired(a.selected & mask, b.selected & mask))


def _gate(data, pools, name):
    """Whole-run policy effects, partitioned by when a B was actually edited."""
    i = METHODS.index(name)
    take, changed = (data[key][:, i] for key in ("take", "changed"))
    p, base = pools[name], pools["never"]
    # Preserve B identity until the reductions over decision times are complete.
    earlier, last = take[:, :3].any(1), take[:, 3]
    b0, b = base.valid[..., 1::2], p.valid[..., 1::2]
    never_correct, never_failed = base.selected, ~base.selected
    gains, losses = p.selected & never_failed, ~p.selected & never_correct
    segments = {}
    for t in range(4):
        x = take[:, t]
        logits = data["logit"][:, i, t].astype(float)
        # Sigmoid scores are diagnostic, not sampled probabilities at deployment.
        entry = dict(
            takes=_counts(x), take_pct=_pct(x),
            mean_propensity=np.exp(-np.logaddexp(0., -logits)).mean((1, 2)).tolist(),
            changed_vs_never=_counts(changed[:, t]))
        if "strength" in data:
            strength = data["strength"][:, i, t].astype(float)
            entry["mean_strength"] = strength.mean((1, 2)).tolist()
            entry["mean_applied_strength"] = (x*strength).mean((1, 2)).tolist()
        segments[str((t+1)*42)] = entry
    histories = {}
    for label, lane_mask, layout_mask in (
            ("early_only", earlier & ~last, earlier.any(-1) & ~last.any(-1)),
            ("last_only", ~earlier & last, ~earlier.any(-1) & last.any(-1)),
            ("both", earlier & last, earlier.any(-1) & last.any(-1)),
            ("neither", ~(earlier | last), ~(earlier | last).any(-1))):
        histories[label] = dict(lanes=_counts(lane_mask),
                                changed_lanes=_counts(lane_mask & changed[:, 3]),
                                layouts=_counts(layout_mask), gains=_counts(layout_mask & gains),
                                losses=_counts(layout_mask & losses))
    unchanged = ~changed[:, 3].any(-1)
    result = dict(segments=segments, histories=histories,
                  ever_edited_lanes=_counts(earlier | last),
                  ever_edited_layouts=_counts((earlier | last).any(-1)),
                  lane_repairs=_counts(~b0 & b), lane_damage=_counts(b0 & ~b),
                  lane_repaired_miss_pct=_rate((~b0 & b).sum(), (~b0).sum()),
                  lane_harmed_hit_pct=_rate((b0 & ~b).sum(), b0.sum()),
                  repaired_selected_miss_pct=_rate(gains.sum(), never_failed.sum()),
                  harmed_selected_hit_pct=_rate(losses.sum(), never_correct.sum()),
                  gains_without_changed_grid=_counts(unchanged & gains),
                  losses_without_changed_grid=_counts(unchanged & losses))
    if name in ("peer", "temporal"):
        forced = pools[name+"_all"]
        result.update(beats_both_fixed=_counts(gains & ~forced.selected),
                      loses_to_both_fixed=_counts(losses & forced.selected))
    return result


def _first_gate(data, name):
    """Only before the first edit do always and never share the exact same history."""
    i, j = METHODS.index(name), METHODS.index(name+"_all")
    untouched = data["strict"][:, 0, 0, :, 1::2]
    forced = data["strict"][:, j, 0, :, 1::2]
    take = data["take"][:, i, 0]
    repair, damage = ~untouched & forced, untouched & ~forced
    first = _pools(data, METHODS, 8, 42)
    a, b, policy = first["never"], first[name+"_all"], first[name]
    # At the first fork only, the four B choices are independent conditional
    # on the initial states, draws and A workers. Use the same interleaved
    # energy tie break for all 16 combinations. This is diagnostic only.
    e0, e1 = data["energy"][:, 0, 0], data["energy"][:, j, 0]
    actual = data["energy"][:, i, 0, :, 1::2]
    if not (np.array_equal(actual, np.where(take, e1[..., 1::2], e0[..., 1::2]))
            and np.array_equal(policy.valid[..., 1::2], np.where(take, forced, untouched))):
        raise ValueError(f"{name}: first-segment gate does not replay forced or untouched outcome")
    possible = np.zeros_like(policy.selected)
    safe = np.ones_like(possible)
    active = np.zeros(8, bool)
    for action in range(16):
        active[1::2] = (action >> np.arange(4)) & 1
        energy = np.where(active, e1, e0)
        flags = np.where(active, b.valid, a.valid)
        win = np.take_along_axis(flags, energy.argmin(-1)[..., None], axis=-1)[..., 0]
        possible |= win
        safe &= win
    return dict(forced_repairs=_counts(repair), forced_damage=_counts(damage),
                taken_repairs=_counts(take & repair), taken_damage=_counts(take & damage),
                pct_repairs_taken=_rate((take & repair).sum(), repair.sum()),
                pct_damage_taken=_rate((take & damage).sum(), damage.sum()),
                switchable=_counts(possible & ~safe),
                potential_rescues=_counts(possible & ~a.selected),
                potential_displacements=_counts(~safe & a.selected),
                selected_vs_never=paired(policy.selected, a.selected),
                selected_vs_forced=paired(policy.selected, b.selected))


def _depths(data):
    """Earlier observations cannot be used to replace the locked terminal choice."""
    panels = [_pools(data, BASE, 8, depth) for depth in (42, 84, 126, 168)]
    out = {}
    for name in BASE:
        rows = [p[name] for p in panels]
        result = dict(selected=[_counts(p.selected) for p in rows],
                      available=[_counts(p.available) for p in rows])
        for key in ("selected", "available"):
            early = np.logical_or.reduce([getattr(p, key) for p in rows[:3]])
            final = getattr(rows[-1], key)
            result[key+"_early_but_lost"] = _counts(early & ~final)
            result[key+"_first_at_168"] = _counts(~early & final)
        out[name] = result
    return out


def _panel(data, score):
    p = _pools(data, METHODS, 8, score=score)
    return dict(methods={name: _summary(pool) for name, pool in p.items()},
                comparisons={a+"-"+b: _contrast(p[a], p[b]) for a, b in PAIRS})


def _widths(data, maximum):
    """Nested strict endpoints. Do not mix the main and wide random draws."""
    out, previous = {}, {}
    for exponent in range(1, maximum.bit_length()):
        k = 1 << exponent
        cur = _pools(data, BASE, k)
        row = dict(methods={name: _summary(p) for name, p in cur.items()},
                   peer_minus_temporal=_contrast(cur["peer"], cur["temporal"]),
                   peer_minus_never=_contrast(cur["peer"], cur["never"]))
        if previous:
            for name, p in cur.items():
                q = previous[name]
                row["methods"][name].update(
                    rescued=_counts(p.selected & ~q.selected),
                    displaced=_counts(q.selected & ~p.selected),
                    added=_counts(p.available & ~q.available))

            def delta(name, field):
                return getattr(cur[name], field).astype(int) - getattr(previous[name], field)
            row["peer_minus_temporal_doubling"] = {
                f: paired(delta("peer", f), delta("temporal", f)) for f in ("selected", "available")}
        previous = cur
        out[str(k)] = row
    return out


def _work(data, maximum):
    """At fixed numbers of native descents, spend more on width or depth."""
    groups = {}
    for exponent in range(1, maximum.bit_length()):
        width = 1 << exponent
        for depth in (168, 84, 42):
            groups.setdefault(width*depth, []).append((width, depth))
    out = {}
    for cost, shapes in groups.items():
        if len(shapes) < 2:
            continue
        rows = {}
        narrowest = None
        for width, depth in shapes:
            p = _pools(data, BASE, width, depth)
            row = dict(methods={name: _summary(s) for name,s in p.items()},
                       peer_minus_temporal=paired(p["peer"].selected, p["temporal"].selected))
            if narrowest is None:
                narrowest = p
            else:
                row["vs_narrowest_same_method"] = {
                    name: paired(s.selected, narrowest[name].selected) for name, s in p.items()}
                row["peer_vs_narrowest_never"] = paired(p["peer"].selected, narrowest["never"].selected)
            rows[f"{width}x{depth}"] = row
        out[str(cost)] = rows
    return out


def _witnesses(data, pools):
    """First matching row, never picked by confidence or by margin."""
    base, peer, time = (pools[k] for k in BASE)
    forced = pools["peer_all"]
    events = {
        "peer_repairs_empty_against_both": peer.selected & ~base.available & ~time.available,
        "temporal_repairs_empty_against_both": time.selected & ~base.available & ~peer.available,
        "peer_displaces_valid_choice": base.selected & peer.overlooked,
        "peer_loses_last_valid_candidate": base.available & ~peer.available,
        "peer_beats_always_and_never": peer.selected & ~forced.selected & ~base.selected,
        "peer_beats_temporal": peer.selected & ~time.selected,
        "temporal_beats_peer": time.selected & ~peer.selected,
    }
    out = {}
    for event, mask in events.items():
        indices = np.argwhere(mask)
        common = np.flatnonzero(mask.all(0))
        row = dict(count=_counts(mask), first_both_fits=int(common[0]) if common.size else None)
        if indices.size:
            seed_idx, layout = map(int, indices[0])
            methods = {}
            for i, method in enumerate(METHODS):
                p = pools[method]
                methods[method] = dict(
                    valid=np.flatnonzero(p.valid[seed_idx, layout]).tolist(),
                    winner=int(p.winner[seed_idx, layout]),
                    b_edits=[np.flatnonzero(seg).tolist() for seg in data["take"][seed_idx, i, :, layout]])
            row["first"] = dict(seed=(17, 53)[seed_idx], layout=layout, methods=methods)
        else:
            row["first"] = None
        out[event] = row
    return out


def comparison(main, wide):
    """Return a JSON-serializable analysis of the two independently packed panels.

    Input axes are [fit, method, segment, layout, interleaved candidate].
    take/logit/changed have one entry per challenger in the final axis.
    """
    n = _check(main, METHODS, 8)
    m = _check(wide, BASE, 32)
    panels = {key: _panel(main, key) for key in SCORES}
    contrasts = panels["strict"]["comparisons"]
    locked = contrasts["peer-temporal"]["selected"]
    ordinary = contrasts["peer-never"]["selected"]
    success = bool(locked["low_pp"] is not None and locked["low_pp"] > 0
                   and min(locked["by_fit_pp"]) > 0)
    pools = _pools(main, METHODS, 8)
    never = pools["never"]
    native_miss = ~never.valid[..., ::2].any(-1)
    subsets = {"anchor_miss": native_miss, "anchor_hit": ~native_miss,
               "never_selected_miss": ~never.selected, "never_available_miss": ~never.available}
    return dict(
        seeds=[17, 53], main_layouts=n, wide_layouts=m,
        primary=dict(endpoint="Peer minus temporal, selected strict at 8 x 168", **locked,
                     positive_lower_and_both_seeds=success, vs_never_pp=ordinary["change_pp"],
                     vs_never_positive_point=bool(ordinary["change_pp"] > 0)),
        main=panels,
        strict_partitions={a+"-"+b: _partition(pools[a], pools[b]) for a,b in PAIRS[:3]},
        subsets={k: _subset(pools, mask) for k, mask in subsets.items()},
        decisions={k: _gate(main, pools, k) for k in METHODS[1:]},
        first_gate={k: _first_gate(main, k) for k in ("peer", "temporal")},
        depth_strict=_depths(main),
        width_strict=dict(main=_widths(main, 8), wide=_widths(wide, 32)),
        matched_descents_strict=dict(main=_work(main, 8), wide=_work(wide, 32)),
        witnesses_strict=_witnesses(main, pools),
        notes=[
            "Zero-based layouts and lanes. Fit vectors follow seeds 17 and 53. Witnesses use the first matching seed then layout.",
            "A0,B0,A1,B1,... break energy ties in that order. B edit lists index only B workers.",
            "Strict adds cell preservation to official shortest. Exact follows the reference tie rule. Diagnostics use strict.",
            "Only the locked endpoint is primary. Other contrasts are descriptive. A positive peer vs never point alone is insufficient.",
            "Paired 95% percentile intervals resample complete layouts 20,000 times with seed 27611, conditional on both fits. "
            "Missing bounds indicate no observed variation or undefined denominators.",
            "Subset percentages pool eligible fit-layout rows and recompute denominators in each resample. "
            "Contribution uses all layouts. Native A workers are common to every method.",
            "A win with both sets containing a valid candidate can reflect differences in either states or ranking.",
            "Never suppresses every proposal. Forced policies apply every proposal. Only the first segment shares a common input history.",
            "First-gate potential counts are retrospective across the 16 combinations of edits at step 30. "
            "Depth rows follow 42, 84, 126 and 168 descents. The policy cannot choose a depth from these scores.",
            "Take counts are actual hard actions. Mean propensities use the raw sigmoid even when the action is forced. "
            "Changed means a different B grid from never, not necessarily different validity.",
            "Early means any edit in segments 1 to 3. Lane histories classify each B separately. Layout histories use any B per period.",
            "Lane repairs and damage compare each final B with the same B under never. Applied strength includes zero for declined actions.",
            "Main and wide are separate draws. Width gains and harms are relative to half width within a draw. "
            "Interaction gains and losses count signs of changes that can be as large as two.",
            "Matched work counts native descents only. Every 42 steps include K endpoint scores and K/2 controller evaluations as a batch. "
            "The plain timing path omits the controller.",
        ])
