"""C10. Paired coverage, retrieval and replacement on one fixed Maze-Hard fit.

Only consume grades after the caller has sealed the deployment and checked
the fixed noise streams, slot order and identical protected grids. Here we
can check those grids' grades, not their identities or the RNG.
"""
import numpy as np


METRICS = ("exact", "strict", "shortest")
N, REPEATS, DRAWS, RNG = 1000, 3, 50000, 2145307
CONDITIONAL_DRAWS = 10000


def _check(flags, picks, names, readers):
    for labels, first in ((names, "original"), (readers, "local")):
        if (not isinstance(labels, tuple) or not labels or labels[0] != first
                or any(not isinstance(s, str) or not s.strip() or s.strip() != s for s in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError(f"expected unique nonempty names beginning with {first}")
    shape = (len(names), REPEATS, N)
    if (not isinstance(flags, np.ndarray) or np.ma.isMaskedArray(flags)
            or flags.dtype != np.bool_ or flags.shape != (*shape, 8, 3)):
        raise ValueError("expected boolean slot grades [policy, draw, layout, slot, metric]")
    if (not isinstance(picks, np.ndarray) or np.ma.isMaskedArray(picks)
            or picks.dtype != np.uint8 or picks.shape != (*shape, len(readers)) or picks.max() >= 8):
        raise ValueError("expected uint8 slot numbers 0..7 [policy, draw, layout, reader]")
    if (flags[..., :-1] & ~flags[..., 1:]).any():
        raise ValueError("slot grades violate exact <= strict <= shortest")
    if (flags[:, :, :, :4] != flags[:1, :, :, :4]).any():
        raise ValueError("protected first four grades changed")


def _pct(hits, n):
    return round(100.*int(hits)/int(n), 6) if n else None


def _bounds(sample):
    return np.quantile(sample, [.025, .975]).round(6).tolist() if np.ptp(sample) else None


def _mean_ci(delta, k, cache):
    """Integer per-layout totals in [-k,k]. Draw whole layouts as in C9."""
    sums = delta.reshape(REPEATS, N, -1).sum(axis=(0, 2))
    if np.ptp(sums) == 0:
        return None
    counts = np.bincount(sums+k, minlength=2*k+1)
    key = ("mean", k, counts.tobytes())
    if key not in cache:
        draws = np.random.default_rng(RNG).multinomial(N, counts/N, size=DRAWS)
        cache[key] = _bounds((draws @ np.arange(-k,k+1))*(100./(N*k)))
    return cache[key]


def _ratio_ci(before, den0, after, den1, cache):
    """Re-estimate both conditional rates inside each paired bootstrap draw.

    Each layout's four counts lie in 0..3, so their joint histogram has at
    most 100 occupied cells. The denominator is allowed to change by arm.
    """
    if not den0.any() or not den1.any():
        return None
    if np.array_equal(den0,den1):
        if np.array_equal(before,after):
            return None
    values = np.stack([x.sum(axis=0) for x in (before,den0,after,den1)])
    weights = np.array([64,16,4,1])  # Four base-4 digits.
    codes, count = np.unique(weights @ values, return_counts=True)
    key = ("ratio", codes.tobytes(), count.tobytes())
    if key not in cache:
        support = (codes[:,None] // weights) % 4
        rng = np.random.default_rng(RNG)
        pp = np.empty(CONDITIONAL_DRAWS)
        for start in range(0,CONDITIONAL_DRAWS,4096):
            part = pp[start:start+4096]
            h = rng.multinomial(N, count/N, size=len(part))
            a,b,c,d = (h @ support).T
            if (b==0).any() or (d==0).any():
                cache[key] = None
                return None
            part[:] = 100.*(c/d-a/b)
        cache[key] = _bounds(pp)
    return cache[key]


def _paired(before, after, cache, eligible=None):
    """Compare two binary decisions, optionally on the same eligible subset."""
    n = before.size
    if eligible is not None:
        before, after = before & eligible, after & eligible
        n = int(eligible.sum())
    delta = after.astype(np.int8) - before
    gains, losses = int((delta>0).sum()), int((delta<0).sum())
    sums = delta.reshape(REPEATS, N, -1).sum(axis=(0, 2))
    ci = (_mean_ci(delta, n//N, cache) if eligible is None
          else _ratio_ci(before,eligible,after,eligible,cache))
    return dict(n=n, original=int(before.sum()), current=int(after.sum()),
                gains=gains, losses=losses, net=gains-losses,
                layouts_improved=int((sums>0).sum()), layouts_worsened=int((sums<0).sum()),
                discordant_layouts=int((delta!=0).reshape(REPEATS,N,-1).any(axis=(0,2)).sum()),
                by_draw_pp=[_pct(d.sum(),d.size if eligible is None else eligible[i].sum())
                            for i,d in enumerate(delta)],
                change_pp=_pct(gains-losses,n), paired_ci95_pp=ci)


def _ratio_change(before, den0, after, den1, cache):
    def diff(a,b,c,d):
        return round(100.*(int(c)/int(d)-int(a)/int(b)),6) if b and d else None

    values = before,den0,after,den1
    return dict(original_n=int(den0.sum()), current_n=int(den1.sum()),
                original_pct=_pct(before.sum(),den0.sum()), current_pct=_pct(after.sum(),den1.sum()),
                change_pp=diff(*(x.sum() for x in values)),
                by_draw_pp=[diff(*(x[i].sum() for x in values)) for i in range(REPEATS)],
                paired_ci95_pp=_ratio_ci(*values,cache))


def _rates(slots, chosen, indices, readers, metric):
    early = slots[:,:,:4].any(2)
    avail = slots.any(2)
    n, available = avail.size, int(avail.sum())
    misses = int((~early).sum())
    rescued = int((~early & avail).sum())
    rates = {}
    for j,key in enumerate(readers):
        hits = chosen[:,:,j,metric]
        count = int(hits.sum())
        missed = avail & ~hits
        strict, shortest = chosen[:,:,j,1], chosen[:,:,j,2]
        by_type = dict(other_strict=int((missed & strict).sum()),
                       shortest_only=int((missed & shortest & ~strict).sum()),
                       not_shortest=int((missed & ~shortest).sum()))
        if sum(by_type.values()) != available-count:
            raise ValueError("selection does not reconcile with availability")
        rates[key] = dict(returned=count, returned_pct=_pct(count,n), missed=available-count,
                          retrieval_pct=_pct(count,available), missed_by_type=by_type,
                          returned_by_draw=hits.sum(1).tolist(),
                          returned_from_last_four=int((hits & (indices[:,:,j]>=4)).sum()),
                          first_four_miss_returned=int((hits & ~early).sum()))
    tail = slots[:,:,4:]
    return dict(n=n, available=available, available_pct=_pct(available,n),
                available_by_draw=avail.sum(1).tolist(),
                first_four=dict(available=n-misses, misses=misses, rescued=rescued,
                                rescue_pct=_pct(rescued,misses)),
                last_four=dict(available=int(tail.any(2).sum()), successes=int(tail.sum()),
                               per_slot=tail.sum(axis=(0,1)).tolist(),
                               slot_success_pct=_pct(tail.sum(),tail.size)),
                readers=rates)


def _slots(base, treatment, cache):
    """Only matched slots 4..7 can change. Also account for redundancy."""
    a, b = base[:,:,4:], treatment[:,:,4:]
    result = _paired(a,b,cache)
    original, losses, gains = result["original"], result["losses"], result["gains"]
    covered = treatment.any(2)
    # A sole original success is at risk only if it was in the changeable half.
    sole = (base.sum(2)==1) & a.any(2)
    retained = sole & (a & b).any(2)
    result.update(retained_pct=_pct(original-losses,original),
                  rescued_pct=_pct(gains,a.size-original),
                  lost_slots_with_surviving_answer=int((a & ~b & covered[...,None]).sum()),
                  sole_last_four_success=dict(n=int(sole.sum()), retained=int(retained.sum()),
                      replaced_elsewhere=int((sole & ~retained & covered).sum()),
                      lost=int((sole & ~covered).sum())))
    return result


def _contrast(base, treatment, initial, chosen, readers, cache):
    early = base[:,:,:4].any(2)
    a, b = base.any(2), treatment.any(2)
    new, lost, common = b & ~a, a & ~b, a & b
    outcomes = {}
    local_delta = chosen[:,:,0].astype(np.int8)-initial[:,:,0]
    for j,reader in enumerate(readers):
        x, y = initial[:,:,j], chosen[:,:,j]
        returned = _paired(x,y,cache)
        both = _paired(x,y,cache,common)
        fresh, displaced = int((new & y).sum()), int((lost & x).sum())
        if fresh-displaced+both["net"] != returned["net"]:
            raise ValueError("reader gain does not reconcile")
        switches = dict(newly_available=int(new.sum()), newly_available_returned=fresh,
                        lost_available=int(lost.sum()), lost_available_returned=displaced,
                        common_available=both)
        result = dict(returned=returned, retrieval=_ratio_change(x,a,y,b,cache), switches=switches)
        if j:
            # Positive if the generator changes this reader's solve rate more favorably.
            effect = y.astype(np.int8)-x-local_delta
            result["return_change_vs_local"] = dict(change_pp=_pct(effect.sum(),effect.size),
                paired_ci95_pp=_mean_ci(effect,2*REPEATS,cache))
        outcomes[reader] = result
    return dict(available=_paired(a,b,cache), slots=_slots(base,treatment,cache),
                first_four=_paired(a,b,cache,~early), readers=outcomes)


def report(flags, picks, names, readers):
    """Summarize one seed and three matched draws on 1,000 layouts.

    flags [policy, draw, layout, slot, metric] in exact, strict, shortest order.
    picks [policy, draw, layout, reader] gives a zero-based slot index.
    names and readers are unique string tuples, starting with original and local.
    """
    _check(flags,picks,names,readers)
    selected = np.take_along_axis(flags,picks[...,None],axis=3)
    rates, contrasts, cache = {}, {}, {}
    for i,name in enumerate(names):
        rates[name] = {m:_rates(flags[i,...,j],selected[i],picks[i],readers,j)
                       for j,m in enumerate(METRICS)}
        if i:
            contrasts[name+"_vs_original"] = {
                m:_contrast(flags[0,...,j],flags[i,...,j],selected[0,...,j],selected[i,...,j],readers,cache)
                for j,m in enumerate(METRICS)}
    return dict(task="Maze-Hard",stage="C10",layouts=N,draws=REPEATS,policies=list(names),
                readers=list(readers),metrics=list(METRICS),protected_grades_match=True,
                bootstrap=dict(draws=DRAWS,conditional_draws=CONDITIONAL_DRAWS,rng=RNG,unit="whole layout",level=.95),
                rates=rates,contrasts=contrasts,notes=[
                    "Each comparison uses the same original policy and the same reader on both panels.",
                    "Availability counts any success in eight. Retrieval is returned / available. "
                    "Each policy has its own denominator. Common availability holds the eligible set fixed.",
                    "Slots count the last four only. The first_four contrast restricts to protected-half misses. "
                    "A lost slot can leave another valid answer in the panel.",
                    "Reader return_change_vs_local subtracts the local reader's change from this reader's change.",
                    "Bootstrap draws retain all observations of a layout. Unconditional contrasts use 50,000 draws. "
                    "Conditional contrasts re-estimate rates in 10,000 draws. "
                    "Zero denominators give null. Intervals are null for constant samples or any empty resample. "
                    "These are conditional comparisons on one fit and repeatedly examined mazes."])
