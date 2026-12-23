"""Secondary strict-route analyses of the sealed C10 decisions.

No branch here supplies a deployment decision. The caller must verify that
cyclic panels really use the same grids, treatment slots and noise draws.
"""
import numpy as np

if __package__:
    from . import c10_stats as stats
else:
    import c10_stats as stats


REPEATED = ("repeat0", "repeat1", "repeat2", "repeat3")
CYCLES = ("slots", "cycle1", "cycle2", "cycle3")
GUARDS = ("guard", "random")
NAMES = ("original","next","previous","static","board","codes","slots","shuffle",
         *GUARDS,"delayed",*REPEATED,*CYCLES[1:])
READERS = ("local","vote","energy","constant")
DIRECT = (("slots","board"), ("slots","codes"), ("slots","shuffle"),
          ("guard","random"), ("guard","delayed"), ("guard","slots"),
          ("delayed","slots"), ("board","static"), ("codes","static"))
TIMES = (7,21)
STRICT = 1


def _check(flags, picks, early, masks, names, readers):
    stats._check(flags,picks,names,readers)
    if names != NAMES or readers != READERS:
        raise ValueError("unexpected policy or reader ordering")
    shape = (stats.REPEATS,stats.N,2)
    for x, dims in ((early,(*shape,4,3)),(masks,(*shape,2,4))):
        if (not isinstance(x,np.ndarray) or np.ma.isMaskedArray(x)
                or x.shape != dims or x.dtype != np.bool_):
            raise ValueError("expected boolean native observations and protection masks")
    if (early[..., :-1] & ~early[..., 1:]).any():
        raise ValueError("native observations violate exact <= strict <= shortest")
    if (not (masks.sum(-1)==[3,2]).all() or (masks[:,:,:,1] & ~masks[:,:,:,0]).any()):
        raise ValueError("expected three then two active slots, no reactivation")
    for i,name in enumerate(GUARDS):
        untouched = ~masks[:,:,i,0]
        if not np.array_equal(flags[0,:,:,4:][untouched], flags[names.index(name),:,:,4:][untouched]):
            raise ValueError("a never-modulated lane no longer matches native grades")
    pool = np.stack([flags[names.index(k),:,:,4:] for k in REPEATED])
    cycles = np.stack([flags[names.index(k),:,:,4:] for k in CYCLES])
    index = np.arange(4)
    if not np.array_equal(cycles[0],pool[index,:,:,index].transpose(1,2,0,3)):
        raise ValueError("Slots must use query j at auxiliary slot j")
    for i in range(1,4):
        expected = pool[(index+i)%4,:,:,index].transpose(1,2,0,3)
        if not np.array_equal(cycles[i],expected):
            raise ValueError("cyclic assignments must use the repeated-query candidates")


def _pooled_retrieval(x, a, y, b):
    """x/a and y/b pool 12 decisions per maze, requiring counts beyond 0..3."""
    result = dict(repeats_n=int(a.sum()), cycles_n=int(b.sum()),
                  repeats_pct=stats._pct(x.sum(),a.sum()), cycles_pct=stats._pct(y.sum(),b.sum()),
                  change_pp=None, paired_ci95_pp=None)
    if not a.any() or not b.any():
        return result
    result["change_pp"] = round(float(100*(y.sum()/b.sum()-x.sum()/a.sum())),6)
    per_maze = np.stack([v.sum((0,2)) for v in (x,a,y,b)],axis=-1)
    support, counts = np.unique(per_maze, axis=0, return_counts=True)
    rng = np.random.default_rng(stats.RNG)
    sample = np.empty(stats.CONDITIONAL_DRAWS)
    for start in range(0,len(sample),512):
        part = sample[start:start+512]
        draws = rng.multinomial(stats.N, counts/stats.N, size=len(part))
        u,v,w,z = (draws@support).T
        if not v.all() or not z.all():
            return result
        part[:] = 100*(w/z-u/v)
    result["paired_ci95_pp"] = stats._bounds(sample)
    return result


def _pool(slots, picks, readers, cache):
    # Every deployment has exactly eight choices. Neither side gets a union of
    # panels. Pair by index to describe individual changes. Means and their
    # layout bootstrap intervals do not depend on the pairing convention.
    def stack(bank, group):
        return np.stack([bank[k] for k in group], axis=2)
    a = stack(slots,REPEATED).any(-1)
    b = stack(slots,CYCLES).any(-1)
    before, after = stack(picks,REPEATED), stack(picks,CYCLES)
    by_reader = {}
    for j,key in enumerate(readers):
        x, y = before[...,j], after[...,j]
        by_reader[key] = dict(returned=stats._paired(x,y,cache),
                              retrieval=_pooled_retrieval(x,a,y,b))
    return dict(repeats=list(REPEATED),cycles=list(CYCLES),available=stats._paired(a,b,cache),
                readers=by_reader)


def _track(base, current, late):
    """Distinguish lost slots, panels losing all solutions, and sole-solution losses."""
    tail, candidate = base[:,:,4:], current[:,:,4:]
    lost = late & ~candidate
    affected = lost.any(2)
    covered = current.any(2)
    # A covered loss either has another surviving original success (protected
    # or auxiliary), or every original success failed and a fresh one replaced it.
    protected = current[:,:,:4].any(2)
    alive = (base & current).any(2)
    sole = (base.sum(2)==1) & late.any(2)
    sole_lost = sole & affected
    return dict(late_slots=int(late.sum()), retained=int((late & candidate).sum()),
                retention_pct=stats._pct((late & candidate).sum(),late.sum()),
                lost=int(lost.sum()), lost_by_slot=lost.sum((0,1)).tolist(),
                lost_but_covered=int((lost & covered[...,None]).sum()),
                covered_by_protected=int((lost & protected[...,None]).sum()),
                covered_by_other_auxiliary_only=int((lost & (covered & ~protected)[...,None]).sum()),
                panels_with_loss=int(affected.sum()),
                panels_with_another_original_success=int((affected & alive).sum()),
                panels_rescued_by_new_success=int((affected & ~alive & covered).sum()),
                panels_losing_last_solution=int((affected & ~covered).sum()),
                sole_late=dict(n=int(sole.sum()), retained=int((sole & ~affected).sum()),
                               replaced_elsewhere=int((sole_lost & covered).sum()),
                               lost=int((sole_lost & ~covered).sum())))


def _time(slots, observed, masks, step, cache):
    base = slots["original"]
    native = base[:,:,4:]
    late = native & ~observed
    # Prefix successes are from the native reference, never from a hypothetical
    # protected future. This eligibility mask is for retrospective analysis only.
    vulnerable = ~base[:,:,:4].any(2) & ~observed.any(2)
    policies = {}
    for name,current in slots.items():
        if name=="original":
            continue
        row = _track(base,current,late)
        row["no_early_or_protected_solution"] = stats._paired(
            native.any(2),current[:,:,4:].any(2),cache,vulnerable)
        if name in GUARDS:
            schedule = masks[:,:,GUARDS.index(name)]
            active = schedule[:,:,step]
            previous = schedule[:,:,0] if step else np.ones_like(active)
            strata = {}
            for key, mask in (("retired_now",previous & ~active),
                              ("retired_before",~previous), ("active",active)):
                cohort = _track(base,current,late & mask)
                cohort.update(slots=int(mask.sum()), native_final=int((native & mask).sum()),
                              early_native=int((observed & mask).sum()),
                              rescued_slots=int((~native & current[:,:,4:] & mask).sum()))
                strata[key] = cohort
            row["by_mask"] = strata
        policies[name] = row
    return dict(native_final=int(native.sum()), native_early=int(observed.sum()),
                late_slots=int(late.sum()), late_by_slot=late.sum((0,1)).tolist(),
                panels_with_late_slots=int(late.any(2).sum()),
                native_early_lost_by_42=int((observed & ~native).sum()), policies=policies)


def report(flags, picks, early, masks, names, readers):
    """Analyze registered controls after sealing.

    Inputs match c10_stats.report, with native early slot grades indexed by
    [draw, maze, time, auxiliary slot, metric] and active masks indexed by
    [draw, maze, guard/random, time, auxiliary slot]. Times are 7 and 21.
    """
    _check(flags,picks,early,masks,names,readers)
    cache = {}
    strict = flags[...,STRICT]
    slots = dict(zip(names,strict))
    outcomes = dict(zip(names,np.take_along_axis(strict,picks,axis=-1)))
    direct = {a+"_vs_"+b:stats._contrast(slots[b],slots[a],outcomes[b],outcomes[a],readers,cache)
              for a,b in DIRECT}
    fixed = _pool(slots,outcomes,readers,cache)
    late = {str(t):_time(slots,early[:,:,i,:,STRICT],masks,i,cache) for i,t in enumerate(TIMES)}
    return dict(metric="strict",secondary=True,layouts=stats.N,draws=stats.REPEATS,
                bootstrap=dict(draws=stats.DRAWS,conditional_draws=stats.CONDITIONAL_DRAWS,
                               rng=stats.RNG,unit="whole layout",level=.95),
                contrasts=direct,fixed_pool=fixed,late=late,notes=[
                    "In A_vs_B original is B and current is A. Positive changes favor A.",
                    "In the fixed pool original is four repeated-query panels and current is four cycles. "
                    "Each panel has four protected and four auxiliary starts. Pairing by index affects "
                    "gains and losses but not means or the paired whole-layout intervals.",
                    "Late means the same ordinary slot was unsuccessful at the indicated observation "
                    "and strict at step 42. A retained success need not reproduce the same path.",
                    "A lost slot can have another success available. Panels losing their last solution "
                    "can contain several lost slots. Sole counts require exactly one native success.",
                    "Each observation uses native prefixes, even for arms that intervened earlier. "
                    "No early or protected solution means no ordinary auxiliary success at that time "
                    "and no protected success at step 42. These are retrospective subsets.",
                    "Masks partition auxiliary slots by activity after each decision. Retirement at "
                    "21 retains the intervened state. Mask-specific panel counts can overlap."])
