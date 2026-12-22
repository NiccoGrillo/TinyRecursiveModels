"""C8 paired, fixed-fit Maze-Hard summaries on sealed decisions.

One entry is a Boolean array indexed by arm, assignment, draw, layout,
selector and metric. AA and BB run one role on all eight slots. AB and BA
reuse the corresponding halves under the same initial states and noise.
The caller verifies candidate identities, reader choices and row order.
"""
import numpy as np


ARMS = ("tied_mean", "tied_pair", "split_mean", "split_pair")
POLICIES = ("aa", "ab", "ba", "bb")
SELECTORS = ("local", "vote", "energy", "available")
METRICS = ("exact", "strict", "shortest")
N, REPEATS, DRAWS, RNG = 1000, 3, 50000, 2145307
PRIMARY = ("split_pair_mix_vs_aa", "split_pair_mix_vs_bb")


def _check(x):
    shape = (len(ARMS), len(POLICIES), REPEATS, N, len(SELECTORS), len(METRICS))
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.shape != shape or x.dtype != np.bool_):
        raise ValueError(f"expected boolean outcomes {shape}")
    if (x[..., :-1] & ~x[..., 1:]).any():
        raise ValueError("exact must imply strict and strict must imply shortest")
    if (x[..., :-1,:] & ~x[..., -1:,:]).any():
        raise ValueError("selector returned an unavailable answer")
    if (x[:2] != x[:2,:1]).any():
        raise ValueError("role assignments changed outcomes of a tied model")
    # The two homogeneous panels and the two mixed panels span the same
    # sixteen candidates. This checks only their union of outcome flags.
    aa, ab, ba, bb = x[..., -1,:].swapaxes(0,1)
    if not np.array_equal(aa | bb, ab | ba):
        raise ValueError("mixed and homogeneous availability unions differ")


def _rate(x):
    n = int(np.prod(x.shape[:-2]))
    hits = x.reshape(-1, len(SELECTORS), len(METRICS)).sum(0)
    missed = hits[-1] - hits[0]
    return dict(n=n, correct=dict(zip(SELECTORS, hits.tolist())),
                percent=dict(zip(SELECTORS, (100*hits/n).round(6).tolist())),
                reader_misses=missed.tolist(), reader_regret_pp=(100*missed/n).round(6).tolist())


def _interval(sums, decisions, interaction):
    """Layout bootstrap over the small histogram of paired signed sums.

    An ordinary decision changes by at most one. A difference of differences
    changes by at most two, retaining the original decision denominator.
    """
    if np.ptp(sums) == 0:
        return None
    bound = decisions*(2 if interaction else 1)
    counts = np.bincount(sums+bound, minlength=2*bound+1)
    draws = np.random.default_rng(RNG).multinomial(N, counts/N, size=DRAWS)
    pp = (draws @ np.arange(-bound,bound+1))*(100./(N*decisions))
    return np.quantile(pp, [.025,.975]).round(6).tolist()


def _summary(d, interaction):
    # Both orientations and all three draws stay together inside each layout.
    sums = d.sum((0,1))
    result = dict(change_pp=round(100*int(sums.sum())/d.size, 6),
                  by_draw_pp=(100*d.mean((0,2))).round(6).tolist(),
                  paired_ci95_pp=_interval(sums, d.size//N, interaction))
    if interaction:
        # A change of +2 is not a single recovered answer.
        result.update(positive=int((d>0).sum()), negative=int((d<0).sum()),
                      net_units=int(sums.sum()))
    else:
        result.update(gains=int((d>0).sum()), losses=int((d<0).sum()),
                      layouts_improved=int((sums>0).sum()), layouts_worsened=int((sums<0).sum()))
    return result


def _diff(a, b):
    # Broadcast the single homogeneous decision to both mixed orientations.
    return a.astype(np.int8) - b.astype(np.int8)


def _contrast(delta, interaction=False):
    result = dict(n=int(np.prod(delta.shape[:3])))
    for i, method in enumerate(SELECTORS):
        for j, metric in enumerate(METRICS):
            result[method+"_"+metric] = _summary(delta[...,i,j], interaction)
    return result


def _disagreement(left, right):
    """Answer correctness can differ only if the underlying grids differ.

    Two incorrect grids can be equal or different. Even two valid shortest
    routes can be different. These counts do not measure raw grid changes.
    """
    out = dict(n=int(np.prod(left.shape[:2])))
    for i, name in ((0,"local"), (-1,"available")):
        a, b = left[...,i,:], right[...,i,:]
        out[name] = dict(left_only=(a & ~b).sum((0,1)).tolist(),
                         right_only=(~a & b).sum((0,1)).tolist(),
                         both=(a & b).sum((0,1)).tolist(),
                         neither=(~a & ~b).sum((0,1)).tolist())
    return out


def report(outcomes):
    """Return descriptive controls plus the prespecified joint gate."""
    _check(outcomes)
    rates, contrasts, disagreement = {}, {}, {}
    mixed, margin = {}, {}
    for arm, x in zip(ARMS, outcomes, strict=True):
        rates[arm] = {p:_rate(v) for p,v in zip(POLICIES, x, strict=True)}
        mixed[arm] = x[1:3]
        rates[arm]["mix"] = _rate(mixed[arm])
        disagreement[arm] = dict(aa_vs_bb=_disagreement(x[0],x[3]),
                                 ab_vs_ba=_disagreement(x[1],x[2]))
        if arm.startswith("split_"):
            for name,j in (("aa",0), ("bb",3)):
                delta = _diff(mixed[arm], x[j:j+1])
                contrasts[arm+"_mix_vs_"+name] = _contrast(delta)
                margin[arm,name] = delta

    # These are simple effects of each factor at each level of the other.
    deltas = {}
    for a,b in (("split_pair","split_mean"), ("tied_pair","tied_mean"),
                ("split_pair","tied_pair"), ("split_mean","tied_mean"),
                ("split_pair","tied_mean")):
        deltas[a,b] = _diff(mixed[a], mixed[b])
        contrasts[a+"_mix_vs_"+b+"_mix"] = _contrast(deltas[a,b])
    interaction = deltas["split_pair","split_mean"] - deltas["tied_pair","tied_mean"]
    interactions = {"split_by_pair": _contrast(interaction, True)}
    for p in ("aa","bb"):
        change = margin["split_pair",p] - margin["split_mean",p]
        interactions["pair_effect_on_mix_vs_"+p] = _contrast(change, True)

    def positive(test, key):
        ci = contrasts[test][key]["paired_ci95_pp"]
        return ci is not None and ci[0] > 0
    gate = {metric: all(positive(key,metric) for key in PRIMARY)
            for metric in ("local_exact","available_exact")}
    return dict(task="Maze-Hard", stage="C8", layouts=N, draws_per_layout=REPEATS,
                arms=list(ARMS), policies=list(POLICIES), selectors=list(SELECTORS),
                metrics=list(METRICS), primary=list(PRIMARY), gate=gate, passes=all(gate.values()),
                bootstrap=dict(draws=DRAWS, rng=RNG, unit="whole layout", level=.95),
                rates=rates, contrasts=contrasts, interactions=interactions,
                disagreement=disagreement,
                notes=[
                    "Rates and disagreement counts use metric order. Mix averages AB and BA. "
                    "Each comparison repeats a homogeneous decision for both orientations.",
                    "Gains and losses count decisions. Layout counts use the sign after averaging "
                    "all three draws and both orientations. Disagreement refers to success flags only.",
                    "Differences are in percentage points. The joint gate requires a positive lower "
                    "95% endpoint versus each homogeneous policy for both returned and available exact.",
                    "Split by pair is the paired-minus-mean effect with split roles minus that "
                    "effect with tied roles. Margin interactions compare the mixed advantage "
                    "against AA or BB between paired and mean training.",
                    "Intervals condition on the trained fits and keep all observations for a maze "
                    "together. A constant layout sum gives a null interval. Ancillary comparisons "
                    "are descriptive on the previously examined public benchmark."])
