"""C9 outcome analysis. The caller verifies sealed predictions, draws and layout order.

Internally every policy uses [anchor, order, draw, maze, selector, metric].
Pooling the two mixed orders gives each half of the same eight noise slots
each role equally often. The unit of inference remains one public maze.
"""
import numpy as np


SEEDS = (17, 53, 107)
POLICIES = ("aa", "ab", "ba", "bb")
SELECTORS = ("local", "vote", "energy", "available")
METRICS = ("exact", "strict", "shortest")
N, REPEATS, DRAWS, RNG = 1000, 3, 50000, 2145307
PRIMARY = ("mix_vs_aa", "mix_vs_bb", "mix_vs_original")


def _check(name, x, prefix):
    shape = (*prefix, REPEATS, N, len(SELECTORS), len(METRICS))
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.dtype != np.bool_ or x.shape != shape):
        raise ValueError(f"{name} requires boolean outcomes of shape {shape}")
    if (x[..., :-1] & ~x[..., 1:]).any():
        raise ValueError(f"{name} violates exact <= strict <= shortest")
    if (x[..., :-1, :] & ~x[..., -1:, :]).any():
        raise ValueError(f"{name} selected an unavailable answer")


def _rate(x):
    n = int(np.prod(x.shape[:-2]))
    hits = x.sum(axis=(0, 1, 2, 3))
    missed = hits[-1] - hits[0]
    return dict(n=n, correct=dict(zip(SELECTORS, hits.tolist())),
                percent=dict(zip(SELECTORS, (100*hits/n).round(6).tolist())),
                reader_misses=missed.tolist(), reader_regret_pp=(100*missed/n).round(6).tolist())


def _interval(sums, k, cache):
    """Draw 1,000 whole mazes via their histogram of signed sums in [-k,k]."""
    if np.ptp(sums) == 0:
        return None
    counts = np.bincount(sums+k, minlength=2*k+1)
    key = tuple(counts)
    if key not in cache:
        draws = np.random.default_rng(RNG).multinomial(N, counts/N, size=DRAWS)
        pp = (draws @ np.arange(-k, k+1))*(100./(N*k))
        cache[key] = np.quantile(pp, [.025, .975]).round(6).tolist()
    return cache[key].copy()


def _contrast(left, right, cache):
    # A single homogeneous decision is compared to both mixed orders.
    delta = left.astype(np.int8) - right
    result = dict(n=int(np.prod(delta.shape[:-2])))
    for i, method in enumerate(SELECTORS):
        for j, metric in enumerate(METRICS):
            d = delta[..., i, j]
            sums = d.sum(axis=(0, 1, 2))
            result[method+"_"+metric] = dict(
                gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                layouts_improved=int((sums > 0).sum()), layouts_worsened=int((sums < 0).sum()),
                change_pp=round(100*int(sums.sum())/d.size, 6),
                by_anchor_pp=(100*d.mean(axis=(1, 2, 3))).round(6).tolist(),
                by_draw_pp=(100*d.mean(axis=(0, 1, 3))).round(6).tolist(),
                paired_ci95_pp=_interval(sums, d.size//N, cache))
    return result


def report(split, originals, tied, ensemble):
    """Return descriptive controls and the prespecified generation and system tests.

    All inputs end in [draw, maze, selector, metric]. Leading dimensions are
    [seed, policy] for split, [seed] for originals, none for tied (seed 17)
    and [anchor, donor direction] for ensemble (next, previous in SEEDS).
    """
    _check("split", split, (len(SEEDS), len(POLICIES)))
    _check("originals", originals, (len(SEEDS),))
    _check("tied", tied, ())
    _check("ensemble", ensemble, (len(SEEDS), 2))
    aa, ab, ba, bb = split[..., -1, :].swapaxes(0, 1)
    if not np.array_equal(aa | bb, ab | ba):
        raise ValueError("the two mixed and two homogeneous panels must cover the same union")

    panels = {p: split[:, i:i+1] for i, p in enumerate(POLICIES)}
    panels.update(mix=split[:, 1:3], original=originals[:, None],
                  tied=tied[None, None], ensemble=ensemble)
    rates = {name: _rate(x) for name, x in panels.items()}
    by_seed = {str(seed): {name: _rate(x[i:i+1]) for name, x in panels.items() if i < len(x)}
               for i, seed in enumerate(SEEDS)}
    cache = {}
    pairs = (("mix", "aa"), ("mix", "bb"), ("mix", "original"), ("mix", "ensemble"),
             ("ensemble", "original"), ("aa", "original"), ("bb", "original"))
    contrasts = {a+"_vs_"+b: _contrast(panels[a], panels[b], cache) for a, b in pairs}
    contrasts["tied_vs_original17"] = _contrast(panels["tied"], panels["original"][:1], cache)

    def positive(test, key):
        row = contrasts[test][key]
        ci = row["paired_ci95_pp"]
        return ci is not None and ci[0] > 0 and min(row["by_anchor_pp"]) > 0

    gate = {key: all(positive(test, key) for test in PRIMARY)
            for key in ("available_exact", "local_exact")}
    return dict(task="Maze-Hard", stage="C9", layouts=N, draws_per_anchor=REPEATS,
                seeds=list(SEEDS), policies=list(POLICIES), selectors=list(SELECTORS),
                metrics=list(METRICS), ordered_pairs=[[s, SEEDS[(i+j) % len(SEEDS)]]
                    for i, s in enumerate(SEEDS) for j in (1, -1)],
                primary=list(PRIMARY), endpoint="available_exact", gate=gate,
                passes=gate["available_exact"], system_passes=all(gate.values()),
                bootstrap=dict(draws=DRAWS, rng=RNG, unit="whole layout", level=.95),
                rates=rates, by_seed=by_seed, contrasts=contrasts,
                notes=[
                    "Mix averages AB and BA. Rates count each panel once. Contrasts pair each "
                    "homogeneous decision with both orders. The tied control uses seed 17 only.",
                    "Mix vs ensemble pairs AB with the next donor and BA with the previous donor. "
                    "Gains and losses depend on this convention. The mean paired difference does not.",
                    "Gains and losses count decisions. Layout counts use each maze's mean difference. "
                    "Intervals condition on the trained fits and keep all observations of a maze together.",
                    "Generation requires a positive lower bound and gains on every training seed "
                    "for exact availability against AA, BB and the original. System success also "
                    "requires the same for exact reader returns. Constant differences give no interval. "
                    "Secondary contrasts are descriptive on a previously examined benchmark."])
