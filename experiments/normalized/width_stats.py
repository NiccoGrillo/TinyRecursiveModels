"""Fixed-work Maze-Hard comparison after sealing and grading all banks.

The caller verifies row order, common prefixes, read clocks, raw proposals,
reader decisions and timings. Here a unit is one original layout, carrying
every draw, every solver, and both ordered donors when applicable.
"""
import numpy as np


SEEDS = (17, 53, 107)
SELECTORS = ("local", "vote", "energy", "available")
METRICS = ("exact", "strict", "shortest")
SINGLE = ("w8d21", "w4d42", "w16d21", "w8d42", "w4d84", "w8d84",
          "w16d42", "w32d21", "w8d168", "w16d84", "w32d42")
MIXED = tuple("mix_"+k for k in SINGLE if k not in ("w8d21", "w4d42", "w4d84"))
SAVED = ("save_w8d42", "save_w4d84", "save_w8d84", "save_w16d84")
POLICIES = SINGLE + MIXED + SAVED
N, REPEATS, DRAWS, RNG = 1000, 3, 50000, 2145307
PRIMARY = "w16d21_vs_w8d42"

# Adjacent increments in width holding depth fixed.
WIDER = (("w16d21","w8d21"), ("w32d21","w16d21"),
         ("w8d42","w4d42"), ("w16d42","w8d42"), ("w32d42","w16d42"),
         ("w8d84","w4d84"), ("w16d84","w8d84"))
PAIRS = (
    ("w16d21","w8d42"), ("w16d21","w4d84"), ("w8d42","w4d84"),
    ("w8d21","w4d42"), ("w16d21","save_w8d42"), ("w16d21","save_w4d84"),
    ("w8d42","w8d21"),
    ("w32d21","w16d42"), ("w32d21","w8d84"), ("w16d42","w8d84"),
    ("w16d42","save_w8d84"),
    ("w32d42","w16d84"), ("w32d42","w8d168"), ("w16d84","w8d168"),
    ("w32d42","save_w16d84"),
    *WIDER,
    *((k,k.removeprefix("save_")) for k in SAVED),
    *((k,k.removeprefix("mix_")) for k in MIXED),
)


def _check(outcomes):
    if not isinstance(outcomes, dict) or set(outcomes) != set(POLICIES):
        raise ValueError("all and only the fixed width policies required")
    available = {}
    for key in POLICIES:
        f = outcomes[key]
        k = len(SEEDS) * (2 if key in MIXED else 1)
        if (not isinstance(f, np.ndarray) or np.ma.isMaskedArray(f) or f.dtype != np.bool_
                or f.shape != (k, REPEATS, N, len(SELECTORS), len(METRICS))):
            raise ValueError(f"{key} needs boolean outcomes [solver,draw,layout,selector,metric]")
        if (f[..., :-1] & ~f[..., 1:]).any():
            raise ValueError(f"{key} violates exact <= strict <= shortest")
        if (f[..., :-1, :] & ~f[..., -1:, :]).any():
            raise ValueError(f"{key} returned an unavailable answer")
        available[key] = f[..., -1, :]
    for wide, narrow in WIDER:
        if (available[narrow] & ~available[wide]).any():
            raise ValueError(f"{wide} lost a shared {narrow} candidate")
        mixed = "mix_"+wide
        if mixed in MIXED and (available[narrow].repeat(2, axis=0) & ~available[mixed]).any():
            raise ValueError(f"{mixed} lost a protected {narrow} candidate")
    for archive, early, late in (("save_w8d42","w8d21","w8d42"),
                                 ("save_w8d84","w8d42","w8d84"),
                                 ("save_w16d84","w16d42","w16d84")):
        if not np.array_equal(available[archive], available[early] | available[late]):
            raise ValueError(f"{archive} does not match the union of its visible clocks")
    # We have no separate w4d21. Its hits must be among those of the first eight.
    known = available["w4d42"] | available["w4d84"]
    saved = available["save_w4d84"]
    if (known & ~saved).any() or (saved & ~(known | available["w8d21"])).any():
        raise ValueError("save_w4d84 inconsistent with the observed prefixes")


def _rate(f):
    n = int(np.prod(f.shape[:3]))
    hits = f.sum((0,1,2))
    regret = hits[-1] - hits[0]
    return dict(n=n, correct=dict(zip(SELECTORS, hits.tolist())),
                percent=dict(zip(SELECTORS, (100*hits/n).round(6).tolist())),
                reader_misses=regret.tolist(), reader_regret_pp=(100*regret/n).round(6).tolist())


def _interval(sums, k):
    """Resample N whole layout sums. k is the number of paired decisions per layout.

    For binary outcomes each sum is in [-k,k]. Drawing counts from the
    corresponding multinomial is the ordinary paired layout bootstrap.
    Constant layout sums give no estimable interval and cannot pass.
    """
    if np.ptp(sums) == 0:
        return None
    counts = np.bincount(sums+k, minlength=2*k+1)
    draws = np.random.default_rng(RNG).multinomial(N, counts/N, size=DRAWS)
    pp = (draws @ np.arange(-k,k+1))*(100./(N*k))
    return np.quantile(pp, [.025,.975]).round(6).tolist()


def _difference(a, b, by_draw=False):
    d = a.astype(np.int8) - b
    means = d.reshape(len(SEEDS), -1).mean(1)
    result = dict(gains=int((d>0).sum()), losses=int((d<0).sum()),
                  change_pp=round(100*int(d.sum())/d.size, 6),
                  by_anchor_pp=(100*means).round(6).tolist(),
                  paired_ci95_pp=_interval(d.sum((0,1)), d.size//N))
    if by_draw:
        result["by_draw_pp"] = (100*d.mean((0,2))).round(6).tolist()
    return result


def _comparison(a, b, main):
    if len(a) == 2*len(b):
        # The identical single-model decision is paired once per possible
        # donor. It is counted just once per anchor in the absolute rates.
        b = b.repeat(2, axis=0)
    if a.shape != b.shape:
        raise ValueError("incompatible solver or draw order")
    result = {"n": int(np.prod(a.shape[:3]))}
    for i, method in enumerate(SELECTORS):
        if not main and method not in ("local","available"):
            continue
        for j, metric in enumerate(METRICS[:3 if main else 2]):
            result[method+"_"+metric] = _difference(a[...,i,j], b[...,i,j], main)
    return result


def _rescue(first, wide, deep):
    """First eight at 21 are common. Only the wide policy retains these grids."""
    missed = ~first
    return dict(n=int(first.size), missed_at_21=int(missed.sum()),
                extra_only=int((missed & wide & ~deep).sum()),
                continuation_only=int((missed & ~wide & deep).sum()),
                both=int((missed & wide & deep).sum()),
                neither=int((missed & ~wide & ~deep).sum()),
                lost_by_continuing=int((first & ~deep).sum()))


def _mechanism(outcomes):
    first, wide, deep = (outcomes[k] for k in ("w8d21", "w16d21", "w8d42"))
    def grade(f):
        return f[...,0,0].astype(np.int8) + f[...,0,1]
    matrix = np.bincount((3*grade(deep)+grade(wide)).ravel(), minlength=9)
    result = dict(transition_order=["failed_strict","other_strict","exact"],
                  returned_deep_rows_wide_columns=matrix.reshape(3,3).tolist())
    for i, metric in enumerate(METRICS):
        result[metric] = _rescue(first[..., -1,i], wide[..., -1,i], deep[..., -1,i])
    return result


def report(outcomes):
    """Return a JSON-ready comparison. Only the primary contrast decides the gate.

    Each entry is [anchor or ordered pair, draw, layout, selector, metric].
    Ordered pairs run anchor-major with next seed then previous seed.
    """
    _check(outcomes)
    rates = {k: _rate(outcomes[k]) for k in POLICIES}
    contrasts = {}
    for left,right in PAIRS:
        name = left+"_vs_"+right
        contrasts[name] = _comparison(outcomes[left], outcomes[right], name == PRIMARY)
    main = contrasts[PRIMARY]["local_exact"]
    ci = main["paired_ci95_pp"]
    passed = ci is not None and ci[0] > 0 and min(main["by_anchor_pp"]) > 0
    return dict(task="Maze-Hard", seeds=list(SEEDS),
                ordered_pairs=[[s,d] for i,s in enumerate(SEEDS)
                               for d in (SEEDS[(i+1)%3], SEEDS[i-1])],
                layouts=N, draws_per_anchor=REPEATS, metrics=list(METRICS), selectors=list(SELECTORS),
                primary=PRIMARY, endpoint="local_exact", passes=bool(passed),
                rates=rates, contrasts=contrasts, mechanism=_mechanism(outcomes),
                bootstrap=dict(draws=DRAWS, rng=RNG, unit="whole layout", level=.95),
                notes=[
                    "Rates and reader misses use metric order. Percentages use n decisions. "
                    "Mixed policies pair the same anchor with both donors, without adding layouts.",
                    "Each difference is first minus second in percentage points. All draws and fits "
                    "remain paired within each of 1000 resampled layouts. Intervals condition on these "
                    "fixed fits and draws. Constant paired layout sums give a null interval.",
                    "Only the returned exact primary requires a positive lower two-sided bound and "
                    "positive change for every anchor. Other intervals are descriptive. This public "
                    "benchmark has been examined before.",
                    "The first eight at 21 define the common opportunity. The four rescue counts "
                    "partition those misses. Lost by continuing counts a hit subsequently lost at 42."])
