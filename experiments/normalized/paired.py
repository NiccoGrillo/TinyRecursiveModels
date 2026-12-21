"""Stage A3 scoring of already sealed methods. Never imported during fitting.

Flags use [seed, layout, start, time] and method indices use [seed, layout, 2]
in (start, time) order. Row order is canonical test-file order. No allocation
methods here because their batchwise quota needs a different bootstrap unit.
"""
import numpy as np
from .transitions import paired, table

SEEDS = (17,53,107)
METHODS = ("full","local","scalar","vote","energy")
METRICS = ("exact","strict","shortest")
DRAWS = 50000
RNG = 2145307


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bootstrap(differences):
    """Average over fixed solver fits, then resample whole layout IDs.

    All three scores for the same puzzle travel together. The distribution
    of counts in the seven possible signed-sum bins is exactly multinomial.
    """
    d = np.asarray(differences)
    require(d.ndim==2 and len(d)==len(SEEDS) and d.shape[1]>0 and d.dtype.kind=="i"
            and np.isin(d,[-1,0,1]).all(), "expected signed paired changes for all three fits")
    sums = d.sum(0)
    if np.ptp(sums)==0:
        return None
    k,n = d.shape
    bins = np.bincount(sums+k,minlength=2*k+1)
    weights = np.random.default_rng(RNG).multinomial(n,bins/n,size=DRAWS)
    replicates = (weights @ np.arange(-k,k+1))*(100./(k*n))
    return np.quantile(replicates,[.025,.975]).tolist()


def score(selected, flags, seeds, rows):
    """Use only the original 1,000-row file and all registered methods."""
    require(tuple(seeds)==SEEDS and np.array_equal(rows,np.arange(1000)), "seed or layout mismatch")
    require(set(selected)==set(METHODS) and set(flags)==set(METRICS),"all and only registered arms")
    shape = (len(SEEDS),len(rows),8,3)
    require(all(v.dtype==np.bool_ and v.shape==shape for v in flags.values()),"candidate outcomes")
    require(not (flags["exact"] & ~flags["strict"]).any() and
            not (flags["strict"] & ~flags["shortest"]).any(),"incorrect metric nesting")
    result = dict(seeds=list(seeds), layouts=len(rows), draws=DRAWS, rng=RNG,
                  baseline="local", tested="full", primary="exact", metrics={})
    outcomes = {}
    for method,idx in selected.items():
        require(idx.shape==shape[:2]+(2,) and idx.dtype.kind in "iu" and idx.min()>=0 and
                idx[...,0].max()<8 and idx[...,1].max()<3,"invalid (start,time) nomination")
        outcomes[method] = {k:v[np.arange(len(seeds))[:,None],np.arange(len(rows)),
                               idx[...,0],idx[...,1]] for k,v in flags.items()}
    for key in METRICS:
        available = flags[key].any((2,3))
        rates = {}
        for method in METHODS:
            y = outcomes[method][key]
            per_seed = y.mean(1)*100
            rates[method] = dict(percent=float(per_seed.mean()), by_seed=per_seed.tolist(),
                                 sample_sd=float(per_seed.std(ddof=1)),
                                 overlooked=int((available & ~y).sum()))
        d = outcomes["full"][key].astype(np.int8)-outcomes["local"][key]
        interval = bootstrap(d)
        result["metrics"][key] = dict(available=int(available.sum()), decisions=int(d.size),
            rates=rates, gains=int((d>0).sum()),losses=int((d<0).sum()),change_pp=float(100*d.mean()),
            by_seed_pp=(d.mean(1)*100).tolist(),paired_ci95_pp=interval)
    def grade(k):
        return table(outcomes[k]["exact"],outcomes[k]["strict"])
    result["switches"] = paired(grade("local"),grade("full"))
    main = result["metrics"]["exact"]
    ci = main["paired_ci95_pp"]
    result["passes"] = bool(ci is not None and ci[0]>0 and min(main["by_seed_pp"])>0)
    return result
