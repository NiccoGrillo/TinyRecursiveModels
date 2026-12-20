"""Audit pooled predictions entirely after a fixed choice was made."""
import numpy as np


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def validate(a,k,m,n,raw=False):
    """Arrays are [mode, segment, layout, path]. Registered order starts with never."""
    shape = (m,4,n,k)
    for name in ("logit","take","strength"):
        require(a[name].shape==shape[:-1]+(k//2,), name)
    require(a["energy"].shape==shape and a["winner"].shape==shape[:-1], "energies")
    for name in ("logit","strength","energy"):
        require(a[name].dtype==np.float32 and np.isfinite(a[name]).all(), name)
    require(a["take"].dtype==np.bool_, "choice dtype")
    require((a["strength"]>=0).all() and (a["strength"]<=1).all(), "strength")
    require(not a["take"][0].any(), "untouched workers")
    for j in range(1,m):
        if j in (3,4):
            require(a["take"][j].all(), "forced variant skipped an edit")
        else:
            require(np.array_equal(a["take"][j],a["logit"][j]>=0), "decision threshold")
    e = a["energy"]
    require(np.array_equal(e.argmin(-1),a["winner"]), "energy tie resolution")
    require((e[...,::2]==e[:1,...,::2]).all(), "protected energy")
    active = np.logical_or.accumulate(a["take"],axis=1)
    require(not ((e[...,1::2]!=e[:1,...,1::2]) & ~active).any(), "unchanged B energy")
    if raw:
        grid = a["grid"]
        require(grid.shape==shape+(900,) and grid.dtype==np.uint8, "raw grids")
        require((grid[...,::2,:]==grid[:1,...,::2,:]).all(), "protected predictions")
        changed = (grid[...,1::2,:]!=grid[:1,...,1::2,:]).any(-1)
    else:
        changed = a["changed"]
        require(changed.shape==active.shape and changed.dtype==np.bool_, "changes")
        first = a["first"]
        require(first.shape==shape and first.dtype==np.int16 and
                ((0<=first)&(first<=np.arange(k))).all(), "duplicate grids")
        for key in ("first","strict","shortest","exact"):
            x = a[key]
            require(x.shape==shape and (key=="first" or x.dtype==np.bool_), "flags")
            require(np.array_equal(np.take_along_axis(x,first,-1),x), "duplicate outcomes")
            if key!="first":
                require((x[...,::2]==x[:1,...,::2]).all(), "protected outcomes")
                require(not ((x[...,1::2]!=x[:1,...,1::2]) & ~changed).any(), "wrong change")
        require(not ((a["exact"]&~a["strict"]) | (a["strict"]&~a["shortest"])).any(),
                "invalid score ordering")
        require(((a["exact"] & (first==np.arange(k))).sum(-1)<=1).all(), "reference copies")
    require(not (changed & ~active).any(), "unedited B changed")
    return changed
