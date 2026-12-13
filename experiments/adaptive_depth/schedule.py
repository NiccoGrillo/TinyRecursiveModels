"""A label-free, work-conserving scheduler. Each row of 64 is a closed pool."""
import numpy as np
from .fit import EXIT, SEEDS
from .roll import N,VARIANTS

FIXED = ("serial","short","every","priority","early","delay","cycle","depth","bin")
FAMILIES = ("learn","sites","other","shuffle")
ARMS = list(FIXED)+[f"{a}-{s}" for a in FAMILIES for s in SEEDS]


def choose_pool(eligible,priority,remaining,quantum):
    assert len(eligible)%N==0
    values = np.where(eligible,priority,-np.inf).reshape(-1,N)
    order = np.argsort(-values,axis=1,kind="stable")
    ranks = np.argsort(order,axis=1)
    n = (ranks<remaining[:,None]//quantum).reshape(-1)
    mask = n & eligible
    remaining -= mask.reshape(-1,N).sum(1)*quantum
    return mask


def preference(arm,depth,prior,values):
    legal = (depth%4==0) & ~prior
    kind = arm.split("-")[0]
    if kind in ("short","every","serial","priority"):
        return np.zeros_like(legal)
    if kind=="early":
        return legal & (depth==0)
    if kind=="delay":
        return legal & (depth==4)
    if kind=="cycle":
        return legal
    if kind in ("depth","bin",*FAMILIES):
        return legal & (values[...,1]>values[...,0])
    raise ValueError(arm)


def decide(obs,values,arm,tickets):
    """Return observation indices. No labels or solution counts are accepted."""
    exits,c,pc = obs
    n = len(c)
    assert c.shape==(n,25) and pc.shape[:2]==(n,6) and n%N==0
    quantum = 1 if arm=="every" else (2 if arm=="short" else 4)
    remaining = np.full(n//N,4*tickets,dtype=int)
    depth = np.zeros(n,dtype=int)
    spent = np.zeros(n,dtype=int)
    prior = np.zeros(n,dtype=bool)
    history = np.zeros(n,dtype=int)
    winner = np.zeros(n,dtype=int)
    best = c[:,0].copy()
    active = ~exits
    which = arm.split("-")[0]
    lookup = arm.split("-")[-1]
    pair = VARIANTS[1 if which=="sites" else 2 if which=="other" else 0]
    rows = np.arange(n)
    if arm=="priority":
        ranks = np.mean([values[str(s)][...,0] for s in SEEDS],axis=0)
    if which=="shuffle":
        rng = [np.random.default_rng(13150+int(lookup)+131*i) for i in range(n//N)]
    for _ in range(24//quantum):
        stage = np.minimum(depth//4,5)
        priority = ranks[rows,stage] if arm=="priority" else c[rows,depth]
        selected = choose_pool(active,priority,remaining,quantum)
        if not selected.any():
            break
        estimate = values[lookup][rows,stage] if lookup in values else None
        probe = selected & preference(arm,depth,prior,estimate)
        if which=="shuffle":
            for a in range(0,n,N):
                legal = np.flatnonzero(selected[a:a+N] & ~prior[a:a+N])+a
                for level in np.unique(depth[legal]):
                    ids = legal[depth[legal]==level]
                    probe[ids] = rng[a//N].permutation(probe[ids])
        go = selected & ~probe
        p = np.flatnonzero(probe)
        d = np.flatnonzero(go)
        if len(p):
            k = stage[p]
            for j in pair:
                v = pc[p,k,j]
                better = v>best[p]
                winner[p[better]] = 25+k[better]*pc.shape[2]+j
                best[p] = np.maximum(best[p],v)
            history[p] |= 1<<k
        for _ in range(quantum):
            depth[d] += 1
            v = c[d,depth[d]]
            better = v>best[d]
            winner[d[better]] = depth[d[better]]
            best[d] = np.maximum(best[d],v)
        prior[selected] = probe[selected]
        spent[selected] += quantum
        active[selected] = (best[selected]<EXIT) & (spent[selected]<24)
    assert (spent<=24).all() and (remaining>=0).all()
    assert np.array_equal(spent.reshape(-1,N).sum(1),4*tickets-remaining)
    return dict(winner=winner,work=spent+6,depth=depth+6,offers=history)


def evaluate(data,values,arm,tickets):
    """Reference scores enter only after scheduling."""
    select = decide((data["exit"],data["c"],data["pc"]),values,arm,tickets)
    answers = np.concatenate((data["counts"],data["pcounts"].reshape(len(data["c"]),-1)),axis=1)
    correct = answers[np.arange(len(answers)),select["winner"]]
    return np.stack((correct,select["work"],select["depth"],select["offers"],select["winner"]),1)
