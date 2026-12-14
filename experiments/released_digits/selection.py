"""Post hoc localization of the failed comparison using only archived choices and labels."""
import json

import numpy as np

from .policy_report import DRAWS, FILES, SITES, contrast, load, membership, split_early


def paired_rows(pool, eligible, difference):
    """Average eligible seed-history rows, resampling pools, not rows or seeds."""
    assert eligible.shape == difference.shape
    totals = np.bincount(pool, weights=np.where(eligible, difference, 0).sum(0), minlength=192)
    counts = np.bincount(pool, weights=eligible.sum(0), minlength=192)
    num = np.einsum("ij,j->i", DRAWS, totals)
    den = np.einsum("ij,j->i", DRAWS, counts)
    return dict(n=int(counts.sum()), pp=float(100*totals.sum()/counts.sum()),
                ci=np.quantile(100*num[den>0]/den[den>0], [.025, .975]).tolist())


def diagnose(r):
    ids = np.asarray(r["index"])
    pools = ids//64
    row = np.arange(len(ids))
    free = ~np.asarray(r["prior"], bool)
    y = np.asarray(r["outcome"], int)
    covered = np.asarray(r["covered"], bool)
    offers = np.asarray(r["included"], bool)[:, SITES].all(2)
    moves = split_early(r["moves"])
    actions = {k:np.array([v["action"] for v in m]) for k,m in moves.items()}
    paired = {k:np.array([v["orientation"] for v in m]) for k,m in moves.items()}
    a = actions["joint"]
    possible = covered.any(1) & free
    found = covered[row,a] & free
    exact = y[row,a,0].astype(bool)
    assert not (exact & ~found & free).any()
    # Among actions that release no exact grid, do later saved answers depend
    # on the initial action? A spread at any horizon is sufficient.
    spread = (np.where(covered[:,:,None], -1, y).max(1) >
              np.where(covered[:,:,None], 2, y).min(1)).any(1)
    retention = dict(available=int(possible.sum()), found=found.sum(1).tolist(),
        missed_all=int((possible & ~found.any(0)).sum()), dropped=(found & ~exact).sum(1).tolist(),
        exact_actions=int(covered[free].sum()), held=int((covered & y[:,:,0].astype(bool))[free].sum()),
        exceptions=ids[spread].tolist(), decreases=int((np.diff(y,axis=2)<0).any(2).sum()))
    rewards = y.sum(2)
    diff = rewards[row,a]-rewards[row,actions["cross"]]
    flip = dict(changed=int((a!=actions["cross"]).sum()), total=int(a.size),
                wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    pairs = rewards[:,4:].reshape(len(row),6,2)
    gap = pairs[:,:,1]-pairs[:,:,0]
    value = (2*paired["joint"]-1)*gap[None]
    net = (paired["joint"]-paired["cross"])*gap[None]
    orient = dict(distinct=int(np.count_nonzero(gap[free])), pairs=int(gap[free].size),
        oracle_pp=float(100*np.abs(gap[free]).mean()/6),
        wins=int((value[:,free]>0).sum()), losses=int((value[:,free]<0).sum()),
        changed=int((paired["joint"][:,free]!=paired["cross"][:,free]).sum()),
        total=int(value[:,free].size), cross_wins=int((net[:,free]>0).sum()),
        cross_losses=int((net[:,free]<0).sum()))
    # These are shortlist memberships. The records do not reveal which rank is right.
    pick = {k:((x-4)//2).clip(min=0) for k,x in actions.items()}
    both = offers[row,pick["joint"]]
    mask = (a>=4) & free
    site_return = pairs.mean(2)/3
    sites = dict(joint=int(both[mask].sum()), uniform=float(offers.mean(1)[np.where(mask)[1]].mean()),
        inclusion=paired_rows(pools,mask,both-offers.mean(1)),
        utility=paired_rows(pools,mask,site_return[row,pick["joint"]]-site_return.mean(1)))
    for k in ("parent","cross","impact","unordered","add"):
        overlap = mask & (actions[k]>=4)
        other = offers[row,pick[k]]
        sites[k] = dict(joint=int(both[overlap].sum()), rival=int(other[overlap].sum()),
                        **paired_rows(pools,overlap,both.astype(float)-other))
    # Partition the total opportunity *over a fair orientation*, using all
    # no-prior pairs as denominator so contributions add up exactly.
    ntrue = np.asarray(r["included"], bool)[:, SITES].sum(2)
    orient["by_inclusion"] = []
    for count in range(3):
        keep = (ntrue==count) & free[:,None]
        orient["by_inclusion"].append(dict(correct_lists=count, pairs=int(keep.sum()),
            unequal=int(np.count_nonzero(gap[keep])),
            contribution_pp=float(100*np.abs(gap[keep]).sum()/(6*gap[free].size))))
    fixed = [contrast(pools,(rewards[row,a]-rewards[:,k])/3) for k in range(16)]
    names = membership()["test"]
    examples = {}
    for i in [3,405]:
        pos, = np.flatnonzero(ids==i)
        assert free[pos]
        examples[str(i)] = dict(id=names[i],exact_release=np.flatnonzero(covered[pos]).tolist(),
                   success=y[pos].tolist(),actions={k:actions[k][:,pos].tolist() for k in actions})
    return dict(retention=retention, flip=flip, orientation=orient, sites=sites,
                joint_minus_fixed=fixed, examples=examples)


if __name__=="__main__":
    result = diagnose(load()[0])
    (FILES/"selection.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for key in ("retention","flip","orientation","sites"):
        print(key,result[key])
