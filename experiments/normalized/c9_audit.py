"""Post hoc C9 checks on verified grids. Run from the normalized Isambard root.

The cross-draw diagnostic follows C9_RUN.md. The virtual mixes of a full
original EBR and one C9 role are exploratory. They compare availability only
and would require two separately trained solvers. No reader is invoked.
"""
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import c8_audit as saved, c8_repeat as repeat
else:
    import c8_audit as saved
    import c8_repeat as repeat


JOB = "9870774"
AGG = "136154305a07af64e2af37a35005c647f88e5ff097e62d08d056e1c777319018"
RECEIPTS = "4400cac8708db49206824aa96e3350d36d1fcc9371842da797eee871f6ab247e"
SEEDS = ("17", "53", "107")
check, sha = saved.check, saved.sha


def compare(flags, picks):
    """First five schedules [maze, draw, policy, slot, metric]."""
    check(flags.shape==(1000,3,5,8,3) and flags.dtype==np.bool_
          and picks.shape==(1000,3,5,3) and picks.dtype==np.uint8 and picks.max()<8
          and not (flags[...,:-1] & ~flags[...,1:]).any())
    fresh = repeat.describe(flags[:,:,:4],picks[:,:,:4,0])
    original = flags[:,:,4]
    mixes = []
    per_slot = {"original":original.mean((0,1,2))}
    for name,i in (("A",0),("B",3)):
        role = flags[:,:,i]
        per_slot[name] = role.mean((0,1,2))
        for left,right in ((original,role),(role,original)):
            mixes.append(left[:,:,:4].any(2) | right[:,:,4:].any(2))
    virtual = np.stack(mixes)
    # Pooled rates include both orders and both possible roles, no role selection.
    mixed = flags[:,:,1:3]
    selected = np.take_along_axis(mixed,picks[:,:,1:3,...,None],axis=3)
    return dict(persistence=fresh, per_attempt_pct={k:(100*v).round(6).tolist()
                for k,v in per_slot.items()},
                mixed_returns=selected.sum((0,1,2)).tolist(),
                original_plus_role_counts=virtual.sum((1,2)).tolist()),virtual


def audit(root):
    folder = root/"c9"/"jobs"/JOB
    check(sha(folder/"receipts.sha256")==RECEIPTS and sha(folder/"aggregate.json")==AGG)
    h = {k:v for v,k in map(str.split,(folder/"receipts.sha256").read_text().splitlines())}
    agg = json.loads((folder/"aggregate.json").read_text())
    x,y = saved.test_grids(root/"evaluate/data/test.csv")
    check(agg["diagnostic_raw_reproduced"] and agg["matches_mix1_counts"]
          and agg["deployment"]["test"]==saved.TEST and agg["deployment"]["job"]==JOB)
    out = dict(job=JOB,receipts=RECEIPTS,aggregate=AGG,test=saved.TEST,exploratory=True,
               metrics=["exact","strict","shortest"], readers=["raw","constant","aligned"],
               virtual_orders=["original-A","A-original","original-B","B-original"],by_seed={})
    virtual,actual = [],[]
    for seed in SEEDS:
        damage,entries,grades,readers = {},[],[],[]
        for r in range(3):
            file = seed+"-"+str(r)+".npz"
            for f in (file,"grade-"+file):
                check(sha(folder/f)==h[f])
            with np.load(folder/file,allow_pickle=False) as z:
                grids,energy,choices = z["grids"],z["energy"],z["choices"]
                check(z["policies"].tolist()[:5]==["aa","ab","ba","bb","original"])
            with np.load(folder/("grade-"+file),allow_pickle=False) as z:
                flags,picks = z["flags"],z["picks"]
                check(np.array_equal(choices,z["choices"]) and np.array_equal(choices[:,:,0],picks[:,:,0]))
            check(np.array_equal(flags[...,0],(grids==y[:,None,None]).all(-1)))
            entries.append(saved.role_rows(grids[:,1:3],energy[:,1:3],choices[:,1:3,0],flags[:,1:3]))
            for i,k in enumerate(("aa","mix","mix","bb","original")):
                c = saved.corruption(x,grids[:,i],flags[:,i],choices[:,i,0])
                group = damage.setdefault(k,{})
                for a,b in c.items():
                    group[a] = group.get(a,0)+b
            grades.append(flags[:,:5])
            readers.append(picks[:,:5])
        f = np.stack(grades,1)
        result,panels = compare(f,np.stack(readers,1))
        check(result["mixed_returns"][0]==agg["by_seed"][seed]["mix"]["correct"]["local"])
        out["by_seed"][seed] = dict(result,damage=damage,preference=saved.preference(entries))
        virtual.append(panels)
        actual.append(f[:,:,1:3].any(3))
    # Compare both sides as per-layout averages. Layouts are the units resampled.
    proposed = np.stack(virtual).mean((0,1,3))
    observed = np.stack(actual).mean((0,2,3))
    diff = 100*(proposed-observed)
    out["virtual"] = dict(available_pct=(proposed.mean(0)*100).round(6).tolist(),
                          vs_mixed_pp=diff.mean(0).round(6).tolist(),
                          paired_ci95_pp=[repeat.resample(d) for d in diff.T])
    return out


if __name__=="__main__":
    print(json.dumps(audit(Path(".")),indent=2,allow_nan=False))
