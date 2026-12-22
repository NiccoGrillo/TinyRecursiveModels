"""Exploratory cross-draw persistence of Maze-Hard role differences.

Read only the verified C8 per-slot grades on Isambard. No model selection or
additional calls to the solver. Also usable on the first four C9 policies.
"""
from pathlib import Path
import hashlib
import json
import numpy as np


JOB = "9851709"
RECEIPTS = "155c77b7218ef6b20568c85e23dfd0fa81314125c862531db44c0624412e529d"


def check(ok):
    if not ok:
        raise ValueError("invalid repeat comparison")


def resample(values):
    """Paired layout mean. Histogram bootstrap keeps all draws of a maze together."""
    support, counts = np.unique(values,return_counts=True)
    if len(support)==1:
        return None
    samples = np.random.default_rng(2145307).multinomial(len(values),counts/len(values),size=50000)
    return np.quantile((samples*support).sum(1)/len(values),[.025,.975]).round(6).tolist()


def persistence(a,b):
    """Boolean four-start successes, [maze, draw, first or second half]."""
    check(a.dtype==b.dtype==np.bool_ and a.ndim==3 and a.shape==b.shape and a.shape[1:]==(3,2))
    # For one panel the gain of (AB+BA)/2 over (AA+BB)/2 is d_left*d_right/2.
    d = a.astype(np.int16)-b
    actual = 50*(d[:,:,0]*d[:,:,1]).mean(1)
    # Pair ONLY different draws (three pairs of draws x four possible pairs of halves).
    totals = d.sum(-1)
    cross = 50*sum(totals[:,i]*totals[:,j] for i,j in ((0,1),(0,2),(1,2)))/12
    out = dict(n=len(a),observed_mix_vs_average_pp=round(float(actual.mean()),6),
               cross_draw_pp=round(float(cross.mean()),6),paired_ci95_pp=resample(cross))
    for label,sign in (("A_only",1),("B_only",-1)):
        mask = d==sign
        later = {}
        # Each qualifying four-slot comparison has four held-out groups,
        # two per other draw. These reuses do not supply independent layouts.
        for key,z in (("A",a),("B",b)):
            fresh = z.sum((1,2))[:,None,None]-z.sum(2)[:,:,None]
            later[key] = int((fresh*mask).sum())
        out[label] = dict(layouts=int(mask.any((1,2)).sum()),events=int(mask.sum()),
                          fresh_comparisons=int(4*mask.sum()),successes=later)
    return out


def describe(f,picks):
    """Slot correctness [maze, draw, AA/AB/BA/BB, slot, metric] and reader index."""
    check(f.shape==(1000,3,4,8,3) and f.dtype==np.bool_
          and picks.shape==f.shape[:3] and picks.dtype==np.uint8 and picks.max()<8
          and not (f[..., :-1] & ~f[...,1:]).any())
    for i,j in ((1,0),(2,3)):
        check(np.array_equal(f[:,:,i,:4],f[:,:,j,:4]) and
              np.array_equal(f[:,:,i,4:],f[:,:,3-j,4:]))
    result={}
    for m,key in enumerate(("exact","strict")):
        groups=f[...,m].reshape(1000,3,4,2,4).any(-1)
        available=groups.any(-1)
        result[key]=persistence(groups[:,:,0],groups[:,:,3])
        raw=available[:,:,1:3].mean()-available[:,:,(0,3)].mean()
        check(abs(raw*100-result[key]["observed_mix_vs_average_pp"])<1e-6)
    picked=np.take_along_axis(f,picks[...,None,None],axis=3).squeeze(3)[:,:,1:3]
    missed=f[:,:,1:3,:,0].any(-1) & ~picked[...,0]
    result["missed_exact"]=dict(total=int(missed.sum()),
                                valid_alternative=int((missed & picked[...,1]).sum()),
                                strict_failure=int((missed & ~picked[...,1]).sum()))
    return result


def audit(folder):
    receipt=folder/"receipts.sha256"
    check(folder.name==JOB and hashlib.sha256(receipt.read_bytes()).hexdigest()==RECEIPTS)
    hashes={name:digest for digest,name in map(str.split,receipt.read_text().splitlines())}
    result=dict(exploratory=True,job=JOB,receipts=RECEIPTS,draws=3,bootstrap=50000,
                unit="maze",seed=2145307)
    for name in ("split_pair","split_mean"):
        flags,picks=[],[]
        for r in range(3):
            path=folder/("grade-{}-{}.npz".format(name,r))
            check(hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name])
            with np.load(path,allow_pickle=False) as g:
                flags.append(g["flags"])
                picks.append(g["choices"][:,:,0])
        result[name]=describe(np.stack(flags,1),np.stack(picks,1))
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path("c8/jobs")/JOB),indent=2,allow_nan=False))
