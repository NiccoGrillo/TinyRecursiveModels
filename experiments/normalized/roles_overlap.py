"""Exploratory C7 and MIX1 overlap audit. Read two authenticated archives, no model or test set."""
import hashlib
import json
from pathlib import Path
import numpy as np


SEEDS = (17,53,107)
STUDIES = (
    ("c7eval","9844006","fc20ca7c1a1f3dd90258e422612f9b0e5ac0aac9ab50444cf62526f7286999f0"),
    ("mix","9834358","fc6c5dbad04a8d995a9fbf879e9ba01c6465d5bf1f122c6f0549a927e75b59c4"),
)


def require(ok):
    if not ok:
        raise ValueError("unmatched predictions or receipts")


def checked(path,digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==digest)
    return path


def load(root,study,i):
    group,job,digest=study
    path=root/group/"jobs"/job
    data=json.loads(checked(path/"aggregate.json",digest).read_text())
    dep=data["deployment"]
    seed=SEEDS[i]
    model,receipt=dep["fits"][i],data["details"][i]
    require(model["seed"]==seed==receipt["seed"] and dep["job"]==job)
    with np.load(checked(path/f"predictions-{seed}.npz",model["bank"]),allow_pickle=False) as p:
        names=p["policies"].tolist()
        require(names==dep["policies"])
        y,e,draws=p["grids"],p["energy"],p["draws"]
        pick=p["choice"] if group=="c7eval" else p["choices"][:,:,0]
    with np.load(checked(path/f"outcomes-{seed}.npz",receipt["outcomes"]),allow_pickle=False) as p:
        flags=p["flags"]
        require(np.array_equal(pick,p["choice"] if group=="c7eval" else p["choices"][:,:,0]))
    require(y.shape==(1000,len(names),8,900) and e.shape==y.shape[:3]
            and flags.shape==(*e.shape,3) and pick.shape==e.shape[:2] and pick.max()<8)
    return (model["solver"],model["local"],dep["test"],draws.tolist()), {
        name:(y[:,j],e[:,j],flags[:,j],pick[:,j]) for j,name in enumerate(names)}


def compare(base,other):
    y,e,f,pick=base
    z,h,g,take=other
    require(all(np.array_equal(a[:,:4],b[:,:4]) for a,b in ((y,z),(e,h),(f,g))))
    require(np.array_equal(f[(y==z).all(-1)],g[(y==z).all(-1)]))
    rows=np.arange(len(y))
    changed=(y[:,4:]!=z[:,4:]).any(-1)
    novel=np.ones_like(changed)
    for j in range(8):
        novel &= (z[:,4:]!=y[:,j:j+1]).any(-1)
    newset=novel.any(1)
    ans=(y[rows,pick]!=z[rows,take]).any(-1)
    result=dict(panels=len(y),slots=int(changed.size),slots_changed=int(changed.sum()),
                panels_changed=int(changed.any(1).sum()),returned_changed=int(ans.sum()),
                returned_changed_identical_grids=int((ans & ~changed.any(1)).sum()),
                new_grid=int(newset.sum()),slots_energy_changed=int((e[:,4:]!=h[:,4:]).sum()))
    for k,key in enumerate(("exact","strict")):
        first_miss=~f[:,:4,k].any(1)
        a,b=f[:,:,k].any(1),g[:,:,k].any(1)
        require(not ((b & ~a) & ~newset).any())
        result[key]=dict(first_four_missed=int(first_miss.sum()),
                         new_grid_after_miss=int((first_miss & newset).sum()),
                         original_eight_missed=int((~a).sum()),
                         new_grid_after_eight_missed=int((newset & ~a).sum()),
                         gained=int((b & ~a).sum()),lost=int((a & ~b).sum()),
                         gained_returned=int((~a & g[rows,take,k]).sum()),
                         gains=int((~f[rows,pick,k] & g[rows,take,k]).sum()),
                         losses=int((f[rows,pick,k] & ~g[rows,take,k]).sum()))
    return result


def sums(records):
    return {k:sums([r[k] for r in records]) if isinstance(value,dict) else sum(r[k] for r in records)
            for k,value in records[0].items()}


def audit(root):
    per_seed=[]
    for i,seed in enumerate(SEEDS):
        left,c=load(root,STUDIES[0],i)
        right,m=load(root,STUDIES[1],i)
        require(left==right and all(np.array_equal(a,b) for a,b in zip(c["base"],m["split"])))
        tests={name:compare(c["base"],c[name]) for name in ("targeted","ordinary","shuffled")}
        tests["two_solvers"]=sums([compare(c["base"],m[name]) for name in ("mix_fwd","mix_rev")])
        tests["targeted_vs_ordinary"]=compare(c["ordinary"],c["targeted"])
        per_seed.append(dict(seed=seed,tests=tests))
    return dict(exploratory=True,sources=STUDIES,matched_baseline=True,by_seed=per_seed,
                totals=sums([v["tests"] for v in per_seed]),
                units="A panel is a maze, anchor and donor direction where applicable. "
                      "Two solvers pools both donors per anchor. A changed slot differs from the "
                      "same baseline slot. A new grid is absent from all eight baseline attempts. "
                      "Gained and lost concern availability. Gains and losses concern returned answers.")


if __name__=="__main__":
    print(json.dumps(audit(Path(".")),indent=2,allow_nan=False))
