"""Post-result diagnostics. Only the same registered 256 development boards are opened."""
import argparse
import collections
import csv
import json
from pathlib import Path

import torch

from .study import Engine, HERE, SEEDS, split_data


UNITS = [[9*r+c for c in range(9)] for r in range(9)]
UNITS += [[9*r+c for r in range(9)] for c in range(9)]
UNITS += [[9*(r+i)+c+j for i in range(3) for j in range(3)] for r in (0,3,6) for c in (0,3,6)]
PEERS = [set().union(*(u for u in UNITS if i in u))-{i} for i in range(81)]


def singles(x):
    """Synchronous naked/hidden singles from supplied clues; no search or labels."""
    z = list(x)
    rounds = 0
    while 0 in z:
        candidates = {i:set(range(1,10))-{z[j] for j in PEERS[i]} for i in range(81) if z[i]==0}
        assert all(candidates.values())
        fills = {i:next(iter(ds)) for i,ds in candidates.items() if len(ds)==1}
        for unit in UNITS:
            for d in set(range(1,10))-{z[i] for i in unit}:
                possible = [i for i in unit if d in candidates.get(i,())]
                assert len(possible)>0
                if len(possible)==1:
                    i = possible[0]
                    assert fills.get(i,d)==d
                    fills[i] = d
        if not fills:
            break
        for i,d in fills.items():
            z[i]=d
        rounds+=1
    return z,rounds


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","cohort","prior","weights"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    _,(x,y),ids,_=split_data(args.data,args.cohort,args.prior)
    rows=list(csv.DictReader((HERE/"results/rows.csv").open()))
    learned={r["id"] for r in rows if int(r["final"])==0}
    symbolic=set()
    cases=[]
    for grid,label,i in zip(x.tolist(),(y+1).tolist(),ids):
        completion,rounds=singles(grid)
        assert all(d==0 or d==goal for d,goal in zip(completion,label))
        if completion==label: symbolic.add(i)
        if i in learned: cases.append(dict(id=i,blanks=grid.count(0),singles_rounds=rounds,singles_exact=completion==label))
    counts=[]
    for seed in SEEDS:
        for mode in ("case","serial"):
            torch.manual_seed(seed)
            model=Engine()
            before={k:v.clone() for k,v in model.named_parameters()}
            untrained=[]
            for a,b in zip(x.split(16),y.split(16)):
                untrained.extend((model(a,mode)["final"].argmax(-1)==b).all(1).tolist())
            untrained_ids={k for k,v in zip(ids,untrained) if v}
            model.load_state_dict(torch.load(args.weights/f"{mode}-{seed}.pt",map_location="cpu",weights_only=True))
            moved={k:float((v-before[k]).norm()) for k,v in model.named_parameters()}
            assert min(moved.values())>0
            same=0
            no_clamp_diff=0
            delta_blank=0
            for start in range(0,len(ids),16):
                a,b=x[start:start+16],y[start:start+16]
                pred=model(a,mode)["final"].argmax(-1)
                got=(pred==b).all(1).tolist()
                assert got==[i in learned for i in ids[start:start+16]]
                if mode=="case":
                    ctrl=model(a,mode,"no_clamp")["final"].argmax(-1)
                    no_clamp_diff+=int((pred!=ctrl).any(1).sum())
                    delta_blank+=int((((pred==b).int()-(ctrl==b).int())*(a==0)).sum())
                same+=int(((pred==a-1)|(a==0)).all(1).sum())
            counts.append(dict(seed=seed,mode=mode,untrained_exact=len(untrained_ids),
                 untrained_overlap=len(untrained_ids&learned), min_tensor_movement=min(moved.values()),
                 retained_all_clues=same, no_clamp_changed_boards=no_clamp_diff if mode=="case" else None,
                 no_clamp_net_blank_correct_gained=delta_blank if mode=="case" else None))
    out=dict(singleton_solver_exact=len(symbolic), learned_exact=len(learned),overlap=len(symbolic&learned),
             examples=cases,runs=counts,blank_counts=dict(collections.Counter((x==0).sum(1).tolist())),
             independent_problem_discordance_upper_one_sided_95=1-.05**(1/256))
    (HERE/"results"/"audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
