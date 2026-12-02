"""Infer opaque operand classes using only controlled variation of fit endpoint labels."""
import argparse
import itertools
import json
import numpy as np
import torch
from .bounded import cases
from .credit import Marginal
from .run import OUT, SEEDS, donors, score


def classes(seed, y, shuffle=False):
    pairs=np.asarray(list(itertools.product(range(24),repeat=2)))[np.random.default_rng(seed).permutation(576)][:400]
    labels=y[:400*128].reshape(400,4,4,2,2,2).numpy()
    q=np.asarray(list(itertools.product(range(4),range(4),range(2),range(2),range(2))))
    targets=[]
    rng=np.random.default_rng(339)
    for k in range(2):
        signatures={}
        for i,(a,b) in enumerate(pairs):
            if (a,b)[1-k]!=0:
                continue
            for addr,flag in itertools.product(range(4),range(2)):
                pattern=labels[i,addr,:,flag,0,:] if k==0 else labels[i,:,addr,0,flag,:]
                signatures[(int((a,b)[k]),addr,flag)]=tuple(pattern.flatten())
        catalog=sorted(set(signatures.values()))
        assert len(catalog)==4
        keys=sorted(signatures)
        codes=np.array([catalog.index(signatures[key]) for key in keys])
        if shuffle:
            rng.shuffle(codes)
        lookup=np.full((24,4,2),-1)
        for key,code in zip(keys,codes):
            lookup[key]=code
        targets.append(lookup[pairs[:,k,None],q[None,:,k],q[None,:,k+2]].reshape(-1))
    return torch.tensor(np.stack(targets,1))


PERM=torch.tensor(list(itertools.permutations(range(4))))


def signature_loss(z,t):
    # Find the cheapest bijection using a small class-by-symbol cost matrix.
    costs=[]
    for k in (0,1):
        mask=t[:,k]>=0
        if not mask.any():
            raise ValueError("No reference-linked examples in the batch")
        labels=torch.nn.functional.one_hot(t[mask,k],4).float()
        mat=torch.einsum("bc,brs->rcs",labels,-z[mask].clamp_min(1e-15).log())/mask.sum()
        costs.append(mat[:,torch.arange(4),PERM].sum(-1).min(1).values)
    return torch.minimum(costs[0][0]+costs[1][1],costs[0][1]+costs[1][0])/2


def fit_grouped(seed, x, v, o, y, t):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+301)
    m=Marginal();optim=torch.optim.Adam(m.parameters(),lr=.01)
    for step in range(2200):
        i=rng.integers(400*128,size=128)
        rng.random(128);rng.integers(16,size=128)  # preserve endpoint-control batch sequence
        m.temp=1-.6*min(step/1500,1)
        z,_=m.encode(x[i],v[i])
        term=m.expected_loss(z[:,0],z[:,1],o[i].argmax(1),y[i])
        loss=term+signature_loss(z,t[i])
        optim.zero_grad(set_to_none=True);loss.backward();optim.step()
    m.hard=True
    return m


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",type=int,required=True)
    p.add_argument("--arm",choices=("grouped","shuffled"),required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    data,direction=cases(args.split)
    x,v,o,y,parent,ab,op,_=data
    t=classes(args.split,y,args.arm=="shuffled")
    test=parent>=480
    changed=np.empty(test.sum(),int);placebo=np.empty((test.sum(),2),int)
    for g in range(4):
        ii=np.flatnonzero(direction[test]==g)
        d,pb=donors(parent[test][ii],ab[test][ii],op[test][ii])
        changed[ii],placebo[ii]=ii[d],ii[pb]
    results=[]
    raw=dict(parent=parent[test],direction=direction[test],donor=changed,placebo=placebo)
    for seed in SEEDS:
        m = fit_grouped(seed, x, v, o, y, t)
        with torch.no_grad():
            _,msg,_=m(x[test],v[test],o[test])
            assert ((msg==0)|(msg==1)).all() and (msg.sum(-1)==1).all()
        report,rows=score(m,data,changed,placebo)
        report["by_direction"]={k:[float(r[direction[test]==g].mean()) for g in range(4)] for k,r in rows.items()}
        results.append(dict(seed=seed,reference_coverage=(t>=0).float().mean(0).tolist(),**report))
        raw.update({f"{seed}_{k}":r for k,r in rows.items()})
        print(args.split,args.arm,seed,[round(v["rate"],3) for v in report["metrics"].values()],flush=True)
    stem=f"signature-{args.split}-{args.arm}"
    (OUT/(stem+".json")).write_text(json.dumps(results,indent=2)+"\n")
    np.savez_compressed(OUT/(stem+".npz"),**raw)


if __name__=="__main__":
    main()
