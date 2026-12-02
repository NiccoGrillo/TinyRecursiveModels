"""Endpoint-trained reads with exhaustive shared-input arithmetic counterfactuals."""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).parent
SEEDS = (17, 43, 107)


def answer(ab, op):
    return (ab[:, 0] + (1 - 2 * op) * ab[:, 1]) % 4


def dataset():
    rng = np.random.default_rng(7121)
    tables = list(itertools.permutations(range(4)))
    pairs = np.asarray(list(itertools.product(tables, repeat=2)))
    pairs = pairs[rng.permutation(len(pairs))]
    queries = np.asarray(list(itertools.product(range(4), range(4), range(2))))
    q = np.tile(queries, (len(pairs), 1))
    parent = np.repeat(np.arange(len(pairs)), len(queries))
    ab = np.column_stack([pairs[parent, k, q[:, k]] for k in range(2)])
    fields = np.tile(np.repeat([0, 1], 4), (len(q), 1))
    row = np.tile(np.arange(4), (len(q), 2))
    order = rng.random(row.shape).argsort(axis=1)
    match = (row == np.take_along_axis(q[:, :2], fields, axis=1))
    target = np.stack([np.take_along_axis(match & (fields == k), order, 1) for k in range(2)], axis=1)
    # A generic record equality feature and source-ID feature, with no lane-specific mask.
    feats = np.stack([fields, match, fields * match], axis=-1).astype(np.float32)
    feats = np.take_along_axis(feats, order[:, :, None], 1)
    values = np.take_along_axis(pairs[parent].reshape(-1, 8), order, 1)
    return (torch.tensor(feats), F.one_hot(torch.tensor(values), 4).float(),
            F.one_hot(torch.tensor(q[:, 2]), 2).float(), torch.tensor(answer(ab,q[:, 2])),
            parent, ab, q[:, 2], torch.tensor(target))


class Solver(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.keys = nn.Linear(3, 16)
        self.roles = nn.Parameter(torch.randn(2, 16) * .3)
        self.update = nn.Linear(4, 16, bias=False) if arm == "serial" else None
        self.decoder = nn.Sequential(nn.Linear(10, 96), nn.GELU(), nn.Linear(96, 4))

    def forward(self, keys, values, op):
        keys = self.keys(keys).tanh()
        scores = keys @ self.roles.T
        weights = scores.transpose(1, 2).softmax(-1)
        reads = weights @ values
        if self.arm == "serial":
            query = self.roles[1] + self.update(reads[:, 0])
            right = (keys * query[:, None]).sum(-1).softmax(-1)
            weights = torch.stack((weights[:, 0], right), 1)
            reads = weights @ values
        if self.arm == "one":
            reads = reads[:, :1].expand(-1, 2, -1)
        return self.decode(reads, op), reads, weights

    def decode(self, reads, op):
        return self.decoder(torch.cat((reads.reshape(len(op), 8), op), 1))


def donors(parent, ab, op):
    # Match on operation; stratify the deterministic random donor draw by factor values.
    rng = np.random.default_rng(10294)
    pools = {(a,b,o): np.flatnonzero((ab[:,0]==a)&(ab[:,1]==b)&(op==o))
             for a,b,o in itertools.product(range(4),range(4),range(2))}
    def pick(i, cells):
        candidates = np.concatenate([pools[c] for c in cells])
        candidates = candidates[parent[candidates]!=parent[i]]
        return int(rng.choice(candidates))
    changed, placebo = [], []
    for i, ((a,b), o) in enumerate(zip(ab,op)):
        sign = 1-2*o
        cells = [(u,v,o) for u,v in itertools.product(range(4), repeat=2)
                 if len({(a+sign*b)%4,(u+sign*v)%4,(u+sign*b)%4,(a+sign*v)%4})==4]
        changed.append(pick(i,cells))
        placebo.append([pick(i,[(a,v,o) for v in range(4) if v!=b]),
                        pick(i,[(u,b,o) for u in range(4) if u!=a])])
    return np.asarray(changed), np.asarray(placebo)


@torch.no_grad()
def score(model, data, donor, placebo, role=None):
    x,v,o,y,parent,ab,op,target = data
    cal = (parent>=400)&(parent<480)
    test = parent>=480
    if role is None:
        _,_,w = model(x[cal],v[cal],o[cal])
        mass = torch.einsum("nrt,nkt->rk",w,target[cal].float())
        role = (0,1) if mass.trace()>=mass.flip(1).trace() else (1,0)
    pred,reads,w = model(x[test],v[test],o[test])
    o,y,ab,op = o[test],y[test],ab[test],op[test]
    def decode(z):
        return model.decode(z,o).argmax(1).numpy()
    rows = {"exact":pred.argmax(1).numpy()==y.numpy()}
    for k,reader in enumerate(role):
        hybrid = ab.copy()
        hybrid[:,k] = ab[donor,k]
        z = reads.clone()
        z[:,reader] = reads[donor,reader]
        rows["patch_"+"AB"[k]] = decode(z)==answer(hybrid,op)
        z[:,reader] = reads[placebo[:,k],reader]
        rows["placebo_"+"AB"[k]] = decode(z)==y.numpy()
    rows["both"] = decode(reads[donor])==answer(ab[donor],op)
    idx = np.random.default_rng(8117).integers(96,size=(5000,96))
    results = {}
    for k,correct in rows.items():
        groups = correct.reshape(96,-1).mean(1)
        results[k] = dict(correct=int(correct.sum()), rate=float(groups.mean()),
                          interval=np.quantile(groups[idx].mean(1),[.025,.975]).tolist())
    attention=[float((w[:,r]*target[test,k]).sum(1).mean()) for k,r in enumerate(role)]
    return dict(reader_for_A_B=role, addressed_attention=attention, metrics=results),rows


def main():
    torch.set_num_threads(1)
    data=dataset()
    x,v,o,y,parent,ab,op,_=data
    test=parent>=480
    donor,placebo=donors(parent[test],ab[test],op[test])
    raw=dict(parent=parent[test],ab=ab[test],op=op[test],donor=donor,placebo=placebo)
    results={}
    for arm in ("parallel","serial","one"):
        results[arm]=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(4799+seed)
            model=Solver(arm)
            opt=torch.optim.Adam(model.parameters(),lr=.005)
            for step in range(1600):
                ix=torch.randint(400*32,(128,),generator=rng)
                logits,_,_=model(x[ix],v[ix],o[ix])
                loss=F.cross_entropy(logits,y[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            report,rows=score(model,data,donor,placebo)
            results[arm].append(dict(seed=seed,**report))
            raw.update({f"{arm}_{seed}_{k}":r for k,r in rows.items()})
            print(arm,seed,[round(v["rate"],3) for v in report["metrics"].values()],flush=True)
    (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    np.savez_compressed(OUT/"outcomes.npz",**raw)


if __name__=="__main__":
    main()
