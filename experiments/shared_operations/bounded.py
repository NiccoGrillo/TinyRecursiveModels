"""Shared-input conditional lookup with two verifiably discrete message channels."""
import itertools
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .run import OUT, SEEDS, Solver, answer, donors, score


def cases(split_seed=7121):
    rng = np.random.default_rng(split_seed)
    perms = list(itertools.permutations(range(4)))
    tables = np.asarray(list(itertools.product(perms, repeat=2)))[rng.permutation(576)]
    queries = np.asarray(list(itertools.product(range(4),range(4),range(2),range(2),range(2))))
    q = np.tile(queries,(576,1))
    parent = np.repeat(np.arange(576),len(queries))
    fields = np.tile(np.repeat([0,1],4),(len(q),1))
    row = np.tile(np.arange(4),(len(q),2))
    order = rng.random(row.shape).argsort(1)
    values = tables[parent].reshape(-1,8)
    address = np.take_along_axis(q[:,:2],fields,1)
    direction = np.take_along_axis(q[:,2:4],fields,1)
    match_row,match_val = row==address,values==address
    features = np.stack((fields,direction,match_row,match_val),-1).astype(np.float32)
    correct = np.where(direction==0,match_row,match_val)
    target = np.stack([np.take_along_axis(correct & (fields==k),order,1) for k in range(2)],1)
    index = np.where(q[:,2:4]==0,q[:,:2],np.take_along_axis(tables[parent].argsort(2),q[:,:2,None],2)[:,:,0])
    ab = np.where(q[:,2:4]==0,np.take_along_axis(tables[parent],index[:,:,None],2)[:,:,0],index)
    features = torch.tensor(np.take_along_axis(features,order[:,:,None],1))
    symbols = torch.tensor(np.take_along_axis(np.stack((row,values),-1),order[:,:,None],1))
    op = q[:,-1]
    return (features,F.one_hot(symbols,4).float(),F.one_hot(torch.tensor(op),2).float(),torch.tensor(answer(ab,op)),
            parent,ab,op,torch.tensor(target)),2*q[:,2]+q[:,3]


class Bounded(Solver):
    def __init__(self,arm):
        super().__init__(arm)
        self.keys = nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,16))
        self.field = nn.Linear(16,2)
        self.temp,self.hard = 1.,False

    def choose(self,scores):
        soft = (scores/self.temp).softmax(-1)
        if not self.hard:
            return soft
        discrete = F.one_hot(soft.argmax(-1),scores.size(-1)).to(soft.dtype)
        return discrete + (soft-soft.detach())

    def read(self,h,symbols,r,query):
        weights = self.choose((h*query).sum(-1))
        field_score = self.field(h)[:,:,r]
        field = self.choose(torch.stack((-field_score,field_score),-1))
        value = (field[:,:,:,None]*symbols).sum(2)
        return (weights[:,:,None]*value).sum(1),weights

    def forward(self,x,symbols,op):
        h = self.keys(x)
        left,w0 = self.read(h,symbols,0,self.roles[0])
        if self.arm=="one":
            right,w1 = left,w0
        else:
            query = self.roles[1]
            if self.arm=="serial":
                query = query + self.update(left)[:,None]
            right,w1 = self.read(h,symbols,1,query)
        reads = torch.stack((left,right),1)
        return self.decode(reads,op), reads,torch.stack((w0,w1),1)


def main():
    torch.set_num_threads(1)
    data,directions = cases()
    x,v,o,y,parent,ab,op,_ = data
    test=parent>=480
    dirs=directions[test]
    n=int(test.sum())
    changed,placebo=np.empty(n,int),np.empty((n,2),int)
    for group in range(4):
        ii=np.flatnonzero(dirs==group)
        a,b=donors(parent[test][ii],ab[test][ii],op[test][ii])
        changed[ii],placebo[ii]=ii[a],ii[b]
    raw=dict(parent=parent[test],ab=ab[test],op=op[test],direction=dirs,donor=changed,placebo=placebo)
    results={}
    for arm in ("parallel","serial","one"):
        results[arm]=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(4799+seed)
            model=Bounded(arm)
            optim=torch.optim.Adam(model.parameters(),lr=.005)
            for step in range(3000):
                model.temp=1-.7*min(1,step/1500)
                model.hard=step>=750
                ix=torch.randint(400*128,(128,),generator=rng)
                loss=F.cross_entropy(model(x[ix],v[ix],o[ix])[0],y[ix])
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            with torch.no_grad():
                _,read,_=model(x[test],v[test],o[test])
                assert ((read==0)|(read==1)).all() and (read.sum(-1)==1).all()
            report,rows=score(model,data,changed,placebo)
            report["by_direction"]={k:[float(r[dirs==g].mean()) for g in range(4)] for k,r in rows.items()}
            results[arm].append(dict(seed=seed,**report))
            raw.update({f"{arm}_{seed}_{k}":r for k,r in rows.items()})
            (OUT/"bounded-results.json").write_text(json.dumps(results,indent=2)+"\n")
            print(arm,seed,{k:round(float(r.mean()),3) for k,r in rows.items()},flush=True)
    np.savez_compressed(OUT/"bounded-outcomes.npz",**raw)


if __name__=="__main__":
    main()
