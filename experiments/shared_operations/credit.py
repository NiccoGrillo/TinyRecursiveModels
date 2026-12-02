"""Exact credit assignment for a pair of four-symbol channels."""
import argparse
import itertools
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bounded import Bounded, cases
from .run import OUT, SEEDS, answer, donors, score


class Marginal(Bounded):
    def __init__(self):
        super().__init__("parallel")
        del self.decoder
        self.table = nn.Parameter(.05*torch.randn(2,4,4,4))

    def encode(self,x,v):
        h = self.keys(x)
        w = self.choose((h@self.roles.T).transpose(1,2))
        field = self.field(h).transpose(1,2)
        choice = self.choose(torch.stack((-field,field),-1))
        message = (w[:,:,:,None,None]*choice[:,:,:,:,None]*v[:,None]).sum((2,3))
        return message,w

    def decode(self,z,o):
        table = self.table[o.argmax(-1)]
        return (z[:,0,:,None,None]*z[:,1,None,:,None]*table).sum((1,2))

    def forward(self,x,v,o):
        z,w = self.encode(x,v)
        return self.decode(z,o),z,w

    def expected_loss(self,left,right,op,y):
        # Conditional loss for each of the 16 allowed joint categorical messages.
        cost = -self.table.log_softmax(-1).permute(0,3,1,2)[op,y]
        return (left[:,:,None]*right[:,None,:]*cost).sum((1,2)).mean()


def partners(seed):
    pairs=np.asarray(list(itertools.product(range(24),repeat=2)))[np.random.default_rng(seed).permutation(576)][:400]
    allowed=set(map(tuple,pairs))
    # Both hybrid identities must also belong to the fit split.
    return [np.asarray([j for j,(u,v) in enumerate(pairs) if a!=u and b!=v and
                       (a,v) in allowed and (u,b) in allowed]) for a,b in pairs]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",type=int,choices=(7121,9457),required=True)
    p.add_argument("--arm",choices=("endpoint","crossed","equal_labels"),required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    data,direction=cases(args.split)
    x,v,o,y,parent,ab,op,_=data
    test=parent>=480
    ids=np.arange(test.sum())
    changed=np.empty(len(ids),int)
    placebo=np.empty((len(ids),2),int)
    for g in range(4):
        ii=ids[direction[test]==g]
        a,b=donors(parent[test][ii],ab[test][ii],op[test][ii])
        changed[ii],placebo[ii]=ii[a],ii[b]
    options=partners(args.split)
    results=[]
    raw=dict(parent=parent[test],ab=ab[test],op=op[test],dirs=direction[test],donor=changed,placebo=placebo)
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed+301)
        m=Marginal()
        optim=torch.optim.Adam(m.parameters(),lr=.01)
        for step in range(2200):
            i=rng.integers(400*128,size=128)
            # Eight contiguous flag/operation combinations for each address pair.
            jp=np.array([v0[int(u*len(v0))] for v0,u in zip((options[k] for k in i//128),rng.random(128))])
            j=jp*128+8*rng.integers(16,size=128)+i%8
            m.temp=1-.6*min(step/1500,1)
            z,_=m.encode(x[i],v[i])
            cmd=torch.as_tensor(op[i])
            loss=m.expected_loss(z[:,0],z[:,1],cmd,y[i])
            if args.arm!="endpoint":
                pair_targets=[torch.as_tensor(answer(np.stack((ab[l,0],ab[r,1]),1),op[i])) for l,r in ((i,j),(j,i))]
                if args.arm=="crossed":
                    other,_=m.encode(x[j],v[j])
                    losses=[m.expected_loss(z[:,0],other[:,1],cmd,t)+m.expected_loss(other[:,0],z[:,1],cmd,u)
                            for t,u in (pair_targets,pair_targets[::-1])]
                    aux=torch.minimum(*losses)
                else:
                    aux=0
                    for (l,r),target in zip(((i,j),(j,i)),pair_targets):
                        parts=[]
                        for source in (x,v):
                            parts.append(torch.cat([source[ix][x[ix,:,0]==k].reshape(128,4,*source.shape[2:])
                                                    for k,ix in enumerate((l,r))],1))
                        hybrid,_=m.encode(*parts)
                        aux=aux+m.expected_loss(hybrid[:,0],hybrid[:,1],cmd,target)
                loss=(loss+aux)/3
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        m.hard=True
        report,rows=score(m,data,changed,placebo)
        with torch.no_grad():
            _,msgs,_=m(x[test],v[test],o[test])
            assert ((msgs==0)|(msgs==1)).all() and (msgs.sum(-1)==1).all()
        report["by_direction"]={k:[float(r[direction[test]==g].mean()) for g in range(4)] for k,r in rows.items()}
        results.append(dict(seed=seed,**report))
        raw.update({f"{seed}_{k}":v0 for k,v0 in rows.items()})
        print(args.split,args.arm,seed,[round(k['rate'],3) for k in report['metrics'].values()],flush=True)
    stem=f"credit-{args.split}-{args.arm}"
    (OUT/(stem+".json")).write_text(json.dumps(results,indent=2)+"\n")
    np.savez_compressed(OUT/(stem+".npz"),**raw)


if __name__=="__main__":
    main()
