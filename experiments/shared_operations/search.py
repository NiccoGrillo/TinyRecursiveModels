"""Exhaustively fit single- and two-reader programs from ordinary endpoint labels."""
import itertools
import json
import numpy as np
from .bounded import cases
from .run import OUT, answer, donors


def run(seed):
    (features,symbols,_,y,parent,ab,op,_),direction=cases(seed)
    x=features.numpy().astype(int)
    fields=symbols.argmax(-1).numpy()
    y=y.numpy()
    programs=list(itertools.product(range(2),repeat=5))
    outputs=[]
    for source,m0,m1,e0,e1 in programs:
        inv=x[:,:,1]
        match=np.where(np.where(inv,m1,m0),x[:,:,3],x[:,:,2])
        emit=np.where(np.where(inv,e1,e0),fields[:,:,1],fields[:,:,0])
        active=(x[:,:,0]==source)&match.astype(bool)
        assert (active.sum(1)==1).all()
        outputs.append(emit[active])
    n=int((parent<400).sum())
    held=parent>=480
    def choose(pair):
        best=None
        minimum=n+1
        ties=0
        for l,r in itertools.product(range(32),repeat=2) if pair else ((k,k) for k in range(32)):
            code=(op[:n]*16+4*outputs[l][:n]+outputs[r][:n])*4+y[:n]
            hist=np.bincount(code,minlength=128).reshape(2,4,4,4)
            errors=n-hist.max(-1).sum()
            if errors<minimum:
                minimum=int(errors); best=(l,r,hist.argmax(-1)); ties=0
            if errors==minimum:
                ties+=1
        return best,minimum,ties
    best,train_errors,ties=choose(True)
    left,right,decoder=best
    assert programs[left][0]==0 and programs[right][0]==1, "Inspect selected roles before interpreting swaps"
    a,b=outputs[left][held],outputs[right][held]
    cmd,gt,parents,values,flags=op[held],y[held],parent[held],ab[held],direction[held]
    donor=np.empty(len(gt),int); placebo=np.empty((len(gt),2),int)
    for g in range(4):
        ids=np.flatnonzero(flags==g)
        d,p=donors(parents[ids],values[ids],cmd[ids])
        donor[ids],placebo[ids]=ids[d],ids[p]
    h0,h1=values.copy(),values.copy()
    h0[:,0]=values[donor,0];h1[:,1]=values[donor,1]
    checks=dict(exact=decoder[cmd,a,b]==gt,patch_A=decoder[cmd,a[donor],b]==answer(h0,cmd),
                patch_B=decoder[cmd,a,b[donor]]==answer(h1,cmd),
                both=decoder[cmd,a[donor],b[donor]]==gt[donor],
                placebo_A=decoder[cmd,a[placebo[:,0]],b]==gt,placebo_B=decoder[cmd,a,b[placebo[:,1]]]==gt)
    (l,r,tab),one_errors,one_ties=choose(False)
    z=outputs[l][held]
    return dict(n=len(gt),train_errors=train_errors,optimal_pairs=ties,programs=[programs[left],programs[right]],
                counts={k:int(v.sum()) for k,v in checks.items()},
                direction_counts={k:[int(v[flags==g].sum()) for g in range(4)] for k,v in checks.items()},
                single_best_train_errors=one_errors,single_ties=one_ties,single_correct=int((tab[cmd,z,z]==gt).sum()))


if __name__=="__main__":
    results={seed:run(seed) for seed in (7121,9457)}
    (OUT/"search-results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)
