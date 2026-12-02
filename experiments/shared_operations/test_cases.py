import itertools

import numpy as np
import torch

from experiments.shared_operations.bounded import cases
from experiments.shared_operations.run import donors


def test_labels_and_recoverable_queries():
    (x, symbols, _, y, parent, ab, op, target), dirs = cases()
    # Reconstruct the requested value using just tokens and visible equality features.
    row, value = symbols.argmax(-1).unbind(-1)
    reconstructed = []
    for k in range(2):
        src = x[:,:,0] == k
        inverse = x[:,:,1].bool()
        match = src & torch.where(inverse,x[:,:,3],x[:,:,2]).bool()
        assert (match.sum(1)==1).all() and (match==target[:,k]).all()
        reconstructed.append(torch.where(inverse,row,value)[match].numpy())
    a,b = reconstructed
    assert np.array_equal(ab,np.column_stack((a,b)))
    assert np.array_equal(y.numpy(),np.where(op==0,a+b,a-b)%4)
    assert all(len(np.unique(parent[(parent>=480)&(dirs==g)]))==96 for g in range(4))
    # The two requested arithmetic outputs partition the 16 equiprobable value pairs into eight equal classes.
    result=[((i+j)%4,(i-j)%4) for i,j in itertools.product(range(4),repeat=2)]
    assert sorted(result.count(k) for k in set(result))==[2]*8


def test_distinguishable_swaps_and_placebos():
    (_,_,_,_,parent,ab,op,_),dirs=cases()
    keep=(parent>=480)&(dirs==2)
    group,val,cmd=parent[keep],ab[keep],op[keep]
    d,p=donors(group,val,cmd)
    for i,((a,b),o) in enumerate(zip(val,cmd)):
        u,v=val[d[i]]; sign=1-2*o
        assert len({(a+sign*b)%4,(u+sign*b)%4,(a+sign*v)%4,(u+sign*v)%4})==4
        assert group[d[i]]!=group[i] and cmd[d[i]]==o
        for k in range(2):
            j=p[i,k]
            assert group[j]!=group[i] and cmd[j]==o
            assert val[j,k]==val[i,k] and val[j,1-k]!=val[i,1-k]


def test_exact_expectation_and_fit_only_crosses():
    from experiments.shared_operations.credit import Marginal, partners
    model=Marginal()
    rng=torch.Generator().manual_seed(999)
    left,right=torch.randn(2,5,4,generator=rng).softmax(-1)
    cmd=torch.tensor([0,1,0,1,0]); y=torch.tensor([1,2,3,0,2])
    exact=model.expected_loss(left,right,cmd,y)
    ref=0.
    for i,j in itertools.product(range(4),repeat=2):
        ce=torch.nn.functional.cross_entropy(model.table[cmd,i,j],y,reduction="none")
        ref=ref+(left[:,i]*right[:,j]*ce).mean()
    torch.testing.assert_close(exact,ref)
    for split in (7121,9457):
        pairs=np.asarray(list(itertools.product(range(24),repeat=2)))[np.random.default_rng(split).permutation(576)]
        fit=set(map(tuple,pairs[:400]))
        for (a,b),opts in zip(pairs,partners(split)):
            assert len(opts)>0
            assert all((a,v) in fit and (u,b) in fit for u,v in pairs[opts])


def test_response_patterns_and_placebo_preserve_coverage():
    from experiments.shared_operations.signature import classes, signature_loss
    data,_=cases()
    y,ab=data[3],data[5]
    t=classes(7121,y)
    shuffled=classes(7121,y,True)
    assert torch.equal(t>=0,shuffled>=0)
    for k in (0,1):
        mask=t[:,k]>=0
        pairs=set(zip(t[mask,k].tolist(),ab[:len(t)][mask,k].tolist()))
        assert len(pairs)==4 and len({v for _,v in pairs})==4
    reads=torch.nn.functional.one_hot(torch.tensor(ab[:len(t)][:128]),4).float()
    assert signature_loss(reads,t[:128]).abs()<1e-6
