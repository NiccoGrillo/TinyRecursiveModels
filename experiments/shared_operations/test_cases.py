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
