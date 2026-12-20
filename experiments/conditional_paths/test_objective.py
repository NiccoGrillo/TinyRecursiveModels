from itertools import product

import pytest
import torch

from .objective import choose, advantages, nearest, portfolio
from .schedule import STEPS, TRAIN, PACK, plan


def test_interleaved_energy_ties():
    ea = torch.tensor([[2.,2.],[1.,2.]])
    eb = torch.tensor([[1.,2.],[1.,0.]])
    ha = torch.tensor([[True,False],[True,True]])
    hb = ~ha
    assert choose(ea,eb,ha,hb).tolist()==[False, False]


@pytest.mark.parametrize("r", [1,2,4])
def test_conditional_effect_matches_all_single_switches(r):
    torch.manual_seed(r)
    n = 7
    a,e0,e1 = torch.randint(0,4,(3,r,n))
    ha,h0,h1 = torch.rand(3,r,n)>.6
    logits = torch.randn(r,n)
    logits[:,0:2] = torch.tensor([100.,-100.])
    result, switch = advantages(a,e0,e1,ha,h0,h1,logits)
    p = logits.sigmoid()
    literal = torch.zeros_like(p)
    for j in range(n):
        winners = set()
        for choice in product((0,1), repeat=r):
            pool = []
            for i,edited in enumerate(choice):
                pool += [(a[i,j],ha[i,j]), ((e0,e1)[edited][i,j],(h0,h1)[edited][i,j])]
            success = bool(min(pool,key=lambda item:item[0])[1])
            winners.add(success)
            u = success + .25*any(t[1] for t in pool)+.125*sum(t[1].item() for t in pool[1::2])/r
            for i in range(r):
                w = 1. if choice[i] else -1.
                for k,action in enumerate(choice):
                    if k!=i:
                        w = w*float(p[k,j] if action else (1-p[k,j]))
                literal[i,j] += u*w
        assert bool(switch[j]) == (len(winners)>1)
    torch.testing.assert_close(literal,result,atol=2e-6,rtol=1.e-5)


def test_only_verified_whole_targets():
    reference = torch.tensor([[1,2,3]])
    anchor = torch.tensor([[[3,2,1]],[[2,2,2]]])
    hit = torch.tensor([[False],[True]])
    assert nearest(reference,anchor,hit,anchor).tolist() == [[[1,2,3]],[[2,2,2]]]
    cost = torch.tensor([[3.,5.],[3.,5.]])
    torch.testing.assert_close(portfolio(cost,4.),cost[0])


@pytest.mark.parametrize("seed,expected",[(17,79320),(53,78708)])
def test_schedule(seed,expected):
    order = []
    for s,k,t,ids in plan(seed):
        assert len(ids)*k==PACK and 1<=t<=4
        if t==1:
            order.extend(ids.tolist())
        else:
            assert t==prev_t+1 and torch.equal(prev,ids)
        prev_t,prev = t,ids
    assert s==STEPS and len(order)==expected and len(set(order[:TRAIN]))==TRAIN
