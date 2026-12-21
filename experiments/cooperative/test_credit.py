import torch
import pytest
from .credit import panels, target, loss, counts


def test_removing_correct_duplicate_and_a_harmful_candidate():
    grids = torch.tensor([[1,1,1,1,2,2,3,4],[1,1,1,1,3,4,5,6]])[...,None]
    valid = (grids==2).squeeze(-1)
    valid[1,:4] = True
    scores = torch.tensor([[1.,1,1,1,8,8,3,0],[1.,1,1,1,9,0,0,0]])
    have,pick,ids = panels(grids,valid,scores)
    assert ids[0].tolist()==[0,4,5,4,4,4]
    assert have[0].tolist()==[False,True,True,True,True,True]
    assert pick[1].tolist()==[True,False,True,False,False,False]
    c = counts(valid,have,pick)
    assert c["losses"].tolist()==[False,True] and c["new_coverage"].tolist()==[True,False]


def test_dense_panels_match_naive():
    gen = torch.Generator().manual_seed(33)
    grids = torch.randint(0,4,(23,8,2),generator=gen)
    hit = grids[...,0]==0
    score = torch.randint(-2,3,(23,8),generator=gen).float()
    have,pick,ids = panels(grids,hit,score)
    for i,g in enumerate(grids.tolist()):
        for j,omit in enumerate(["new",None,4,5,6,7]):
            kept = {}
            for k,grid in enumerate(g):
                if omit!=k and (omit!="new" or k<4):
                    kept.setdefault(tuple(grid),k)
            winner = max(kept.values(),key=lambda k:float(score[i,k]))
            assert int(ids[i,j])==winner
            assert bool(pick[i,j])==bool(hit[i,winner])
            assert bool(have[i,j])==any(hit[i,k] for k in kept.values())


def test_complete_certified_targets_and_surrogate():
    grids = torch.tensor([[[1,1,1],[0,2,2],[0,2,2],[0,2,2],
                            [1,1,0],[2,2,0],[0,2,2],[2,2,2]]])
    valid = torch.tensor([[False,False,False,False,True,False,False,False]])
    goal = target(torch.tensor([[0,0,0]]),grids,valid)
    assert goal.tolist()==[[[1,1,0],[0,0,0],[0,0,0],[0,0,0]]]
    have,pick,_ = panels(grids,valid,valid.float())
    raw = torch.zeros(3,1,4,3,3,requires_grad=True)
    a,b,c = raw.log_softmax(-1).unbind()
    total,_ = loss(c,(a,b),goal,have,pick)
    total.backward()
    assert torch.isfinite(raw.grad).all() and (raw.grad.abs().sum(-1)>0).all()
    assert raw.grad[2,0,0].norm()>raw.grad[2,0,1].norm()
    with pytest.raises(ValueError):
        panels(grids[:,:7],valid,valid.float())
