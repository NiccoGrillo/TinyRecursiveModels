"""Check intervention wiring and selected labels with synthetic tensors."""
import torch
from .bank import menu,PAIRS,counterfactual


def test_menu():
    x = torch.ones(3,81,dtype=torch.int)
    sites = torch.arange(12).reshape(3,4)
    d = torch.tensor([[[0,1],[2,3],[4,5],[6,7]]]*3)
    v = menu(x,sites,d)
    assert (v[:,:4].ne(1).sum(-1)==1).all() and (v[:,4:].ne(1).sum(-1)==2).all()
    for k,(i,j) in enumerate(PAIRS):
        for r in range(3):
            a = v[r,4+2*k:6+2*k,:,sites[r,i]]
            b = v[r,4+2*k:6+2*k,:,sites[r,j]]
            assert torch.equal(a[0],a[1]) and torch.equal(b[0],b[1].flip(0))
            assert torch.equal(b[0],d[r,j]+2)


def test_reward():
    scores = torch.zeros(1,16,2)
    scores[:,0,0] = .99
    scores[:,1,0] = .9
    scores[:,2,:] = .8
    exact = torch.zeros_like(scores,dtype=torch.bool)
    exact[:,:,0] = True
    aux = [(torch.tensor([[.85]]),torch.tensor([[True]])),(torch.tensor([[.88]]),torch.tensor([[False]])),
           (torch.tensor([[1.]]),torch.tensor([[True]])),(torch.tensor([[1.]]),torch.tensor([[False]]))]
    r = counterfactual(torch.tensor([.8]),torch.tensor([False]),scores,exact,aux)
    assert r[0,:3].tolist()==[[True,True,True],[True,True,True],[False,False,True]]
