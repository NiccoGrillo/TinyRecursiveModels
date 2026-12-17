"""Check action construction and independent scheduling on synthetic tensors."""
import numpy as np
import torch
from experiments.released_digits.bank import menu
from experiments.symbol_pairing.model import cheap
from experiments.symbol_pairing.test_inputs import fixture
from .choice import ablate,edit,learned,products,ordinary,short
from .execute import allocate


def test_identical_edit_indices():
    obs,_,_ = fixture()
    x = torch.ones(3,81,dtype=torch.int32)
    sites,digits = obs["sites"],obs["symbols"]
    table = menu(x,sites,digits)
    for k in range(16):
        choice = torch.full((3,),k)
        assert torch.equal(edit(x,sites,digits,choice),table[:,k])
    for k in range(6):
        a = torch.full((3,),4+2*k)
        i,j = ablate(a,"left",None),ablate(a,"right",None)
        assert (i<j).all()
        alternate = ablate(a,"opposite",None)
        assert (alternate==a+1).all()
        sp = edit(x,sites,digits,ablate(a,"split",None))
        assert torch.equal(sp[:,0],table[torch.arange(3),i,0])
        assert torch.equal(sp[:,1],table[torch.arange(3),j,0])
    p = obs["hist"][:,2]
    ss,dd = short(x,p)
    assert torch.equal(menu(x,ss,dd)[:,0],ordinary(x,p,None)[0])
    for l in (0,1):
        assert torch.equal(ordinary(x,p,l)[0][:,0],ordinary(x,p,None)[0][:,l])


def test_pair_scores():
    obs,_,_ = fixture()
    mix = .5*(products(obs,3)+products(obs,4))
    signed = cheap(obs)["mixture"]
    assert torch.allclose(mix[:,:,0]-mix[:,:,1],signed,atol=1.e-6)
    for j in range(6):
        a = torch.full((3,),4+2*j)
        assert torch.equal(ablate(a,"products",signed),a+mix[:,j].argmax(1))
    v = torch.zeros(3,6,2)
    assert learned(v).tolist()==[4,4,4]
    v[:,4,:] = torch.tensor([3.,-4.])
    assert learned(v).tolist()==[13,13,13]


def test_funding_and_caps():
    active = np.ones((3,128),bool)
    active[0,0] = False
    active[1,64] = False
    remain = np.array([[8,8],[4,4],[8,8]])
    ids = allocate(active,-np.arange(128,dtype=float),remain,4,[(2,0)])
    assert np.flatnonzero(ids[0]).tolist()==[1,2,64,65]
    assert np.flatnonzero(ids[1]).tolist()==[0,65]
    assert np.array_equal(ids[0],ids[2]) and (remain==0).all()
