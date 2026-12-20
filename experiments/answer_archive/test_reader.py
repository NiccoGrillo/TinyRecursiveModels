"""Synthetic fixtures only. No fitted weights or training."""
import numpy as np
import pytest
import torch

from .confirmation import read
from .reader import ARMS, Reader, objective, representatives


def example():
    rng = torch.Generator().manual_seed(532)
    x = torch.randint(0,6,(3,36),generator=rng)
    y = torch.randint(0,6,(3,12,36),generator=rng)
    e = 600+torch.randn(3,12,generator=rng)*10
    labels = torch.rand(3,12,generator=rng)<.5
    return x,y,e,labels


def fixture(arm,init=False):
    torch.manual_seed(13228)
    model = Reader(arm,shape=(6,6),width=16)
    if not init:
        with torch.no_grad():
            model.confidence[-1].weight.normal_()
    return model


def test_chronological_ties_and_read_selection():
    e = np.ones((2,5,3,8),np.float32)
    a = np.zeros_like(e,dtype=bool)
    a[:,:,0,0] = True
    b,f,m,last,idx,_,tie = read(e,a)
    assert b.all() and m.all() and not f.any() and not last.any()
    assert tie.all() and np.all(idx==0)
    with pytest.raises(ValueError):
        read(e[:,:,:2],a[:,:,:2])
    e[0,0,1,1] = np.nan
    with pytest.raises(ValueError):
        read(e,a)


def test_one_complete_grid_one_choice():
    g = torch.tensor([[[1,2],[2,1],[1,2],[1,2],[3,4]]])
    e = torch.tensor([[2.,1.,1.,1.,2.]])
    assert representatives(g,e).tolist()==[[False,True,True,False,True]]


@pytest.mark.parametrize("arm",ARMS)
def test_initial_ranking_and_gradients(arm):
    x,y,e,h = example()
    model = fixture(arm,True)
    result = model(x,y,e)
    assert torch.equal(result.choose(),e.argmin(-1))
    model = fixture(arm)
    result = model(x,y,e)
    loss,terms = objective(result,h)
    assert torch.isfinite(terms).all()
    loss.backward()
    for name,p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,name


@pytest.mark.parametrize("arm",ARMS)
def test_consistent_lane_permutation(arm):
    x,y,e,h = example()
    m = fixture(arm)
    perm = torch.arange(12).reshape(3,4).roll(1,1).flatten()
    torch.testing.assert_close(m(x,y[:,perm],e[:,perm]).score,m(x,y,e).score[:,perm],atol=2e-5,rtol=2e-5)


def test_private_isolation_and_vote_invariance():
    x,y,e,h = example()
    perm = torch.arange(12)
    perm[:4] = perm[:4].roll(1)
    for arm in ARMS:
        m = fixture(arm)
        orig = m(x,y,e).score
        changed = m(x,y[:,perm],e[:,perm]).score
        if arm=="joint":
            assert not torch.allclose(changed[:,4:],orig[:,4:])
            assert not torch.allclose(m(x,y,e,shuffle=True).score,orig)
        else:
            torch.testing.assert_close(changed,orig[:,perm])
            with pytest.raises(ValueError):
                m(x,y,e,shuffle=True)
        other = y.clone()
        other[:,1] = (other[:,1]+1)%6
        same = torch.equal(m(x,other,e).score[:,0],orig[:,0])
        assert same==(arm=="private")


@pytest.mark.parametrize("flag",[True,False])
def test_one_class_does_not_fake_a_contest(flag):
    x,y,e,h = example()
    h.fill_(flag)
    v = fixture("joint")(x,y,e)
    loss,terms = objective(v,h)
    assert loss.isfinite() and terms.tolist()[1:]==[0.,0.]
    loss.backward()


def test_rank_loss_rewards_better_answers():
    x,y,e,h = example()
    out = fixture("votes")(x,y,e)
    loss,_ = objective(out,h)
    out.score = out.score+3*h
    more,_ = objective(out,h)
    assert more<loss
