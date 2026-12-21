import itertools

import pytest
import torch

from . import credit
from .joint_credit import contrasts, cross_draw, replay


def test_replay_matches_direct_reader_masks_and_private_counterfactuals():
    rng = torch.Generator().manual_seed(7)
    grids = torch.randint(0,2,(3,16,3),generator=rng)
    valid = grids[...,0].bool()
    scores = torch.randint(0,4,(3,16),generator=rng).float()
    # Synthetic ties and unequal duplicate scores exercise both suppression rules.
    table = replay(grids,valid,scores,3)
    for indices in itertools.product(range(3),repeat=4):
        k = [0,1,2,3]+[4+i*3+j for i,j in enumerate(indices)]
        have,pick,_ = credit.panels(grids[:,k],valid[:,k],scores[:,k])
        assert torch.equal(table[(slice(None),*indices)],torch.stack([pick[:,1],have[:,1]],1))
    gain,decisive = contrasts(table)
    assert not gain[:,:,1].any() and not decisive[:,:,1].any()
    assert (gain.abs() <= decisive+1e-6).all()


def test_accidental_success_does_not_transfer():
    a = torch.zeros((1,6,6,6,6,2),dtype=torch.bool)
    b = torch.zeros_like(a)
    a[:,2] = True
    b[:,3] = True
    for result in cross_draw(a,b):
        assert result["same"].all() and not result["fresh"].any()
        assert (result["action"][:,1:]==0).all()


def test_marginal_credit_avoids_a_single_censored_context():
    # If two workers have good private endings, varying just one against the
    # other private ending never changes availability. Varying both reveals it.
    g = torch.arange(28).reshape(1,28,1)
    valid = torch.zeros((1,28),dtype=torch.bool)
    valid[:,[5,11]] = True
    table = replay(g,valid,valid.float())
    assert table[:,:,1,1,1].all() and table[:,1,:,1,1].all()
    gain,frac = contrasts(table)
    assert torch.allclose(gain[0,:2,0],torch.full((2,2),-5/6))
    assert torch.equal(frac,gain.abs())
    g.zero_()
    with pytest.raises(ValueError):
        replay(g,valid,valid.float())


def test_teammate_actions_can_mask_redundant_choices():
    from .joint_credit import conditional
    table = torch.zeros((2,3,3,3,3,2),dtype=torch.bool)
    table[:,2] = True
    table[:,:,2] = True
    teammates = torch.tensor([[2,2,1,1],[1,1,1,1]])
    gain,_ = contrasts(table)
    chosen = conditional(table,teammates)
    assert (gain[:,:2,2]>0).all()
    assert not chosen[0].any()
    assert (chosen[1,:2,2]==1).all()
    assert not chosen[1,2:].any()
    with pytest.raises(ValueError):
        conditional(table,teammates+2)
