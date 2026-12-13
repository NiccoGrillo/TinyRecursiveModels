"""Small regression checks for the response learning and intervention interface."""
from types import SimpleNamespace

import numpy as np
import torch

from experiments.decision_stability.model import State
from .forecast import ConditionalForecast, PotentialForecast, fields, potential_fields, tensors
from .reader import assigned, decisions, predicted, project, reset_answer, split_positions, top_set
from .report import interval
from .trajectories import choose, probability


def sample():
    generator = torch.Generator().manual_seed(765)
    p = probability(torch.randn(4,3,81,11,generator=generator))
    x = torch.ones(4,81,dtype=torch.long)
    x[:,:8] = 4
    pivot, pair = choose(x,p[:,1])
    return dict(x=x, pivot=pivot, pair=pair, p3=p[:,0], p4=p[:,1],
                first=p[:,:2],deep=p[:,1:].clone())


def test_swap_target_isolation_and_zero():
    batch = sample()
    for family,head in (("probe",ConditionalForecast(*fields(batch))),
                        ("potential",PotentialForecast(*potential_fields(batch)))):
        value = predicted(batch, head, family)
        assert torch.equal(value,-predicted(assigned(batch,[1,0]),head,family))
        assert torch.count_nonzero(predicted(assigned(batch,[1,1]),head,family))==0
        changed = dict(batch,deep=torch.randn_like(batch["deep"]))
        assert torch.equal(value,predicted(changed,head,family))
        assert not torch.equal(tensors(batch,family)[2],tensors(changed,family)[2])
    for a,b in zip(fields(batch,False),fields(dict(batch, first=torch.rand_like(batch["first"])),False)):
        assert torch.equal(a,b)


def test_potential_is_independent_of_other_action_and_closes_cycles():
    b = sample()
    p = torch.cat((b["first"],b["p3"][:,None]*.6),1)
    actions = torch.tensor([2,4,8])[None].expand(4,3)
    three = dict(b, pair=actions, first=p)
    net = PotentialForecast(*potential_fields(b))
    left = potential_fields(assigned(three,[0,1]))[0]
    assert torch.equal(left,potential_fields(assigned(three,[0,2]))[0])
    residual = sum(predicted(assigned(three,list(ids)),net,"potential") for ids in ((0,1),(1,2),(2,0)))
    assert float(residual.detach().abs().max())<1.e-6


def test_disjoint_support_joint_permutation_and_mask():
    b = sample()
    half = split_positions(81)
    d = b["first"][:,0]-b["first"][:,1]
    moved = torch.zeros_like(d)
    moved[:,half] = d[:,half]
    allowed = b["x"]==1
    allowed[torch.arange(4),b["pivot"]] = False
    r = project(d,moved,allowed,b["p4"].argmax(-1),half)
    assert not r[:,half].any() and r[:,~half].any()
    assert torch.equal(r,project(-d,moved,allowed,b["p4"].argmax(-1),half))
    new = d.clone()
    new[:,half] *= -1
    assert torch.equal(-r,project(new,moved,allowed,b["p4"].argmax(-1),half))
    masks,_ = decisions(b,b["p3"],{"probe":d})
    for mask in masks.values():
        assert not mask[~allowed].any()
        assert (mask.sum(-1)==16).all()
    assert not top_set(torch.zeros_like(r),allowed,torch.zeros(4,dtype=torch.bool)).any()


def test_only_selected_answer_positions_change_and_identity_is_exact():
    model = SimpleNamespace(inner=SimpleNamespace(puzzle_emb_len=2,H_init=torch.ones(5)))
    state = State(torch.zeros(2,83,5),torch.randn(2,83,5))
    mask = torch.zeros(2,81,dtype=torch.bool)
    mask[:,3] = True
    after = reset_answer(model,state,mask)
    assert after.z_L is state.z_L and not state.z_H.any()
    assert not after.z_H[:,:2].any() and (after.z_H[:,5]==1).all()
    assert int(after.z_H.sum())==10
    assert torch.equal(reset_answer(model,state,~torch.ones_like(mask)).z_H,state.z_H)


def test_zero_mass_does_not_report_spurious_equivalence():
    empty = np.zeros(2)
    assert interval(empty,empty,np.eye(2))==dict(effect=None,ci=None)
