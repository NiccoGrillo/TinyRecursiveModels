"""Information boundary, permutation, reader and live selection tests."""
import torch
import numpy as np

from experiments.conditional_response.trajectories import choose
from experiments.decision_stability.model import load_model, smoke_config
from .learn import Allocator, ARMS, records, objective
from .roll import best, collect, fork, prefix
from .deploy import run
from .score import decide, ledger


def example():
    rng = torch.Generator().manual_seed(33)
    x = torch.ones(5,81,dtype=torch.uint8)
    x[:,:5] = 4
    a,b = torch.randn(2,len(x),81,9,generator=rng).softmax(-1)
    c,d = torch.randn(2,len(x),3,81,9,generator=rng).softmax(-1)
    pivot,pair = choose(x,b)
    return dict(x=x,p4=a,p6=b,p7=c,p8=d,pair=pair,pivot=pivot)


def test_control_information_boundaries_and_action_symmetry():
    d = example()
    order = [0,2,1]
    swapped = dict(d, pair=d["pair"].flip(1),p7=d["p7"][:,order],p8=d["p8"][:,order])
    future = dict(d, options=torch.randn(5,3),y=torch.randn(5,81),option_grids=torch.randn(5,3,81))
    changed = {**d,"p8":d["p8"].clone(),"p7":d["p7"].clone()}
    changed["p7"][:,2] = 0.
    changed["p8"][:,2] = 0.
    for arm in ARMS:
        features,mask = records(d,arm)
        assert torch.equal(features,records(future,arm)[0])
        assert torch.allclose(features[:,order],records(swapped,arm)[0],atol=2.e-6)
        other = records(changed,arm)[0]
        if arm=="prefix":
            assert torch.equal(features,other)
        if arm=="independent":
            assert torch.equal(features[:,:2],other[:,:2])
        if arm=="joint":
            assert not torch.equal(features[:,:2],other[:,:2])
        net = Allocator(features.shape[-1])
        net.normalize(features,mask)
        value,aux = net(features,mask)
        loss = objective(value,aux,torch.tensor([[81,44,55]]*len(value)))
        loss.backward()
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
        assert net.encoder[0].weight.grad.abs().sum()>0


def test_ties_keep_incumbent():
    scores = torch.tensor([[.8,.8,.2],[.4,.7,.7]])
    candidates = torch.arange(12).reshape(2,3,2)
    _,selected = best(scores,candidates)
    assert selected.tolist()==[[0,1],[8,9]]


@torch.inference_mode()
def test_live_chosen_path_matches_full_information_table_and_cost():
    torch.manual_seed(7)
    model = load_model(smoke_config())
    x = np.ones((3,81),np.uint8)
    x[:,:6]=3
    full,obs,table = collect(model,x,"cpu",True)
    assert not full["ready"].any()
    f,_ = records(obs,"joint")
    net = Allocator(f.shape[-1])
    steps = []
    step = model.step
    def track(state,batch):
        steps.append(batch["inputs"].detach().clone())
        return step(state,batch)
    model.step = track
    for arm in ("joint","equal","reset","serial","confidence"):
        steps.clear()
        out,_,action = run(model,net,x,"cpu",arm)
        assert sum(len(s) for s in steps)==18*len(x)
        if action is not None:
            expected = table["options"][torch.arange(len(x)),action]
        elif arm=="serial":
            expected = full[arm]
        else:
            expected = table[arm]
        assert torch.equal(expected,out)
        if arm in ("joint","equal","confidence"):
            assert (steps[6]!=torch.tensor(x).repeat_interleave(3,0)).sum()==2*len(x)
            assert torch.equal(steps[7],torch.tensor(x).repeat_interleave(3,0))


def test_ready_rows_use_six_only_and_fixed_depth_remains_unmodified():
    data = dict(six=torch.tensor([81,22]),ready=torch.tensor([True,False]),
                end=torch.tensor([55,52]),serial=torch.tensor([72,56]),native16=torch.tensor([44,50]),
                equal=torch.tensor([54]),reset=torch.tensor([44]),options=torch.tensor([[41,49,81]]),
                at8=torch.tensor([[34,37,48]]),conf=torch.tensor([[.3,.4,.6]]),pivot=torch.tensor([7]))
    rows = ledger(["original","active"],data,{"choice":torch.tensor([2])})
    assert rows[0]["counts"]["serial"]==rows[0]["counts"]["end"]==rows[0]["counts"]["choice"]==81
    assert rows[0]["counts"]["native18"]==55
    assert rows[1]["counts"]["choice"]==81
    assert rows[1]["counts"]["serial"]==56
