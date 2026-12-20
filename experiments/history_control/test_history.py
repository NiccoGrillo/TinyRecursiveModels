"""Synthetic fixtures only. Do not initialize a GPU or update any weights."""
import pytest
import torch

from ..answer_archive.test_reader import example
from ..answer_archive.reader import Decision,Reader
from .history import Control,READERS,pairwise,plan


def make(kind):
    torch.manual_seed(444)
    m = Control(kind,shape=(6,6),width=16)
    with torch.no_grad():
        m.confidence[-1].weight.normal_(std=.2)
    return m


def test_capacity():
    assert {sum(p.numel() for p in Control(a).parameters()) for a in READERS}=={44260}
    original = make("private")
    for a in READERS:
        other = make(a)
        for t,u in zip(original.parameters(),other.parameters(),strict=True):
            assert torch.equal(t,u)


@pytest.mark.parametrize("kind",READERS)
def test_identity_and_hidden_sources(kind):
    x,y,e,h = example()
    model = make(kind)
    truth = model(x,y,e)
    if kind in ("private","votes","joint"):
        old = Reader(kind,shape=(6,6),width=16)
        old.load_state_dict(model.state_dict())
        torch.testing.assert_close(old(x,y,e).score,truth.score,atol=0,rtol=0)
    # Inspect the final nomination of lane zero. Do not inspect duplicate masks here.
    perm = torch.arange(12)
    perm[1:4] = perm[1:4].roll(1)
    shuffle = model(x,y[:,perm],e[:,perm])
    assert torch.equal(truth.score[:,8],shuffle.score[:,8])==(kind!="joint")
    # Change an unrelated lane at the first clock.
    alt = y.clone()
    alt[:,1] = (alt[:,1]+1)%6
    probe = model(x,alt,e)
    assert torch.equal(truth.score[:,8],probe.score[:,8])==(kind in ("private","own"))
    # Reassign first clocks including the recipient, preserving all marginal votes.
    perm[:4] = torch.arange(4).roll(-1)
    changed = model(x,y[:,perm],e[:,perm])
    assert torch.equal(truth.score[:,8],changed.score[:,8])==(kind in ("private","votes"))


def test_pairwise_skip_duplicates_and_half_ties():
    scores = torch.tensor([[2.,2.,3.,1.,4.],[1.,2.,3.,3.,0.]])
    eligible = torch.tensor([[True,True,True,True,False],[True]*5])
    valid = torch.tensor([[True,False,False,False,False],[True]*5])
    d = Decision(scores,None,None,eligible)
    assert pairwise(d,valid).tolist()==[[3,3],[0,0]]


def test_training_draw_stays_balanced_and_reproducible():
    hit = torch.tensor([[True,False],[False,False],[True,True],[False,True]])
    p,q = plan(hit,17),plan(hit,17)
    for i in range(1,2406):
        s,rows,c,g = next(p)
        t,rows2,d,f = next(q)
        assert s==i==t and 0<=g==f<8 and torch.equal(rows,rows2) and torch.equal(c,d)
        assert hit[rows[:8]].any(1).all() and not hit[rows[:8]].all(1).any()
        assert hit[rows[8:10]].all() and not hit[rows[10:]].any()
        assert len(c)==(12 if i<=2400 and i%4==0 else 24)
        assert torch.equal(c.reshape(3,-1)%8,c.reshape(3,-1)[0].expand(3,-1))


def test_crossed_marginals_do_not_treat_predictions_as_puzzles():
    import numpy as np
    from .report import compare
    a = np.zeros((2,4,50),bool)
    b = a.copy()
    a[0,:,:] = True
    b[1,:,:] = True
    paired = compare(a,b)
    assert paired["puzzles"]==50 and paired["change_pp"]==0 and paired["low_pp"] is None
    assert paired["solver_pp"]==[100,-100] and not paired["passed"]
    b[:] = False
    a[:,:3,2:] = True
    passed = compare(a,b)
    assert passed["passed"] and passed["low_pp"]>0
    a[:,3,:] = False
    assert not compare(a,b)["passed"]


def test_full_index_order():
    import numpy as np
    from .report import evaluate
    n = 50
    y = np.zeros((2,n,24),bool)
    y[:,2:,1] = True
    full = np.zeros((2,n,20),np.uint8)
    full[:,:,4::5] = 1
    order = np.zeros((2,n,20,2),np.int16)
    order[:,2:,:,1] = 23
    order[:,2:,4::5,0] = 23
    d = dict(strict=y,shortest=y,exact=y,e=np.ones_like(y,float),
          full=full,short=np.ones((2,n,4),np.uint8),ordering=order)
    out = evaluate(d,[dict(short=1.,archive=2.)]*2)
    assert out["primary"]["change_pp"]==out["mechanism"]["change_pp"]==96.
    assert out["efficiency_pass"] and out["mechanism_pass"]
    assert out["pairwise"]["joint"]["error_pct"]==50.
    assert out["pairwise"]["ownvotes"]["error_pct"]==0.
    assert out["mixed_by_solver"]==[48,48]
    assert out["metrics"]["strict"]["accuracy"]["joint"]["by_fit"]==[[48]*4]*2
