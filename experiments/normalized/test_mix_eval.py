"""Synthetic checks of paired work, scored controls, and aggregation. No model fits."""
import numpy as np
import pytest
import torch

from . import mix_eval as m, mix_roll as r
from .selection import Selector


class Ops:
    def __init__(self, shift):
        self.shift = shift
        self.work = 0

    def input_embeddings(self, tokens):
        return torch.nn.functional.one_hot(tokens.long(),6).float()

    def fresh(self, base, x):
        return torch.randn_like(x)

    def decode(self, z):
        return z

    def energy(self, base, z, x):
        return 600 - z.sum((1,2))

    def step(self, base, z, x, eps):
        base.work += len(z)
        return .9*z + .03*x.roll(base.shift, -1) + eps


def example(n):
    torch.manual_seed(62743)
    reader = Selector("local",shape=(3,4)).eval()
    torch.nn.init.normal_(reader.reader.confidence[-1].weight, std=.5)
    return torch.randint(0,6,(n,12),dtype=torch.int32), reader


@torch.no_grad()
def test_two_halves_are_different_canonical_trajectories():
    x, _ = example(m.BATCH)
    ops = Ops(0)
    seed = m.draw(17, 7)
    r.probe(ops, ops, [Ops(1),Ops(2)], x, seed)
    _, whole = m.a.prefix(ops,ops,x,seed,8)
    for h in (0,1):
        state, four = r.prefix(ops,ops,x,seed,h)
        assert torch.equal(four.y,whole.y[:,4*h:4*h+4])
        assert torch.equal(four.e,whole.e[:,4*h:4*h+4])
        if h == 0:
            s,b = m.a.prefix(ops,ops,x,seed,4)
            assert torch.equal(state.z,s.z)
            state = r.segment(ops,ops,state,0,2)
            assert torch.equal(state.z,m.a.advance(ops,ops,s,2).z)
    with pytest.raises(ValueError):
        r.prefix(ops,ops,x,seed,3)


@torch.no_grad()
def test_reader_clock_mapping_and_duplicate_ties():
    x, model = example(2)
    g = torch.randint(0,6,(2,8,3,12)).byte()
    e = 600+torch.randn(2,8,3)
    g[:,1] = g[:,0]
    e[:,1] = e[:,0]
    full = model(x,g,e).score
    for deep, sub in ((False,list(range(8))), (True,[0,1,2,3,8,9,10,11])):
        y = g.transpose(1,2).flatten(1,2)[:,sub]
        energy = e.transpose(1,2).flatten(1,2)[:,sub]
        bank = m.a.Bank(energy,y)
        d,index,_ = m._read(model.reader,x,bank,deep)
        torch.testing.assert_close(d.score,full[:,sub],rtol=.00005,atol=.00005)
        assert d.keep[:,0].all() and not d.keep[:,1].any()
        favored = torch.tensor([0,4] if deep else [0])
        winner = favored[energy[:,favored].argmin(1)]
        assert torch.equal(m._records(bank,d,index)["choices"][:,1], winner.byte())


def test_all_work_paths_and_invariants():
    x, model = example(m.BATCH+2)
    ops = Ops(0)
    donors = [Ops(1), Ops(2)]
    data,timing = m.deploy(ops,ops,donors,model.reader,x,17)
    assert sum(o.work for o in (ops,*donors))==3*len(m.LIVE)*m.BATCH*336
    assert all(o.work==3*m.BATCH*168 for o in donors)
    assert all(t["batches"]==2 for t in timing["live"].values())
    assert timing["padded"]==14
    assert timing["donors"]==[53,107]
    g, idx = m.validate(data,17,len(x),12)
    assert g.shape==(len(x),7,8,12) and idx.shape==(len(x),7,3)
    assert np.array_equal(g[:,0],g[:,1])
    assert not np.array_equal(g[:,0],g[:,3])
    data["choices"][1,3,0] ^= 1
    with pytest.raises(ValueError,match="nominations"):
        m.validate(data,17,len(x),12)
    data["choices"][1,3,0] ^= 1
    data["grids"][0,5,0,0] = (int(data["grids"][0,5,0,0])+1)%6
    with pytest.raises(ValueError,match="one-donor"):
        m.validate(data,17,len(x),12)


def test_paired_statistics_keep_solver_pairs_together():
    n = 30
    rows = {}
    x = np.array([[3,2,2,4]]*n)
    y = np.array([[3,5,2,4]]*n)
    class Maze:
        @staticmethod
        def score_maze(x,p,y):
            return {"shortest_path": bool((p==5).any())}
    g = np.broadcast_to(x[:,None,None],(n,7,8,4)).astype(np.uint8)
    g[:12,3:5,7] = y[:12,None]
    g[12:16,3:5,7] = [3,2,5,4]
    g[16:19,3:5,7] = [3,1,5,4]
    choice = np.full((n,7,3),7,np.uint8)
    for seed in m.SEEDS:
        rows[seed] = m.grade(Maze,x,y,g,choice)
    report = m.report(rows)
    assert report["passes"] and report["ordered_pairs"] == [
        [17,53],[17,107],[53,107],[53,17],[107,17],[107,53]]
    assert report["rates"]["split"]["local"]["exact"]["n"] == 3*n
    for metric,count in zip(m.METRICS,(12,16,19)):
        c = report["contrasts"]["mix_vs_split"]["local"][metric]
        assert c["n"] == 6*n and c["gains"] == 6*count and c["losses"] == 0
        assert c["gains_from_unavailable"] == 6*count
    directions = np.ones((6,n),np.int8)
    directions[::2] *= -1
    assert m.interval(directions) is None
    with pytest.raises(ValueError):
        m.interval(directions[:3])
    rows[17]["outcomes"][:,3:5] = False
    assert not m.report(rows)["passes"]
