"""Exhaustive validation against all simple paths on small synthetic grids."""
import itertools
import json

import numpy as np
import pytest

from . import opportunity as m


def maze(n, goal=None):
    a = np.full(n*n, m.EMPTY, np.uint8)
    a[0], a[goal if goal is not None else -1] = m.START, m.GOAL
    return a


def route(x, *cells):
    result = x.copy()
    result[list(cells)] = m.PATH
    return result


def enumerate_shortest(x):
    """Depth first simple paths and a final length filter. No DAG or DP."""
    n = round(len(x)**.5)
    start = int(np.flatnonzero(x == m.START)[0])
    paths = []
    def visit(path):
        i = path[-1]
        if x[i] == m.GOAL:
            paths.append(path)
            return
        r,c = divmod(i,n)
        for u,v in ((r+1,c),(r-1,c),(r,c-1),(r,c+1)):
            j = u*n+v
            if 0 <= u < n and 0 <= v < n and j not in path and x[j] != m.WALL:
                visit(path+[j])
    visit([start])
    best = min(map(len,paths))
    return np.stack([route(x,*p[1:-1]) for p in paths if len(p)==best])


def test_two_wrong_halves_uniform_crossover_and_noncanonical_answer():
    x = maze(3)
    y = route(x,3,6,7)
    a, b = route(x,1,2), route(x,5)
    g = np.stack((a,b,a,b,x,x,x,y))
    rec = m.opportunity(x,y,g,np.arange(8))
    assert rec["single"].tolist() == [1,2,1,2,3,3,3,0]
    assert rec["pair"][0] == 0 and rec["borrowed"][:,0].tolist() == [1,2]
    assert rec["reference"][0] > 0 and not (rec["votes"] == 0).any()
    outcomes = [np.where(bits,a,b) for bits in itertools.product((0,1), repeat=len(x))]
    valid = enumerate_shortest(x)
    p = sum((o == valid).all(1).any() for o in outcomes)/len(outcomes)
    assert p == rec["uniform"][0] == 1/8
    rec.update(layout=1, seed=17, fresh=True)
    sums = m.summarize({k:np.stack([v]) for k,v in rec.items()})
    assert sums["all"]["expected_cycle_oracle"] == 1
    assert sums["all"]["expected_uniform_crossover"] == pytest.approx(
        (2*(1-(7/8)**2) + (1-(7/8)**4))/3)
    assert sums["all"]["both_fresh_and_pair"] == sums["all"]["beyond_vote"] == 1
    assert sums["fresh_failed"]["records"] == 0


def test_common_extra_mark_prevents_recombination():
    x = maze(4,3)
    y = route(x,1,2)
    a,b = route(x,1,8),route(x,2,8)
    g = np.stack((a,b,a,b,x,x,x,y))
    rec = m.opportunity(x,y,g,np.arange(8))
    assert rec["union"][0] == 0
    assert rec["pair"][0] == rec["all4"] == 1
    assert rec["uniform"][0] == 0
    # Even a correct set of path marks cannot excuse an altered start.
    g[:4] = y
    g[:4,0] = 0
    assert m.opportunity(x,y,g,np.arange(8))["pair"].min() == 1


def test_one_pair_can_be_too_small():
    x = maze(5,4)
    y = route(x,1,2,3)
    g = np.stack((route(x,1),route(x,2),route(x,3),x,x,x,x,y))
    rec = m.opportunity(x,y,g,np.arange(8))
    assert rec["pair"].min() == 1 and rec["all4"] == 0


def test_exhaustive_distances_and_minimizer_count():
    rng = np.random.default_rng(591)
    for n in (2,3,4):
        for _ in range(24):
            x = maze(n)
            walls = np.flatnonzero((x == m.EMPTY) & (rng.random(n*n)<.23))
            walls = walls[(walls >= n) & (walls%n != n-1)]
            x[walls] = m.WALL
            valid = enumerate_shortest(x)
            g = valid[rng.integers(len(valid),size=8)]
            flip = rng.random(g.shape) < .24
            g[flip] = rng.integers(0,6,size=int(flip.sum()))
            energy = rng.normal(size=8)
            rec = m.opportunity(x,valid[0],g,energy)
            absent = valid[:,None] != g
            dist = absent.sum(2)
            np.testing.assert_array_equal(rec["single"],dist.min(0))
            assert rec["all4"] == absent[:,:4].all(1).sum(1).min()
            for j,(a,b) in enumerate(m.PAIRS):
                missing = absent[:,a] & absent[:,b]
                unsupported = missing.sum(1)
                u = unsupported.min()
                assert rec["pair"][j] == u
                assert rec["union"][j] == (missing & (valid == m.PATH)).sum(1).min()
                take = unsupported == u
                for k,idx in enumerate((a,b)):
                    assert rec["borrowed"][k,j] == dist[take,idx].min()-u
                p = (unsupported == 0).sum()/(2**int((g[a]!=g[b]).sum()))
                assert rec["uniform"][j] == p


def test_voter_order_and_guard_conditions():
    x = maze(3)
    g = np.stack([x]*4)
    g[:2,1] = m.PATH
    g[:3,2] = m.PATH
    votes = m.vote(g,np.array([1.,2.,3.,0.]))
    assert votes[:,1].tolist() == [m.EMPTY,m.PATH,m.PATH,m.EMPTY]
    assert (votes[:,2] == m.PATH).all()
    assert len(set(m.CYCLES)) == 3 and all(len(set(c)) == 4 for c in m.CYCLES)
    with pytest.raises(ValueError,match="archived label"):
        m.opportunity(x,x,np.tile(x,(8,1)),np.arange(8))
    x[[1,3]] = m.WALL
    with pytest.raises(ValueError,match="disconnected"):
        m.graph(x)


def test_hashes_and_prefix_only(tmp_path, monkeypatch):
    monkeypatch.setattr(m,"HALF",1)
    monkeypatch.setattr(m,"SIDE",3)
    x = maze(3)
    y = route(x,1,2,5)
    grids = np.broadcast_to(y,(1,24,9)).copy()
    grids[:,8:] = 99
    energy = np.zeros((1,24))
    flags = np.ones_like(energy,dtype=bool)
    np.savez(tmp_path/"private.npz", grids=grids)
    np.savez(tmp_path/"selections.npz", e=energy)
    np.savez(tmp_path/"groups.npz", e=energy, strict=flags, exact=flags)
    cfg = dict(seed=17, offset=0, job="1", n=1, table=m.TABLE,
               grids_sha=m.digest(tmp_path/"private.npz"),
               selections_sha=m.digest(tmp_path/"selections.npz"),
               groups_sha=m.digest(tmp_path/"groups.npz"))
    (tmp_path/"score.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(m,"SHARDS",{"1":(17,0,m.digest(tmp_path/"score.json"))})
    out = m.archive(tmp_path,"1")[0]
    assert out.shape == (1,8,9) and (out == y).all()
    (tmp_path/"groups.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="checksum"):
        m.archive(tmp_path,"1")
