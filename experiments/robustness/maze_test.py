"""CPU checks for fresh Maze challenge construction, selection and offline audits."""
import csv
from io import StringIO
import json
import random

import numpy as np
import pytest
import torch

from experiments.live_budget.test_adaptive import toy
from experiments.marginal_value.test_priority import params
from experiments.robustness import maze_generate as g, maze_run as r, maze_verify as v


def layout():
    # Long snake with a choice between two equal first turns.
    q = ["#"]*900
    for i in (1,3,5,7):
        q[i*30:(i+1)*30] = [" "]*30
    q[1] = q[89] = q[120] = q[209] = " "
    q[0], q[210] = "S", "G"
    source = "".join(q)
    for i in range(900):
        if q[i] == " " and i != 1:
            q[i] = "o"
    return source, "".join(q), "124"


def test_unique_and_disjoint():
    x,y,rating = layout()
    facts, count = g.audit.check_route(x,y,rating)
    assert count == 2
    variants = {g.unique_variant(x,random.Random(i)) for i in range(30)}
    assert len(variants) == 2
    for q,ans in variants:
        edited, n = g.audit.check_route(q,ans,rating)
        assert n == 1 and edited["walls"] == facts["walls"]+1
        assert q.index("S")==x.index("S") and q.index("G")==x.index("G")
    raw = StringIO()
    csv.writer(raw).writerows([["source","question","answer","rating"],["",x,y,rating]])
    out = StringIO()
    details = g.build(StringIO(raw.getvalue()),out,set(),n=1,paired=1)
    assert len(out.getvalue().splitlines())==3 and details[0]["walls_added"]==1
    with pytest.raises(ValueError,match="overlap"):
        g.build(StringIO(raw.getvalue()),StringIO(),{g.key(x[::-1])},n=1,paired=1)
    assert g.key(x) == g.key(x.replace("S"," ").replace("G"," "))


def test_independent_score():
    x,y,_ = layout()
    def grid(q):
        return np.array(["# SGo".index(char)+1 for char in q], dtype=np.uint8)
    q,answer = grid(x),grid(y)
    pred = np.repeat(answer[None],6,0)
    pred[1,1],pred[1,30] = 5,2                 # alternative optimum
    pred[2,2] = 0                              # damage to a non-route cell
    pred[3,2] = 5                              # crosses a wall
    pred[4,58] = 2                              # break the route
    pred[5,0] = 5                               # endpoint overwritten
    measured = v.independent_score(q,answer,pred)
    assert measured["exact"].tolist()==[True,False,False,False,False,False]
    assert measured["strict"].tolist()==[True,True,False,False,False,False]
    assert measured["shortest"].tolist()==[True,True,True,False,False,True]


@torch.no_grad()
def test_identity_and_cost():
    ops,x,readers = toy()
    x[:,0] = 2
    ref = None
    for method in r.METHODS:
        args = ops,(ops,ops,ops),readers[0],x,919,params(),method
        ops.shapes.clear()
        result, extra, checks, observer = r.observed(*args)
        assert sum(ops.shapes)==r.cost(method,r.N)["total_steps"]*r.B
        if method.id == r.GAIN:
            assert len(extra[0].unique())==5
        if method.id in r.ARCHIVE:
            ref = r.verify_bank(ref,method,result,checks,observer)
            with pytest.raises(ValueError,match="identical"):
                r.verify_bank((ref[0],ref[1]+1),method,result,checks,observer)
        assert torch.equal(result,r.m.deploy(*args)[0])


def mock():
    flags = {k:np.ones((2,r.N,len(r.IDS)),bool) for k in r.m.METRICS}
    for y in flags.values():
        y[:,0:r.NATURAL:8,1:3] = False
        y[0,0:r.PAIRED:4,2] = False
    route = np.zeros((2,r.N),bool)
    route.reshape(2,-1,r.B)[:,:,:5] = True
    archive = np.ones((2,r.N,24),bool)
    archive[:,:,0] = False
    times = {s:{key:[dict(seconds=.16, real=r.B, extra_bytes=100,peak_bytes=150,
                           draw=r.STREAMS[s]+100*(i%(r.NATURAL//r.B))) for i in range(r.N//r.B)]
                for key in r.IDS} for s in r.STREAMS}
    data = {**flags, "continued": route, **{"archive_"+k:archive for k in r.m.METRICS}}
    return flags,times,data


def test_receipts_and_publication(tmp_path):
    flags,times,data = mock()
    np.savez_compressed(tmp_path/"outcomes.npz",**data)
    def write(name,obj):
        (tmp_path/name).write_text(json.dumps(obj,allow_nan=False))
        return v.digest(tmp_path/name)
    env = dict(seed=r.m.START,gpu="mock GH200")
    write("environment.json",env)
    cfg = dict(cycles=21,step_size=250,training_noise_scale=.4,forward_dtype="bfloat16",init_std=1)
    seal = dict(**v.expected(),job="9999999",environment=env,config=cfg,code=v.sources(),
                timing_sha=write("timing.json",times))
    full = dict(**seal,**v.recompute(flags,times),sealed_sha=write("sealed.json",seal),
                outcomes_sha=v.digest(tmp_path/"outcomes.npz"),elapsed_s=600.)
    write("score.json",full)
    report = v.verify(tmp_path)
    assert report["natural"]["rows"][0]["ms"]==pytest.approx(10)
    # Mode lost exactly two in every batch. The apparent point interval
    # supplies no variance estimate. Only the energy contrast varies.
    primary = [row for row in report["natural"]["pairs"] if row["ci_adjusted_pp"] is not None]
    assert primary[0]["degenerate"] and primary[0]["status"]=="unresolved"
    assert primary[0]["ci_adjusted_pp"] == [None,None] and not report["primary_pass"]
    assert not primary[1]["degenerate"] and primary[1]["status"]=="supported"
    assert primary[1]["clusters"]==192 and primary[1]["ci_adjusted_pp"][0]>0
    assert report["induced_unique"]["pairs"][0]["paired_shift"]["delta_pp"]==-12.5
    full["natural"]["rows"][0]["strict"] = 0
    write("score.json",full)
    with pytest.raises(ValueError,match="recomputed"):
        v.verify(tmp_path)
    data["continued"][0,0] = False
    with pytest.raises(ValueError,match="quota"):
        v.check_outcomes(data)
