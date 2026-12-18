"""Check statistical units, legal edits and extension accounting on synthetic inputs."""
import numpy as np
import torch

from experiments.live_pairing.choice import edit,choose
from .proposals import OPTIONS, propose, digit_mass
from .report import TRM, REPAIR, W, B, estimate, validate
from .evaluate import projection_audit
from .model import SEEDS, ARMS


def test_all_edits_preserve_clues():
    gen = torch.Generator().manual_seed(7)
    p = torch.rand(12,81,9,generator=gen)
    p = digit_mass(p)
    x = torch.ones(12,81,dtype=torch.int32)
    x[:,18:] = 4
    q = p.clone()
    h = p[:,None].expand(-1,5,-1,-1)
    sites,digits,act = choose(x,p,h,torch.zeros(12,dtype=torch.long),("current",),{})
    native = edit(x,sites,digits,act[0])
    for key in OPTIONS:
        z = propose(x,p,q,key)
        assert z.shape==(12,2,81) and z.dtype==x.dtype
        assert torch.all(z[:,:,18:]==4)
        assert torch.all((z[:,0]!=z[:,1]).any(1))
        if key in ("fixed","front"):
            assert torch.equal(z,native)
        else:
            assert torch.all((z!=x[:,None]).sum(2)==1+int(key.split("-")[1]))


def test_projection_audit():
    x = np.array([[5,1],[3,1],[2,1]])
    y = np.array([[5,6],[3,5],[2,8]])
    g = np.array([[3,6],[3,1],[2,6]])
    assert projection_audit(g,x,y,[0,1])==dict(changed=1,invalid=1,restored=1)


def test_paired_resampling():
    mask = np.zeros((W,B),bool)
    mask[:,0] = True
    mask[0,:3] = True
    scores = np.zeros((3,W,B),np.int8)
    scores[:,0,:] = 1
    scores[0,-1,:] = -1
    draws = np.tile(np.arange(W),(3,1))
    row = estimate(scores.reshape(3,-1),mask.ravel(),draws)
    assert row["wins"]==[3,3,3] and row["losses"]==[1,0,0]
    assert np.allclose(row["ci"],100*(3-1/3)/50)
    draws[1:] = 0
    assert np.isclose(estimate(scores.reshape(3,-1),mask.ravel(),draws)["ci"][1],100)


def test_actions_accounted():
    assert TRM==12816243200 and REPAIR==216553824
    result = dict(ids=[0,1,2],work=[18,22,18]+[6]*(B-3),parity=True,
                  order=["exchange","parent","next","ordinary"],confidence=[.98,.93,.97],
                  prior=[1,0,0],post=[1,1,0],mean=[0,0,0],hard=[0,1,1],missing=[0,1,0])
    result["timing"] = {k:dict(seconds=1,calls=n) for k,n in
                        dict(current=110,exchange=1,parent=1,next=6,ordinary=4).items()}
    result["models"] = {f"{arm}-{s}":[[0,0,0]]*5
                        for arm in (*ARMS,"frozen","first","second") for s in SEEDS}
    result["live"] = {k:[1]+[0]*(B-1) for k in result["timing"]}
    result["projection"] = {k:dict(changed=0,invalid=0,restored=0) for k in result["timing"]}
    assert validate(result).tolist()==[False,True,True]
