"""Exercise accounting, evidence and interventions with synthetic tables only."""
import json
import numpy as np
import torch

from . import prefix as stage
from . import policy as live
from . import evaluate as ev


def test_synthetic_accounting(monkeypatch):
    x = np.ones((128,81),np.int32)
    x[:,60:] = 4
    a = torch.as_tensor(x)
    rng = torch.Generator().manual_seed(7)
    p = torch.randn(128,81,9,generator=rng).softmax(-1)
    z = torch.randn(128,81,9,generator=rng)
    y = (z.argmax(-1).numpy()+2).astype(int)
    y[:,60:] = 4

    def begin(model,inputs):
        assert np.array_equal(inputs,x)
        done = torch.zeros(128,dtype=torch.bool)
        done[64:112] = True
        return dict(inputs=a),{},p.clone(),p.max(2).values.mean(1),a.clone(),done,p,p

    def dispatch(model,b,s,rows,replacement=None):
        value = p[rows].amax(-1).mean(1)
        if replacement is not None:
            value = torch.where(rows%4==0,.99,value)
        calls = ((len(rows)+63)//64)*(1 if replacement is None else 2)
        return {},p[rows],value,torch.where(a[rows]==1,p[rows].argmax(2)+2,a[rows]).int(),calls

    for mod in (stage,live):
        monkeypatch.setattr(mod,"dispatch",dispatch)
        monkeypatch.setattr(mod,"prior",lambda nets,t,h,seed=17:z[:len(t)]*(1 if seed==17 else -1))
        monkeypatch.setattr(mod,"put",lambda *a:None)
    monkeypatch.setattr(stage,"begin",begin)
    monkeypatch.setattr(live,"score",lambda net,obs,*a:obs["z"]*net)
    readers = {(k,s):s/100. for s in live.SEEDS for k in live.ARMS}
    def solve(names):
        return live.solve(None,x,{},readers,names,17)
    seq = solve(("serial",))
    full = solve(live.ALL)
    assert seq["second"]<seq["first"]==full["first"]==80
    assert (seq["work"]==8).sum()==20
    assert ev.charges(seq["work"][0],"serial")==seq["charges"]
    assert (seq["work"].reshape(-1,64).sum(1)<=1024).all()
    ev.validate(full)
    for k in live.ALL:
        direct = solve((k,))
        ev.parity(full,direct,k)
        charges = direct["charges"]
        assert charges["steps"]>=direct["work"].sum()
        assert charges["padded_prior"]>=charges["prior"]
        assert charges["padded_correction"]>=charges["correction"]
    for q,names in ((seq,("serial",)),(full,live.ALL)):
        d = ev.outcomes(q,y,names)
        json.dumps(d,allow_nan=False)
        assert all(len(v["correct"])==128 for v in d["policies"].values())
    json.dumps(ev.examples(full,y,1),allow_nan=False)
    monkeypatch.setattr(ev,"timed",lambda fn,*args:(fn(*args),1.0))
    result = ev.wave(None,{},readers,x,y,0)
    assert result["parity"] and result["serial"]["first"]==80
    json.dumps(result,allow_nan=False)


def test_timing_coverage():
    counts = {k:sum(k in ev.timers(i) for i in range(80)) for k in (*live.ALL,"serial")}
    assert min(counts.values())==2
    assert all(counts[k]==80 for k in ev.CORE)
