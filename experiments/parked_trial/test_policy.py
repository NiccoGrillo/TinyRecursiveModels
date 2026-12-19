"""Check allocation, parity and state isolation without running a neural network."""
import numpy as np
import torch

from experiments.decision_stability.model import State
from . import prefix as start, policy as live, evaluate as ev
from .balance import test_order as check_order


def test_repartition():
    check_order()


def test_mock_replay(monkeypatch):
    x = np.ones((1024,81),np.int32)
    a = torch.as_tensor(x)
    rng = torch.Generator().manual_seed(7)
    p = torch.randn(1024,81,9,generator=rng).softmax(-1)
    z = torch.randn(1024,81,9,generator=rng)

    def begin(model,inputs):
        assert np.array_equal(inputs,x)
        done = torch.arange(len(a))%64>=6
        depth = torch.full((len(a),1),6)
        return (dict(inputs=a,ix=torch.arange(len(a))),State(depth,depth.clone()),
                p.clone(),p.max(2).values.mean(1),a.clone(),done,p,p)

    def dispatch(model,b,s,rows,replacement=None):
        v = b["ix"][rows]
        val = p[v].amax(-1).mean(1)
        if replacement is not None:
            val = torch.where(v%64==0,.99,val)
        calls = ((len(rows)+63)//64)*(1 if replacement is None else 2)
        depth = s.z_H[rows]
        grid = depth.expand(-1,81).clone().int()
        next_state = State(depth+1,depth+1)
        return next_state,p[v],val,grid,calls

    for mod in (start,live):
        monkeypatch.setattr(mod,"dispatch",dispatch)
        monkeypatch.setattr(mod,"prior",lambda nets,t,h,seed=17:z[:len(t)]*(1 if seed==17 else -1))
    monkeypatch.setattr(start,"begin",begin)
    readers = {(k,s):s/100. for s in live.SEEDS
               for k in ("paired","proxy","unbound","second","guesses","late")}
    import experiments.consequence_reader.policy as old
    monkeypatch.setattr(old,"score",lambda net,obs,*a:obs["z"]*net)
    def run(names):
        return live.solve(None,x,{},readers,names,17)
    full = run(live.JOINT)
    ev.verify(full)
    assert full["first"]==96 and full["second"]==80
    for name in live.ALL:
        q = run((name,))
        if name in live.JOINT:
            ev.parity(full,q,name)
        how = live.rule(name)[1]
        late = q["visits"][name]
        assert (late["answer"]==(34 if how in ("live","ordinary") else 10)).all()
        ch = q["charges"]
        assert {k:v for k,v in ch.items() if k!="saved_state_bytes"}==ev.charges(q["work"][0],name)
        assert bool(ch["saved_state_bytes"])==(how not in ("live","ordinary"))
        assert (q["work"][0,q["perm"]].reshape(-1,64).sum(1)<=1024).all()
        raw = ev.results(q,x,(name,))["policies"][name]
        assert len(raw["correct"])==1024 and len(raw["late"]["ids"])==80
    assert min(sum(k in ev.timers(j) for j in range(80)) for k in live.ALL)>=2
