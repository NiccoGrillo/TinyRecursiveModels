"""Panel shape, endpoint reuse, noise and padding on toy dynamics."""
import pytest
import torch
import numpy as np
from . import width_bank as w
from .test_width_roll import fixture


def test_sealed_subset_is_dense_prefix():
    ops,models,x,_=fixture()
    d=w.draw(2,0)
    out=w.panels(ops,models[0],x,d)
    assert models[0].work==len(x)*2688
    ref=w.width_roll.bank(ops,models,x,d,168,(0,)*8)
    for i,(t,k) in enumerate(zip(w.DEPTHS,w.WIDTHS)):
        for v in ("y","e"):
            assert torch.equal(out[f"{v}{t}"],getattr(ref,v)[:,32*i:32*i+k])
    a={k:v.numpy() for k,v in out.items()}
    a["draws"]=np.array([d])
    w.validate(a,2,16,5)
    with pytest.raises(ValueError):
        w.validate(a,1,16,5)
    a["e21"][1,5]=np.inf
    with pytest.raises(ValueError):
        w.validate(a,2,16,5)


def test_padded_batches_and_unique_seeds():
    assert len({w.draw(r,b)+k for r in range(3) for b in range(63)
                for k in (0,10,20,30)})==3*63*4
    x=torch.arange(1000)[:,None]
    obs=list(w.batches(x))
    assert obs[-1][2]==8 and obs[-1][1][-1]==992
    assert torch.equal(torch.cat([t[:n] for b,t,n in obs]),x)
    with pytest.raises(ValueError):
        w.draw(0,63)
