"""Exhibit a collision in the recorded feature interface, without model execution."""
import torch
from .chooser import encode


def test_local_symbol_exchange_is_invisible_away_from_queries():
    # One-based digits three and seven are entries two and six. Each view is
    # globally consistent before the edit, and has a unique ordering at both cells.
    v = torch.tensor([.01,.02,.57,.03,.04,.05,.15,.06,.07])
    h = v.repeat(1,5,81,1)
    h[:,3,:,2] -= .1
    h[:,3,:,6] += .1
    base = dict(hist=h, sites=torch.arange(4)[None], oldsite=torch.tensor([4]),
        blank=torch.ones(1,81), symbols=torch.tensor([[[2,6]]*4]), stage=torch.ones(1))
    alt = h.clone()
    alt[:,:,6,[2,6]] = h[:,:,6,[6,2]]
    for x,agree in [(h,True),(alt,False)]:
        assert bool(x[0,2,5].argmax()==x[0,2,6].argmax())==agree
    assert torch.equal(encode(base,"joint"),encode(dict(base,hist=alt),"joint"))
    # Swapping only the later response instead of the full history is visible.
    alt[:,:3,6] = h[:,:3,6]
    assert not torch.equal(encode(base,"joint"),encode(dict(base,hist=alt),"joint"))
