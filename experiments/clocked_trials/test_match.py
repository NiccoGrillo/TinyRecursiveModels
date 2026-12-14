"""Synthetic transformations, no model execution."""
import torch
from .match import choose,random_direction,signed


def test_exclude_top_two_and_preserve_pivot():
    p = torch.arange(9).float().repeat(3,81,1)
    p[:,3,8] = 7.01
    x = torch.ones(3,81,dtype=torch.int)
    x[2,3] = 4
    a,u = choose(p,x)
    b,v = choose(p,x,torch.rand((3,7)))
    assert torch.equal(a,b) and a.tolist()==[3,3,0]
    assert u.tolist()==[[10,9]]*3
    assert (v<9).all() and (v>=2).all() and (v[:,0]!=v[:,1]).all()


def test_preserve_pair_geometry():
    x = torch.randn(4,512).repeat_interleave(2,dim=0)
    a = torch.randn_like(x)
    s = (torch.randint(0,2,(4,512))*2-1).repeat_interleave(2,dim=0)
    y,e = signed(x,a,s)
    assert e<1.e-5 and torch.allclose((y-x)*s,a-x,atol=2.e-6)
    y,e = signed(x.bfloat16(),a.bfloat16(),s)
    assert e<.01 and y.dtype==torch.bfloat16
    z,e = random_direction(x.bfloat16(),a)
    assert e<.01 and z.dtype==torch.bfloat16
