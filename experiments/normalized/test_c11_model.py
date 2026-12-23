"""C11 feature isolation, local allocation and basis checks, no training."""
import pytest
import torch

from . import c11_model as m


def inputs():
    torch.manual_seed(110017)
    return torch.randint(1,5,(2,25)),torch.randint(1,6,(2,4,25)),torch.randn(10,32)


def test_capacity_isolation_and_cross_slot_allocation():
    x,p,u = inputs()
    initial = None
    for arm in m.ARMS:
        torch.manual_seed(110017)
        net = m.Generator(arm,shape=(5,5))
        assert sum(v.numel() for v in net.parameters()) == 105888
        if initial is None:
            initial = net.state_dict()
        assert all(torch.equal(v,initial[k]) for k,v in net.state_dict().items())
        v,a = net(x,p)
        torch.testing.assert_close(a.sum(1),torch.ones_like(a[:,0]))
        torch.testing.assert_close(v.view(*v.shape[:-1],2,5).sum(-1),
                                   torch.zeros((*v.shape[:-1],2)),atol=2e-6,rtol=0.)
        flat,shares = net(x,p,uniform=True)
        assert torch.all(shares==.25)
        torch.testing.assert_close(v,flat*(.25+3*a))
        original = m.field(net,x,p,u)
        q = p.clone()
        q[1] = 0
        changed = m.field(net,x,q,u)
        assert torch.equal(original[0],changed[0])
        assert torch.equal(original[1],changed[1]) != net.peers
        assert original.square().mean(-1).sqrt().max() <= m.CAP
        assert torch.equal(m.field(net,x,p,u,repeat=True)[:,0],
                           m.field(net,x,p,u,repeat=True)[:,1]) != net.peers
        assert not torch.equal(original, m.field(net,x,p,u,uniform=True))
        z = torch.randn_like(original).bfloat16()
        assert torch.equal(z,m.adjust(z,torch.zeros_like(original)))
        assert (z!=m.adjust(z,original)).any()


def test_bases_rotate_with_the_teacher():
    x,p,u = inputs()
    class Base:
        def __init__(self):
            self.table = torch.randn(6,32)
            self.lm_head = torch.nn.Linear(32,6,bias=False)

        def input_embeddings(self,x):
            return self.table[x]
    base = Base()
    left = m.basis(base)
    assert not left.requires_grad and left.shape == u.shape
    torch.testing.assert_close(left.square().mean(-1),torch.ones(10))
    perm = torch.randperm(32)
    base.table = base.table[:,perm]
    with torch.no_grad():
        base.lm_head.weight.copy_(base.lm_head.weight[:,perm])
    right = m.basis(base)
    net = m.Generator("peer_team",shape=(5,5))
    torch.testing.assert_close(m.field(net,x,p,left)[...,perm],m.field(net,x,p,right))
    with pytest.raises(ValueError):
        net(x,p[:,:3])
    with pytest.raises(ValueError):
        m.field(net,x,p,right[:5])
    with pytest.raises(ValueError):
        m.Generator("unregistered")
