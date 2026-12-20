"""Synthetic fixtures only. No weights or rollout on the local machine."""
import pytest
import torch

from .proposal import Controller, Seen, DecoderUpdate, prefix_stats, unit


def test_replay_preserves_values_and_relinearizes_at_actual_state():
    from .proposal import replay_value
    z = torch.tensor([2.,-3.], requires_grad=True)
    y = z
    for _ in range(3):
        y = replay_value(y.detach()+1., y.square()+400.)
    assert y.tolist() == [5.,0.]
    assert torch.autograd.grad(y.sum(),z)[0].tolist() == [4*6*8, (-6)*(-4)*(-2)]
    with pytest.raises(ValueError):
        replay_value(y,y)


def test_geometric_prefix_and_doubling():
    x = torch.arange(16.).reshape(16,1,1,1)
    summary = prefix_stats(x)
    for j in range(len(x)):
        s = 1 << j.bit_length()
        assert summary[j,0,0,0] == x[:s].mean()
        assert summary[j,0,0,1] == x[:s].var(correction=0)
        assert torch.equal(summary[:s],prefix_stats(x[:s]))
    with pytest.raises(ValueError):
        prefix_stats(x[:3])


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_visible_correction_and_norm(dtype):
    torch.manual_seed(3191)
    w = torch.randn(5,32)
    update = DecoderUpdate(w)
    z = torch.randn(3,2,12,32).to(dtype)
    q = torch.nn.functional.one_hot(torch.randint(5,(3,2,12)),5).float()
    a = torch.ones_like(q[...,:1])
    y = update(z,q,a)
    assert torch.equal((y.float()@w.T).argmax(-1),q.argmax(-1))
    tol = .005 if dtype==torch.bfloat16 else 1.e-5
    torch.testing.assert_close(y.float().norm(dim=-1),z.float().norm(dim=-1),rtol=tol,atol=tol)
    torch.testing.assert_close(update(z,q,0*a).float(),z.float(),rtol=tol,atol=tol)
    if dtype==torch.float32:
        # The decoder-null coordinates only undergo one common rescaling.
        n = torch.eye(32)-update.reverse.T@w
        torch.testing.assert_close(unit(y@n),unit(z@n),rtol=.00001,atol=.00001)
    with pytest.raises(ValueError):
        DecoderUpdate(torch.zeros_like(w))


def example():
    s = (4,3,12)
    model = Controller(20,5,(3,4),h=64)
    def latent():
        return torch.randn(*s,20)
    def seen():
        return Seen(*(torch.randn(*s,5).softmax(-1) for _ in range(3)),
                    latent(),latent(),latent())
    return model,latent(),seen(),seen(),torch.randn(4,3,16)


def vector(op):
    return torch.cat([x.flatten(2) for x in (op.replace,op.edit,op.use.unsqueeze(-1))],2)


def test_donor_isolation_and_lookup():
    torch.manual_seed(262)
    model,x,a,b,r = example()
    def apply(mode):
        return vector(model(x,a,b,r,mode=mode))
    y = apply("peer")
    temporal = apply("temporal")
    assert not torch.equal(apply("cross"),y)
    a.z30[2,1].add_(2.)
    a.now[2,1] = a.now[2,1].roll(1,-1)
    assert torch.equal(temporal,apply("temporal"))
    delta = (apply("peer")!=y).any(-1)
    assert delta[:,1].tolist()==[False,False,True,True]
    assert not delta[:,[0,2]].any()
    # Other challengers' actions cannot alter anyone else's input to the gate.
    start = apply("peer")
    b.z30[0,0].neg_()
    assert (start!=apply("peer")).any(-1).sum()==1


def test_temporal_history_and_gradient_access():
    torch.manual_seed(517)
    model,x,a,b,r = example()
    history = torch.randn(*x.shape[:-1],16,requires_grad=True)
    for mode in ("temporal","peer"):
        op = model(x,a,b,r,history,mode=mode)
        assert op.replace.shape == a.now.shape
        loss = vector(op).square().mean()
        norms = torch.autograd.grad(loss, (history,*model.parameters()))
        assert all(g.norm()>0 and g.isfinite().all() for g in norms)
