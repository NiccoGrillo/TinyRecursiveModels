import torch
from torch import nn
from .c5_model import Writer, EnergyHead


def fixture():
    with torch.random.fork_rng():
        torch.manual_seed(229)
        model = Writer(8,3,(3,4))
        x,lag,z = torch.randn(3,2,12,8)
        own = torch.randn(2,12,3,3).softmax(-1)
        donors = torch.randn(2,7,12,3,3).softmax(-1)
        return model,(x,lag,z,own,donors)


def test_histories():
    writer,data = fixture()
    donors = data[-1]
    run = lambda records,arm: writer(*data[:-1],records,arm)
    coeff = run(donors,"full")
    assert coeff.shape==(2,12,8) and coeff.dtype==torch.float32 and coeff.abs().max()<=1
    torch.testing.assert_close(coeff,run(donors[:,[2,0,3,1,6,4,5]],"full"))
    for arm in ("full","single","first4","private","endpoint"):
        altered = donors.clone()
        altered[:,6,5,0] = torch.tensor([1.,0.,0.])
        result = run(altered,arm)
        if arm=="full":
            assert not torch.equal(result[:,5], coeff[:,5])
        else:
            torch.testing.assert_close(result,run(donors,arm))
    for arm,records in (("single",donors[:,:1].expand_as(donors)),("private",data[-2][:,None].expand_as(donors)),
                        ("endpoint",donors[..., -1:,:].expand_as(donors))):
        torch.testing.assert_close(run(donors,arm),run(records,"full"))


def test_native_parity_and_terminal_gradient():
    writer,data = fixture()
    torch.manual_seed(127)
    head = EnergyHead(nn.Sequential(nn.Linear(8,8),nn.Tanh(),nn.Linear(8,1)),8)
    z = data[2].detach().requires_grad_()
    assert torch.equal(head(z),head.native(z))
    def terminal():
        state = z
        head.coeff = writer(*data,"full")
        try:
            for i in range(3):
                if i==2:
                    head.coeff = None
                grad, = torch.autograd.grad(head(state).sum(),state,create_graph=True)
                state = state - .15*grad
                state = state/state.square().mean((1,2),keepdim=True).sqrt()
            return (state*data[0]).sum()
        finally:
            head.coeff = None
    loss = terminal()
    params = (writer.coefficients[-1].weight,head.projection.weight)
    grads = torch.autograd.grad(loss,params)
    for param,grad in zip(params,grads):
        assert grad.norm()>1e-4
        direction = grad/grad.norm()
        initial = param.detach().clone()
        with torch.no_grad(): param.copy_(initial+.01*direction)
        plus = terminal().detach()
        with torch.no_grad(): param.copy_(initial-.01*direction)
        minus = terminal().detach()
        with torch.no_grad(): param.copy_(initial)
        torch.testing.assert_close((plus-minus)/.02,grad.norm(),rtol=.015,atol=.0002)
    assert head.coeff is None
