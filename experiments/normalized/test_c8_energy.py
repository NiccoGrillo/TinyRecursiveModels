"""CPU checks for role folding, scoped initialization and mixed derivatives."""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from . import c8_energy as c8


class CastedLinear(nn.Module):
    """Fixture with the release's cast convention and an identifiable initializer."""
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        assert not bias
        self.weight = nn.Parameter(torch.empty(out_features,in_features).normal_(std=.02))
        self.bias = None

    def forward(self, x):
        return F.linear(x,self.weight.to(x.dtype))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = CastedLinear(4,4,False)
        self.mlp = nn.Module()
        self.mlp.up_proj = CastedLinear(4,8,False)
        self.mlp.down_proj = CastedLinear(8,4,False)

    def forward(self, x):
        h = x + self.self_attn.o_proj(x)
        return h + self.mlp.down_proj(F.silu(self.mlp.up_proj(h)))


class Energy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(),Block()])

    def forward(self,z,x,cos_sin=None):
        h = z + x
        for layer in self.layers:
            h = layer(h)
        return F.softplus(h).sum((1,2))


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(173)
        m = nn.Module()
        m.model = nn.Module()
        m.model.inner = nn.Module()
        m.model.inner.level = nn.Module()
        m.model.inner.level.energy = Energy()
        return m


def energy(m):
    return m.model.inner.level.energy


def sample(rows=6):
    gen = torch.Generator().manual_seed(7)
    return tuple(torch.randn(rows,3,4,generator=gen) for _ in range(3))


def test_scoped_rng_identity_constructor_order_and_counts():
    head = fixture()
    before = dict(head.named_parameters())
    saved = torch.random.get_rng_state()
    assert c8.install(head,True,93) is head
    assert torch.equal(torch.random.get_rng_state(),saved)
    after = dict(head.named_parameters())
    assert all(v is after[k] for k,v in before.items())
    added = [v for k,v in after.items() if k.endswith(".other")]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(93)
        expected = [CastedLinear(width,4,False).weight for width in (4,8,4,8)]
    assert len(added)==4 and all(torch.equal(p,q) for p,q in zip(added,expected))
    assert len({p.data_ptr() for p in after.values()})==len(after)
    assert c8.counts(head)==dict(total=256,native=160,shared=64,extra=96,per_role=96)
    tied = c8.install(fixture(),False,93)
    assert c8.counts(tied)==dict(total=160,native=160,shared=160,extra=0,per_role=0)
    assert set(tied.state_dict())==set(before)
    assert torch.equal(torch.random.get_rng_state(),saved)


@pytest.mark.parametrize("split",[False,True])
def test_role_order_cast_and_native_views(split):
    head = c8.install(fixture(),split,44)
    source = head.state_dict()
    a,b = (c8.native(source,r) for r in ("a","b"))
    assert set(a)==set(b)==set(fixture().state_dict())
    assert all(a[k] is source[k] for k in a)
    assert sum(a[k] is not b[k] for k in a)==4*split
    x,z,_ = sample()
    expected = []
    for i,weights in enumerate((a,b)):
        original = fixture()
        original.load_state_dict(weights,strict=True)
        expected.append(energy(original)(z.chunk(2)[i],x.chunk(2)[i]))
    torch.testing.assert_close(energy(head)(z,x),torch.cat(expected))
    if not split:
        torch.testing.assert_close(energy(head)(z,x),energy(fixture())(z,x))
    layer = energy(head).layers[0].self_attn.o_proj
    y = layer(z.bfloat16())
    assert y.dtype==torch.bfloat16 and torch.isfinite(y).all()
    assert torch.equal(y[:3], F.linear(z[:3].bfloat16(),layer.weight.bfloat16()))
    es = energy(head).state_dict()
    assert set(c8.native(es,"b")) == set(energy(fixture()).state_dict())


def test_each_half_has_its_own_gradient_and_the_shared_part_gets_both():
    m = energy(c8.install(fixture(),True,444)).double()
    z,x,_ = (t.double() for t in sample())
    p = m.layers[0]
    params = [p.self_attn.o_proj.weight,p.self_attn.o_proj.other,p.mlp.up_proj.weight]
    values = m(z,x)
    ga = torch.autograd.grad(values[:3].sum(),params,retain_graph=True)
    gb = torch.autograd.grad(values[3:].sum(),params,retain_graph=True)
    both = torch.autograd.grad(values.sum(),params)
    assert ga[0].abs().sum()>0 and ga[1].count_nonzero()==0
    assert gb[0].count_nonzero()==0 and gb[1].abs().sum()>0
    assert ga[2].abs().sum()>0 and gb[2].abs().sum()>0
    torch.testing.assert_close(ga[2]+gb[2],both[2])


def derivatives(m,z,x,v,compiled=False):
    """Match the two-row energy check with explicit parameters and a mixed HVP."""
    names, weights = zip(*m.named_parameters())
    zz = z.detach().requires_grad_()
    if compiled:
        def energy_grad(state,inputs,params):
            def scalar(t):
                return torch.func.functional_call(m,dict(zip(names,params)),
                                                  (t,inputs),{"cos_sin":None}).sum()
            return torch.func.grad(scalar)(state)
        g = torch.compile(energy_grad,backend="eager",fullgraph=True,dynamic=False)(zz,x,list(weights))
    else:
        g, = torch.autograd.grad(m(zz,x).sum(),zz,create_graph=True)
    return g, *torch.autograd.grad((g*v).sum(),[zz,*weights])


@pytest.mark.parametrize("split",[False,True])
def test_functional_compiled_second_order_probe(split):
    m = energy(c8.install(fixture(),split,993)).double()
    z,x,v = (t.double() for t in sample(2))
    ref = derivatives(m,z,x,v)
    got = derivatives(m,z,x,v,compiled=True)
    assert len(got)==len(ref)==len(list(m.parameters()))+2
    for p,q in zip(got,ref):
        assert torch.isfinite(q).all() and q.abs().sum()>0
        torch.testing.assert_close(p,q)
    if not split:
        original = derivatives(energy(fixture()).double(),z,x,v)
        for p,q in zip(got,original):
            torch.testing.assert_close(p,q)


def test_wrong_batch_invalid_folds_and_reinstallation():
    head = c8.install(fixture(),True,73)
    with pytest.raises(ValueError,match="two equal"):
        energy(head)(*sample(3)[:2])
    with pytest.raises(ValueError,match="fresh"):
        c8.install(head,True,73)
    s = dict(head.state_dict())
    with pytest.raises(ValueError,match="role must"):
        c8.native(s,"z")
    other = next(k for k in s if k.endswith(".other"))
    s[other] = s[other][:1]
    with pytest.raises(ValueError,match="incompatible"):
        c8.native(s,"b")
    s.pop(other)
    with pytest.raises(ValueError,match="four original"):
        c8.native(s,"a")
    bad = copy.deepcopy(fixture())
    bad.model.inner.level._compiled_energy_grad = True
    with pytest.raises(ValueError,match="before compiling"):
        c8.install(bad,True,73)
