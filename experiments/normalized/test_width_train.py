"""Small synthetic CPU fixtures only. No solver weights, optimizer or training data."""
import json

import pytest
import torch

from . import width_train as w


class Fake(torch.nn.Module):
    def input_embeddings(self, tokens):
        return torch.nn.functional.one_hot(tokens.long(),6).float()

    def fresh(self,base,x):
        return torch.randn_like(x)

    def decode(self,z):
        return z

    def energy(self,base,z,x):
        return 600 - z.sum((1,2))

    def step(self,base,z,x,eps):
        return .9*z + .03*x + eps


def independent_early(ops,x,draw):
    # Same two registered streams, this time packed as sixteen live starts.
    state = w.a.begin(ops,ops,x,draw,16)
    w.a.reset(x.device,draw+1)
    extra = torch.Generator(device=x.device).manual_seed(draw+11)
    for _ in range(21):
        eps = w.a.noise(state,state.z,2,extra)
        state.z = ops.step(ops,state.z,state.x,eps)
    return w.a.observe(ops,ops,state)


def test_rollout_order_prefix_tail_and_replay():
    m = Fake().eval()
    x = torch.randint(0,6,(19,12))
    draw = w.training_draw(17,0)
    assert draw == 47700000
    first = w.a.prefix(m,m,x[:16],draw,8)[1]
    g,e = w.collect(m,m,x,17,first.y,first.e)
    assert g.shape == (19,16,12) and e.shape == (19,16)
    b = torch.cat((x[16:],x[16:17].expand(13,-1)))
    for i,chunk in enumerate([x[:16],b]):
        bank = independent_early(m,chunk,draw+100*i)
        n = len(g[16*i:])
        assert torch.equal(g[i*16:(i+1)*16],bank.y[:n])
        assert torch.equal(e[i*16:(i+1)*16],bank.e[:n])
    with pytest.raises(ValueError,match="does not replay"):
        w.collect(m,m,x,17,first.y,first.e+1)
    with pytest.raises(ValueError,match="does not replay"):
        w.collect(m,m,x,17,first.y+1,first.e)
    with pytest.raises(ValueError,match="frozen"):
        w.collect(m,m.train(),x,17,first.y,first.e)


def fake_panels():
    y = torch.randint(0,6,(2,17,8,3,6),dtype=torch.uint8)
    e = 600+torch.randn(2,17,8,3)
    g = torch.randint(0,6,(2,17,16,6),dtype=torch.uint8)
    h = 600+torch.randn(2,17,16)
    return (g,h),(y,e)


def test_four_terminal_panels_and_reference_alignment():
    fresh, archived = fake_panels()
    panes = w.endpoints(fresh,archived)
    assert [g.shape[2] for g,e in panes] == [16,8,4,4]
    idx = torch.tensor([2,4,5])
    ck = torch.tensor([1,0,1])
    sliced = w.batch(panes,ck,idx)
    assert torch.equal(sliced[0][0],fresh[0][ck,idx])
    for j,k in enumerate([8,4,4]):
        g,e = sliced[j+1]
        assert torch.equal(g,archived[0][ck,idx,:k,j])
        assert torch.equal(e,archived[1][ck,idx,:k,j])
    with pytest.raises(ValueError,match="misaligned"):
        w.endpoints((fresh[0][:,:16],fresh[1]),archived)


def test_clock_neutral_exports_and_init():
    m = w.blind(17)
    assert not m.reader.clock.any()
    assert "clock" not in m.reader.state_dict()
    torch.manual_seed(310017)
    native = w.selection.Selector("local")
    for p,q in zip(m.parameters(),native.parameters(),strict=True):
        assert torch.equal(p,q)
    ck = w.selection.LocalReader()
    ck.load_state_dict(m.reader.state_dict(),strict=True)
    ck.clock.zero_()
    assert torch.equal(ck.clock,m.reader.clock)


def test_budget_local_dedup_and_equal_gradient_weights():
    torch.manual_seed(444)
    net = w.selection.Selector("local",shape=(2,3))
    net.reader.clock.zero_()
    x = torch.randint(0,6,(2,6))
    ref = torch.ones_like(x)
    panes = []
    for j,k in enumerate([16,8,4,4]):
        g = torch.zeros(2,k,6,dtype=torch.uint8)
        g[:,0] = 1
        g[:,1] = 1
        if j==3:
            g[:] = 1
        e = torch.full((2,k),600.)
        e[:,1] = 599-j
        panes.append((g,e))
    loss, stats = w.losses(net,x,ref,panes)
    expected = []
    for g,e in panes:
        d = w.read(net,x,g,e)
        assert not d.keep[:,0].any() and d.keep[:,1].all()
        assert (d.choose()==1).all()
        expected.append(w.selection.objective(d,(g==ref[:,None]).all(-1))[0])
    assert torch.equal(stats[:4],torch.stack(expected))
    assert torch.equal(loss,torch.stack(expected).mean())
    assert stats[4:].tolist() == [2,2,2,0]
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.reader.cost.grad.abs() > 0


def test_final_diagnostic_and_progress(tmp_path):
    model = w.selection.Selector("local",shape=(2,3)).eval()
    model.reader.clock.zero_()
    x = torch.randint(0,6,(17,6))
    fake = w.endpoints(*fake_panels())
    for y,e in fake:
        y[:,:,0] = x
        e[:,:,0] = 500
    report = w.diagnostic(model,x,x,fake,torch.arange(17))
    assert set(report)==set(w.NAMES)
    for entry in report.values():
        assert entry["available"]==entry["exact"]==entry["energy"]==34
        assert entry["by_checkpoint"]["exact"]==[17,17]
    w.progress(tmp_path,"collect",2,10,w.time.monotonic()-60)
    data = json.loads((tmp_path/"progress.json").read_text())
    assert data["step"]==2 and data["total"]==10
    assert data["eta_minutes"]==pytest.approx(4.,abs=.01)
