"""CPU shape, cost, isolation and parity tests. No optimizer or task examples."""
import numpy as np
import pytest
import torch
from torch import nn

from experiments.answer_archive.reader import Reader, objective, representatives
from experiments.normalized import contrast
from experiments.normalized.selection import KINDS, Selector, baseline, choose, complexity, exact_loss


def panel():
    rng = torch.Generator().manual_seed(27)
    x = torch.randint(6,(3,72),generator=rng)
    g = torch.randint(6,(3,8,3,72),generator=rng).byte()
    e = 600+40*torch.randn((3,8,3),generator=rng)
    y = torch.zeros_like(x)
    g[0,6,1] = 0                # One correct.
    g[0,2,2] = 0                # Same answer at a second time.
    g[1] = 0                    # All correct. Last panel has no correct solution.
    return x,g,e,y


def probe(kind):
    # A nonzero head prevents a vacuous score-independence or gradient check.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(701)
        model = Selector(kind,shape=(8,9)).eval()
        with torch.no_grad():
            model.reader.confidence[-1].weight.normal_(0,.25)
            model.reader.frequency.normal_(0,.1)
    return model


def test_full_matches_original_reader_and_contrast_labels():
    x,g,e,y = panel()
    model = probe("full")
    assert type(model.reader) is Reader and model.reader.arm == "private"
    ref = Reader("private",shape=(8,9))
    ref.load_state_dict(model.reader.state_dict(), strict=True)
    flat,energy = contrast.as_time_major(g,e)
    result = model(x,g,e)
    original = ref(x,flat,energy)
    for name in ("score","valid_logit","extent","keep"):
        assert torch.equal(getattr(result,name),getattr(original,name))
    flags = torch.as_tensor(contrast.exact_flags(g.numpy(),y.numpy()))
    expected = flags.transpose(1,2).flatten(1,2)
    losses = exact_loss(result,g,y)
    for value,truth in zip(losses,objective(original,expected),strict=True):
        assert torch.equal(value,truth)
    answer,start,clock = choose(result,g)
    assert torch.equal(answer,flat[torch.arange(3),original.choose()])
    assert torch.equal(8*clock+start,original.choose())


@pytest.mark.parametrize("kind",KINDS)
def test_same_cost_prior_duplicate_rule_ties_and_membership(kind):
    x,g,e,_ = panel()
    # Candidate order is time-major, independent of start-major storage.
    g[:] = 0
    g[:,1::2] = 1
    e[:] = 615
    e[:,0,2] = 550
    e[:,6,0] = 550   # equal energy, same answer, earlier time
    e[:,3,0] = 550   # equal energy, different answer, earlier start
    result = Selector(kind,shape=(8,9))(x,g,e)
    flat,energy = contrast.as_time_major(g,e)
    assert torch.equal(result.keep,representatives(flat,energy))
    assert result.keep.nonzero()[:,1].tolist() == [3,6]*3
    assert (result.valid_logit == 0).all() and (result.extent == 0).all()
    for method in ("energy","vote"):
        answer,start,clock = baseline(g,e,method)
        assert answer.eq(1).all() and start.eq(3).all() and clock.eq(0).all()
        assert all(torch.equal(a,b) for a,b in zip(choose(result,g),(answer,start,clock),strict=True))
    # A majority before deduplication can overrule minute energy differences.
    g[:,1,0] = 0
    e[:,3,0] = 549
    assert baseline(g,e,"energy")[0].eq(1).all()
    assert baseline(g,e,"vote")[0].eq(0).all()
    blind = Selector(kind,shape=(8,9),use_energy=False)
    assert blind(x,g).choose().eq(0).all()
    with pytest.raises(ValueError,match="omit energy"):
        blind(x,g,e)


@pytest.mark.parametrize("kind",KINDS)
def test_score_is_private_and_time_energy_and_symbol_counts_are_shared(kind):
    x,g,e,_ = panel()
    model = probe(kind)
    values = []
    handle = model.reader.confidence.register_forward_pre_hook(lambda module,inputs: values.append(inputs[0]))
    result = model(x,g,e)
    handle.remove()
    flat,energy = contrast.as_time_major(g,e)
    raw = torch.nn.functional.one_hot(x,6).sum(1)
    counts = torch.nn.functional.one_hot(flat.long(),6).sum(2)-raw[:,None]
    clocks = torch.eye(3).repeat_interleave(8,dim=0).expand(3,-1,-1)
    torch.testing.assert_close(values[0][...,-10:-7],clocks)
    torch.testing.assert_close(values[0][...,-7],(energy-600)/40)
    torch.testing.assert_close(values[0][...,-6:],counts.float()/np.sqrt(72))
    e[0,4,0] = -1.e3
    g[0,4,0] = 0
    result2 = model(x,g,e)
    same = result.score == result2.score
    assert not same[0,4] and same.sum() == same.numel()-1


def test_patch_control_cannot_resolve_arrangement_beyond_single_patch():
    x,g,e,_ = panel()
    # Two equal-histogram candidates with the same central patch but a swap
    # outside it. A common energy and input remove all scalar differences.
    x[0] = 0
    g[0,0,0] = 0
    g[0,0,0,4*9+6] = 1
    g[0,1,0] = 0
    g[0,1,0,0] = 1
    e[0,:2,0] = 600
    for kind in ("local","full"):
        model = probe(kind)
        outputs = []
        handle = model.reader.local.register_forward_hook(lambda m,i,out: outputs.append(out))
        model(x,g,e)
        handle.remove()
        center = outputs[0][:2,:,4,4]
        if kind == "local":
            torch.testing.assert_close(center[0],center[1],atol=2e-6,rtol=0.)
        else:
            assert not torch.allclose(center[0],center[1],atol=2e-6,rtol=0.)
    scalar = probe("scalar")
    result = scalar(x,g,e)
    assert result.score[0,0] == result.score[0,1]
    order = torch.randperm(72)
    assert torch.equal(result.score,scalar(x[:,order],g[...,order],e).score)


@pytest.mark.parametrize("kind,parameters,macs",[
    ("full",44260,37859280),("local",44644,37859280),("scalar",2312,2256)])
def test_all_parameter_tensors_active_and_projection_macs_match_forward(kind,parameters,macs):
    assert complexity(Selector(kind)) == dict(parameters=parameters,projection_macs=macs,
                                               panel_projection_macs=macs*24)
    model = probe(kind)
    x,g,e,y = panel()
    cost = []
    def hook(layer, inputs, output):
        n = output.numel()//layer.weight.shape[0]
        cost.append(n*layer.weight.numel())
    handles = [m.register_forward_hook(hook) for m in model.reader.modules()
               if isinstance(m,(nn.Conv2d,nn.Linear))]
    decision = model(x,g,e)
    for h in handles:
        h.remove()
    assert sum(cost) == len(x)*complexity(model)["panel_projection_macs"]
    loss,metrics = exact_loss(decision,g,y)
    assert torch.isfinite(metrics).all()
    gradients = torch.autograd.grad(loss,tuple(model.parameters()))
    assert all(torch.isfinite(grad).all() and grad.abs().sum()>0 for grad in gradients)


def test_wrong_grid_order_invalid_token_or_nonfinite_energy_rejected():
    x,g,e,_ = panel()
    scorer = Selector("local",shape=(8,9))
    with pytest.raises(ValueError,match="8,3"):
        scorer(x,g.transpose(1,2),e.transpose(1,2))
    with pytest.raises(ValueError,match="tokens"):
        scorer(x-10,g,e)
    with pytest.raises(ValueError,match="energies"):
        scorer(x,g,e*torch.nan)
    with pytest.raises(ValueError):
        scorer(x,g)
