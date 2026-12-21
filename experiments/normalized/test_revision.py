"""Synthetic CPU contracts only. Nonzero probes exercise an untrained communication path."""
import pytest
import torch

from experiments.normalized.revision import Proposals, Revision, candidates


def example(k=4, t=3, l=12, v=6):
    rng = torch.Generator().manual_seed(751)
    tokens = torch.randint(v,(2,l),generator=rng)
    weights = torch.randn(2,k,t,l,v,generator=rng)
    return Proposals(tokens,weights.softmax(-1),torch.linspace(.25,1,t))


def active():
    # Identity initialization alone would make a leakage test vacuous.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        model = Revision(width=16,slots=3,rounds=2)
        with torch.no_grad():
            model.delta.weight.normal_(0,.45)
    return model


@pytest.mark.parametrize("k,t,l,v,layout", [(1,1,7,3,None),(3,2,20,7,(4,5)),(2,3,81,11,(9,9))])
def test_initial_parity_and_hard_grid_adaptation(k,t,l,v,layout):
    batch = example(k,t,l,v)
    ids = batch.probability.argmax(-1)
    hard = Proposals.from_ids(batch.tokens,ids,batch.time,v)
    model = Revision(width=12,slots=2)
    for source in (batch,hard):
        for mode in ("linked","private","marginal"):
            updated = model(source,mode=mode,layout=layout)
            assert torch.equal(updated.argmax(-1),ids[:,:,-1])
            torch.testing.assert_close(updated.exp().sum(-1),torch.ones(2,k,l))
    originals = candidates(batch)
    augmented = candidates(batch,updated)
    assert torch.equal(augmented.grids[:,:k*t],originals.grids)
    assert torch.equal(augmented.grids[:,k*t:],ids[:,:,-1])
    assert torch.equal(augmented.time[:k*t],batch.time.repeat(k))
    assert torch.equal(augmented.time[k*t:],batch.time[-1].expand(k))


def test_singleton_and_identical_attempts_are_equivalent():
    model = active()
    batch = example(k=1)
    single = model(batch,mode="private")
    repeat = Proposals(batch.tokens,batch.probability.expand(-1,4,-1,-1,-1),batch.time)
    for mode in ("linked","marginal","private"):
        torch.testing.assert_close(model(batch,mode=mode),single)
        torch.testing.assert_close(model(repeat,mode=mode),single.expand(-1,4,-1,-1))


@pytest.mark.parametrize("mode", ["linked","marginal","private","swap"])
def test_attempt_and_symbol_relabeling(mode):
    source, model = example(), active()
    order = torch.tensor([2,0,3,1])
    # New symbolic channel j holds the old symbol perm[j]. Relabel inputs too.
    perm = torch.tensor([4,1,2,0,5,3])
    changed = Proposals(perm.argsort()[source.tokens],
                        source.probability[:,order][...,perm],source.time)
    donor = torch.arange(4)[None,:,None].expand(2,4,12).clone()
    donor[:,:,::2] = donor[:,:,::2].roll(1,1)
    a = donor if mode == "swap" else None
    b = order.argsort()[donor[:,order]] if mode == "swap" else None
    lhs = model(source,mode=mode,layout=(3,4),donors=a)
    rhs = model(changed,mode=mode,layout=(3,4),donors=b)
    torch.testing.assert_close(lhs[:,order][...,perm],rhs,atol=3e-6,rtol=1e-5)


def test_information_isolation_has_nontrivial_positive_control():
    model = active()
    batch = example()
    p = batch.probability.requires_grad_()
    for mode in ("linked","private","marginal"):
        y = model(batch,mode=mode)
        grad, = torch.autograd.grad(y[0,0,0,0], p)
        assert not grad[1].any()      # No other puzzle contributes.
        assert grad[0,0].abs().sum() > 0
        if mode == "private":
            assert not grad[0,1:].any()
        else:
            assert grad[0,1:].abs().sum() > 0
    # Also test finite changes in the other proposals.
    other = p.detach().clone()
    other[:,1:] = other[:,1:].flip(-1)
    changed = Proposals(batch.tokens,other,batch.time)
    single = Proposals(batch.tokens,other[:,:1],batch.time)
    torch.testing.assert_close(model(batch,mode="private")[:,0],model(changed,mode="private")[:,0])
    torch.testing.assert_close(model(batch,mode="private")[:,:1],model(single,mode="private"))
    assert not torch.allclose(model(batch,mode="linked")[:,0],model(changed,mode="linked")[:,0])


def test_swap_changes_binding_without_changing_site_histories():
    source, model = example(), active()
    p = source.probability
    donors = torch.tensor([0,2,3,1])[None,:,None].expand(2,4,12).clone()
    linked = model(source,mode="linked")
    # Moving entire donor trajectories together simply reorders a set.
    torch.testing.assert_close(model(source,mode="swap",donors=donors),linked)
    donors[:,:,::2] = torch.arange(4)[None,:,None]
    swapped = model(source,mode="swap",donors=donors)
    # Anchor 0 is unchanged. Physically swap the other source trajectories
    # by position to verify that this is precisely what its memory reads.
    altered = Proposals(source.tokens,p.gather(1,donors[:,:,None,:,None].expand_as(p)),source.time)
    torch.testing.assert_close(swapped[:,0],model(altered,mode="linked")[:,0])
    torch.testing.assert_close(model(source,mode="marginal")[:,0],
                               model(altered,mode="marginal")[:,0])
    assert not torch.allclose(linked[:,0],swapped[:,0],atol=1e-7,rtol=1e-7)
    donors[:,1] = donors[:,0]
    with pytest.raises(ValueError,match="permutation"):
        model(source,mode="swap",donors=donors)


def test_ranker_receives_only_single_grids_and_preserves_original_scores():
    batch, model = example(), active()
    def reader(x,grid,time):
        assert x.ndim == grid.ndim == 2 and x.shape == grid.shape and time.ndim == 1
        return (x==grid).float().sum(-1)+time
    old = candidates(batch)
    for mode in ("linked","private"):
        new = candidates(batch,model(batch,mode=mode))
        assert torch.equal(new.scores(reader)[:,:old.grids.shape[1]],old.scores(reader))
        assert not new.scores(reader).requires_grad
    with pytest.raises(ValueError,match="one finite"):
        old.scores(lambda x,g,t: g)
    with pytest.raises(ValueError,match="evaluation mode"):
        old.scores(torch.nn.Identity())


def test_reject_ambiguous_clocks_or_bad_categories():
    data = example()
    for time in (torch.tensor([0.,.5,.5]),torch.tensor([0.,.9,1.1]),torch.tensor([0.,.5])):
        with pytest.raises(ValueError):
            Proposals(data.tokens,data.probability,time)
    for p in (data.probability*2, data.probability*torch.nan):
        with pytest.raises(ValueError):
            Proposals(data.tokens,p,data.time)
    with pytest.raises(ValueError):
        Proposals(data.tokens+30,data.probability,data.time)
    model = active()
    with pytest.raises(ValueError):
        model(data,mode="private",donors=torch.tensor(0))
    with pytest.raises(ValueError):
        model(data,mode="linked",layout=(9,9))
