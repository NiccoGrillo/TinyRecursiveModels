"""Synthetic CPU parity and accounting only. No weights, labels or GPU runs."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import contrast, selector_deploy as d
from .selection import KINDS, Selector, baseline, choose


@pytest.fixture
def example(monkeypatch):
    # Two padded batches of tiny synthetic inputs. Mock only timing and CUDA
    # accounting, leaving the public GPU-only entry point unchanged.
    monkeypatch.setattr(d,"ROWS",19)
    monkeypatch.setattr(torch.cuda,"synchronize",lambda:None)
    monkeypatch.setattr(torch.cuda,"reset_peak_memory_stats",lambda:None)
    monkeypatch.setattr(torch.cuda,"memory_allocated",lambda:100)
    monkeypatch.setattr(torch.cuda,"max_memory_allocated",lambda:175)
    monkeypatch.setattr(torch.cuda,"max_memory_reserved",lambda:250)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(321)
        tokens = torch.randint(1,5,(19,12),dtype=torch.int32)
        models = {k:Selector(k,shape=(3,4)).to(memory_format=torch.channels_last).eval() for k in KINDS}
        with torch.no_grad():
            for m in models.values():
                m.reader.confidence[-1].weight.normal_(0,.1)
                m.reader.frequency.normal_(0,.1)
    calls = []

    def prefix(ops,base,x,draw,starts):
        assert not torch.is_grad_enabled() and starts == 8 and x.shape == (16,12)
        calls.append((x.clone(),draw))
        return x,None

    def finish(ops,base,x,bank,last):
        assert last == 168
        indices = torch.arange(24)[None].expand(len(x),-1)
        g = x[:,None].expand(-1,24,-1).byte().clone()
        g[:,:,0] = indices%6
        g[:,:,1] = indices//6
        g[:,0:2] = g[:,2:3]
        # A vote for grid 2. Energy prefers a different late winner.
        e = 650.+x[:,0:1]-indices.float()
        return SimpleNamespace(y=g,e=e)

    driver = SimpleNamespace(BATCH=16,prefix=prefix,finish=finish)
    return (torch.nn.Identity().eval(),tokens,53,models,driver,None),calls


def test_same_panel_as_contrast_independent_stream_and_full_timing(example):
    args,calls = example
    base,tokens,seed,models,adaptive,ops = args
    arrays,timing = d._deploy(*args)
    json.dumps(timing,allow_nan=False)
    assert timing["methods"] == ["full","local","scalar","energy","vote"]
    assert timing["probe_exact"] and timing["full_replay_exact"]
    assert timing["rows"] == 19 and timing["batch"] == 16 and timing["padded_rows"] == 13
    assert timing["depth"] == 168 and timing["total_steps"] == 1344
    assert timing["executed_steps"] == 32*1344 and timing["warmup_steps"] == 16*1344
    assert [v for x,v in calls] == [91300000,91300000,91300100]
    assert torch.equal(calls[-1][0][3:],tokens[16:17].expand(13,-1))
    assert arrays["grids"].shape == (19,8,3,12) and arrays["energy"].shape == (19,8,3)
    assert arrays["choices"].shape == (19,5) and arrays["choices"].dtype == np.uint8
    assert timing["full_end_to_end"]["seconds"] > timing["generation"]["seconds"] > 0
    for arm,record in timing["scoring"].items():
        assert record["batches"] == 2 and record["ms"] == 1000*record["seconds"]/19
        assert record["peak_bytes"] == 175 and record["extra_bytes"] == 75
        assert timing["additive_ms"][arm] == record["ms"]+timing["generation"]["ms"]
    # The stub's output is independent of the RNG stream, so the two loaders
    # must agree on every position, clock and start despite different draws.
    g,e = contrast._collect(base,tokens,seed,adaptive,ops)
    assert [v for x,v in calls[-2:]] == [51300000,51300100]
    np.testing.assert_array_equal(arrays["grids"],g)
    np.testing.assert_array_equal(arrays["energy"],e)
    np.testing.assert_array_equal(arrays["choices"][:,3:],np.tile([23,2],(19,1)))
    g,e = torch.from_numpy(g),torch.from_numpy(e)
    with torch.no_grad():
        for i,k in enumerate(d.METHODS):
            answer,start,clock = (choose(models[k](tokens,g,e),g) if k in KINDS else baseline(g,e,k))
            pick = arrays["choices"][:,i]
            np.testing.assert_array_equal(pick,8*clock+start)
            assert torch.equal(answer,g[torch.arange(19),pick.astype(int)%8,pick.astype(int)//8])


def test_replay_checks_energies_as_well_as_grids(example):
    args,calls = example
    driver = args[4]
    original = driver.finish
    def changed(*a,**kw):
        bank = original(*a,**kw)
        bank.e += len(calls)
        return bank
    driver.finish = changed
    with pytest.raises(ValueError,match="exact replay"):
        d._deploy(*args)


def test_inplace_mutation_of_common_bank_fails(example):
    args,_ = example
    def edit(model, inputs):
        inputs[2].add_(1)
    args[3]["local"].register_forward_pre_hook(edit)
    with pytest.raises(ValueError,match="changed shared inputs"):
        d._deploy(*args)


def test_bad_score_fails_before_reporting(example):
    args,_ = example
    with torch.no_grad():
        args[3]["scalar"].reader.cost.fill_(torch.nan)
    with pytest.raises(ValueError,match="nonfinite selector"):
        d._deploy(*args)


def test_public_api_has_no_cpu_fallback(example):
    args,calls = example
    with pytest.raises(ValueError,match="CUDA int32"):
        d.run(*args)
    assert not calls
