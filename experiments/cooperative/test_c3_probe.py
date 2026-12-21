"""Synthetic controls for the same-layout C3 probe. No training or data files."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ..answer_archive.reader import Decision, representatives
from . import c3_probe as probe
from .test_rollout import fixture


class Reader(nn.Module):
    kind = "no_energy"
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self,x,grids,energy,clocks):
        assert not torch.is_grad_enabled() and clocks == 1 and not energy.any()
        self.calls += 1
        # A toy ranker preferring higher symbols. No labels enter the reader.
        score = grids.float().mean(-1)
        return Decision(score,score,energy,representatives(grids,energy))


def strict(x,y,grids):
    assert grids.shape == (2+len(probe.ARMS),4,len(x),x.shape[1])
    return (grids == y[None,None]).all(-1)


class Dev(dict):
    def __init__(self,x,reader):
        super().__init__(x=x,y=torch.full_like(x,5))
        self.reader = reader

    def __getitem__(self,k):
        assert k in ("x","y"),"cached trajectories must not be used"
        if k == "y":
            assert self.reader.calls == len(probe.PANELS)*(probe.N//probe.BATCH)
        return super().__getitem__(k)


def test_exact_replay_and_complementarity_with_a_known_gain(monkeypatch):
    source_draws,recipient_draws = [],[]
    def source_bank(model,x,draw):
        torch.rand(3)
        source_draws.append(draw)
        b = draw%100 == 20
        # A protects case 0, B protects case 1. Each has all four copies.
        good = x[:,0]==(2 if b else 1)
        g = (good*4+1).byte()[:,None,None].expand(len(x),4,x.shape[1])
        return dict(p=torch.full((len(x),4,x.shape[1],3,6),2. if b else 1.),grid=g)
    class Guide(nn.Module):
        def forward(self,inp,lag,z,own,history,edges,roles,arm,round_id):
            return history[...,round_id,:1]
    def deploy(model,guide,tokens,p,draw,mode):
        assert not torch.is_grad_enabled()
        recipient_draws.append(draw)
        x = torch.zeros(4*len(tokens),tokens.shape[1],1)
        fields = [guide(None,None,None,None,p,None,None,mode,i) for i in range(2)]
        if mode == "off":
            fields = [f*0 for f in fields]
        # Advice from A creates a new good grid for case 1, B for case 0.
        good = tokens[:,0,None]+fields[0][:,:,0,0]==3
        if mode=="off":
            good.zero_()
        grid = (good*4+1).byte()[:,:,None].expand(-1,-1,tokens.shape[1])
        logits = [torch.cat((f,-f),-1).log_softmax(-1) for f in fields]
        return SimpleNamespace(x=x,fields=fields,grid=grid,logp=logits[1],intermediate=logits)
    monkeypatch.setattr(probe,"_tools",lambda:(source_bank,strict))
    monkeypatch.setattr(probe.rollout,"deploy",deploy)
    reader = Reader().eval()
    x = (torch.arange(256)%4+1)[:,None].expand(-1,5)
    bank = {"dev":Dev(x,reader)}
    before = torch.get_rng_state()
    out = probe.probe(nn.Identity().eval(),Guide().eval(),nn.Identity().eval(),reader,bank)
    json.dumps(out,allow_nan=False)
    assert torch.equal(before,torch.get_rng_state())
    assert out["layouts"] == 128 and out["workers"] == 512
    assert out["file_start"] == 768 and out["file_stop_exclusive"] == 896
    assert out["solver_steps_per_layout"] == (2+len(probe.ARMS))*4*42
    assert len(source_draws) == len(set(source_draws)) == 32
    assert len(recipient_draws) == 16*len(probe.ARMS)
    assert len(set(recipient_draws)) == 16 and set(recipient_draws).isdisjoint(source_draws)
    for i in range(16):
        assert source_draws[2*i:2*i+2] == [probe.FIRST_DRAW+100*i+o for o in (0,20)]
        assert recipient_draws[i*len(probe.ARMS)] == probe.FIRST_DRAW+100*i+40
    assert out["donors"]["changed_histories"] == 512
    assert out["donors"]["changed_grids"] == 256
    for method in ("repeat","permuted"):
        assert out["sensitivity"][method]["changed_grids"] == 0
        assert out["sensitivity"][method]["write_1_changed_cells"] == 0
        assert out["panels"][method]["answers_changed_vs_AA"] == 0
    assert out["sensitivity"]["B"]["changed_grids"] == 256
    assert out["sensitivity"]["B"]["gains"] == out["sensitivity"]["B"]["losses"] == 128
    assert out["sensitivity"]["B"]["write_1_rms_difference"] == 1
    assert out["sensitivity"]["B"]["write_2_changed_support"] == 0
    assert out["sensitivity"]["B"]["step_18_mean_cell_tv"] > 0
    assert out["sensitivity"]["second_B"]["write_1_changed_cells"] == 0
    assert out["sensitivity"]["second_B"]["write_2_changed_cells"] == 512*5
    assert out["sensitivity"]["first_B"]["write_2_changed_cells"] == 0
    assert out["sensitivity"]["off"]["write_1_active_other"] == 0
    assert out["panels"]["AA"]["new_coverage"] == out["panels"]["BB"]["rescues"] == 32
    for key in ("matched_vs_crossed","matched_vs_off"):
        for metric in ("available","selected"):
            assert out[key][metric] == dict(matched=128,baseline=64,gains=64,losses=0,
                                          layouts_improved=64,layouts_harmed=0,delta_pp=25.)
        assert out[key]["answer_changes"] == 64


def test_actual_c3_and_controller_on_tiny_cpu_tensors(monkeypatch):
    linked,guide,x,_ = fixture(monkeypatch)
    linked.requires_grad_(False).eval()
    guide.eval()
    reader = Reader().eval()
    monkeypatch.setattr(probe,"N",8)
    def source(model,x,draw):
        generator = torch.Generator().manual_seed(draw)
        return dict(p=torch.randn(8,4,16,3,6,generator=generator).softmax(-1).half(),
                    grid=torch.randint(1,6,(8,4,16),generator=generator).byte())
    monkeypatch.setattr(probe,"_tools",lambda:(source,strict))
    bank = dict(dev=Dev(x.repeat(4,1),reader))
    result = probe.probe(linked,guide,nn.Identity().eval(),reader,bank)
    json.dumps(result,allow_nan=False)
    repeat = result["sensitivity"]["repeat"]
    assert repeat["step_42_mean_cell_tv"] == 0 and repeat["changed_grids"] == 0
    assert result["sensitivity"]["second_B"]["write_1_changed_cells"] == 0
    assert result["sensitivity"]["second_B"]["step_18_changed_workers"] == 0
    assert not result["matched_vs_crossed"]["selected"]["gains"]
    assert not result["matched_vs_crossed"]["selected"]["losses"]
    with pytest.raises(ValueError,match="frozen"):
        probe.probe(linked,guide.train(),nn.Identity().eval(),reader,bank)
