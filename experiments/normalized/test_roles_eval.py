"""C7 evaluation contracts. Synthetic CPU fixtures only."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import roles_eval as ev, roles_model, mix_roll
from .test_mix_eval import Ops, example


class FakeWriter(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, tokens, probabilities):
        return torch.full_like(probabilities[:, :, 0], self.shift)


def corrected(ops, base, tokens, draw, writer, lift, gain):
    assert not torch.is_grad_enabled() and not writer.training
    state, group = mix_roll.prefix(ops, base, tokens, draw, 1)
    shift = writer(tokens, torch.zeros(*tokens.shape, 3, 6))[0,0,0].int()
    return ev.mix.a.Bank(group.e, ((group.y + shift) % 6).byte())


def fixture(seed):
    tokens, local = example(ev.BATCH+2)
    ops = Ops(0)
    writers = {k: FakeWriter(i+1).eval() for i,k in enumerate(roles_model.ARMS)}
    data,timing = ev.deploy(ops,ops,local.reader,tokens,seed,writers,None,1.,corrected)
    assert ops.work == ev.BATCH*(168 + 3*4*336)
    return data,timing,tokens


def test_replay_and_parity():
    data,timing,tokens = fixture(17)
    assert set(timing["live"]) == set(ev.POLICIES)
    assert all(t["ms_per_layout"]["total"]>0 for t in timing["live"].values())
    grids,choice = ev.validate(data,17,*tokens.shape)
    assert grids.shape == (len(tokens),4,8,12) and choice.shape == (len(tokens),4)
    assert (grids[:,0,4:] != grids[:,1,4:]).all()
    data["choice"][1,2] ^= 1
    with pytest.raises(ValueError,match="choice"):
        ev.validate(data,17,*tokens.shape)
    data["choice"][1,2] ^= 1
    data["grids"][0,2,0,0] ^= 1
    with pytest.raises(ValueError,match="protected"):
        ev.validate(data,17,*tokens.shape)
    data["grids"][0,2,0,0] ^= 1
    data["keep"][0,1,7] = ~data["keep"][0,1,7]
    with pytest.raises(ValueError,match="representative"):
        ev.validate(data,17,*tokens.shape)


def test_inactive_path_must_replay():
    tokens, local = example(ev.BATCH)
    ops = Ops(0)
    writers = {k: FakeWriter(1).eval() for k in roles_model.ARMS}
    def wrong(*args):
        group = corrected(*args)
        group.e[0,0] += 1
        return group
    with pytest.raises(ValueError,match="inactive"):
        ev.deploy(ops,ops,local.reader,tokens,17,writers,None,1.,wrong)


def test_actual_two_pulse_rollout_replays_and_keeps_first_four(monkeypatch):
    from . import roles_live
    tokens, local = example(ev.BATCH)
    ops = Ops(0)
    ops.training = False
    monkeypatch.setattr(roles_live, "probabilities", lambda base,z: base.decode(z).softmax(-1))
    writers = {k: FakeWriter(i+1).eval() for i,k in enumerate(roles_model.ARMS)}
    data,_ = ev.deploy(ops,ops,local.reader,tokens,17,writers,torch.eye(6),1.,roles_live.corrected)
    ev.validate(data,17,*tokens.shape)
    energy = data["energy"]
    assert (energy[:,1:,4:] != energy[:,:1,4:]).all()


def test_aggregate_consumes_saved_decisions(tmp_path,monkeypatch):
    fits = []
    for seed in ev.SEEDS:
        data, timing, tokens = fixture(seed)
        path = tmp_path/f"predictions-{seed}.npz"
        np.savez_compressed(path,**data)
        fits.append(dict(seed=seed,timing=timing,bank=ev.sha(path)))
    monkeypatch.setattr(ev.roles_score,"N",len(tokens))
    maze = SimpleNamespace(score_maze=lambda x,p,y:dict(shortest_path=np.array_equal(p,y)))
    # Synthetic all-retention references preserve every input cell.
    x = y = data["grids"][:,0,0]
    seal = dict(fits=fits)
    summary,receipts = ev.replay(tmp_path,maze,x,y,seal)
    assert len(receipts) == 3 and summary["seeds"] == list(ev.SEEDS)
    assert summary["timing"]["base"]["by_seed"] == [
        fit["timing"]["live"]["base"]["ms_per_layout"]["total"] for fit in fits]
    assert set(summary["policies"]) == set(ev.POLICIES)
    assert summary["policies"]["base"]["exact"]["available"]["n"] == 3*len(x)
    fits[0]["bank"] = "changed"
    with pytest.raises(ValueError,match="changed"):
        ev.replay(tmp_path,maze,x,y,seal)


def test_final_writer_and_source_identity(tmp_path,monkeypatch):
    parent = tmp_path/"123"
    parent.mkdir()
    monkeypatch.setattr(ev,"HERE",tmp_path)
    for name in ev.COMMON:
        (tmp_path/name).write_text(name)
    manifest = parent/"code.txt"
    manifest.write_text("".join(f"{ev.sha(tmp_path/f)}  {f}\n" for f in ev.COMMON))
    common = dict(gain=.5,step=2400,code=ev.sha(manifest))
    ema = {k:roles_model.Writer().state_dict() for k in roles_model.ARMS}
    weights = parent/"final.pt"
    torch.save(dict(**common,ema=ema),weights)
    (parent/"done.json").write_text(json.dumps(dict(**common,job="123",sha256=ev.sha(weights))))
    writers,meta = ev.restore(parent,device="cpu")
    assert meta["gain"] == .5 and meta["step"] == 2400
    for name,writer in writers.items():
        assert not writer.training and all(not p.requires_grad for p in writer.parameters())
        assert all(torch.equal(v,ema[name][k]) for k,v in writer.state_dict().items())
    (tmp_path/"mix_roll.py").write_text("different")
    with pytest.raises(ValueError,match="code"):
        ev.restore(parent,device="cpu")
    weights.write_bytes(b"corrupted")
    with pytest.raises(ValueError,match="weights"):
        ev.restore(parent,device="cpu")
