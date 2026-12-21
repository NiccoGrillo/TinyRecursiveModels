"""Synthetic, CPU-only inference and sealing tests. No answer file is needed."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.answer_archive.reader import Decision, representatives
from experiments.cooperative import evaluate as ev, fresh


def test_shards_keep_the_registered_global_batch_draws():
    for k in (1,2,3,5,17):
        bounds = [ev.bounds(i,k) for i in range(k)]
        assert [j for a,b in bounds for j in range(a,b)] == list(range(fresh.COUNT//fresh.BATCH))
    for seed in ev.SEEDS:
        for i in range(fresh.COUNT//fresh.BATCH):
            assert ev.draws(seed,i) == fresh.draws(seed,i)
    with pytest.raises(ValueError):
        ev.bounds(2,2)


def test_questions_only_and_schedule_guard(tmp_path,monkeypatch):
    for module in (ev,fresh):
        monkeypatch.setattr(module,"COUNT",32)
    monkeypatch.setattr(ev,"LENGTH",4)
    q = tmp_path/"questions.bin"
    q.write_bytes(b"SG #"*16+b"# SG"*16)
    m = tmp_path/"fresh.json"
    manifest = dict(draws=fresh.draw_manifest(),d4_disjoint=True,
                    test=dict(rows=32,seed=62092117),questions_sha256=ev.digest(q))
    m.write_text(json.dumps(manifest))
    x,_ = ev.inputs(tmp_path,ev.digest(m),1,2)
    assert np.array_equal(x,np.tile(np.arange(1,5),(16,1)))
    assert not (tmp_path/"test.csv").exists()
    q.write_bytes(b"# SG"*32)
    with pytest.raises(ValueError,match="questions"):
        ev.inputs(tmp_path,ev.digest(m),0,1)
    manifest["draws"]["schedule_sha256"] = "bad"
    m.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="schedule"):
        ev.inputs(tmp_path,ev.digest(m),0,1)


def test_ema_requires_hash_and_registered_configuration(tmp_path):
    p = tmp_path/"ema.pt"
    code = {name:"synthetic" for name in ("controller.py","rollout.py","c3train.py")}
    payload = dict(step=6000,config=dict(seed=17,arm="linked",code=code),
                   level=dict(w=torch.ones(2)),controller=dict(w=torch.ones(3)))
    torch.save(payload,p)
    receipt = ev.digest(p)
    assert ev.checkpoint(p,receipt,17,"linked",code)["step"] == 6000
    for args in [(p,"wrong",17,"linked",code),(p,receipt,53,"linked",code),
                 (p,receipt,17,"private",code),(p,receipt,17,"linked",{})]:
        with pytest.raises(ValueError):
            ev.checkpoint(*args)
    torch.save(dict(payload,step=5999),p)
    with pytest.raises(ValueError,match="step"):
        ev.checkpoint(p,ev.digest(p),17,"linked",code)
    torch.save(dict(payload,optimizer={},ema={}),p)
    with pytest.raises(ValueError,match="final EMA"):
        ev.checkpoint(p,ev.digest(p),17,"linked",code)


def systems(monkeypatch, calls):
    def source(base,x,seed):
        assert base == "frozen" and not torch.is_grad_enabled()
        g = x[:,None].expand(-1,4,-1).byte().clone()
        g[:,1,0] = 4
        return dict(grid=g,p=seed)

    def deploy(base,controller,x,p,draw,mode):
        assert not torch.is_grad_enabled() and draw == p+20
        method = "native" if base=="frozen" else mode
        calls.append((method,draw))
        if method=="native":
            assert controller is None and mode == "off"
        else:
            assert base == controller == ("linked" if method in ev.SENSITIVITY else method)
        grid = x[:,None].expand(-1,4,-1).byte().clone()
        if method != "native":
            grid[:,0,0] = 5
        raw = torch.zeros(4*len(x),x.shape[1],3)
        delta = torch.zeros(len(x),4,x.shape[1],3)
        if mode != "off":
            delta[:,:,0] = .25
        return SimpleNamespace(x=raw,fields=(delta,delta),grid=grid,
                               logp=torch.zeros(*grid.shape,6))

    def reader(x,grids,energy,clocks):
        assert clocks == 1 and not energy.any() and not torch.is_grad_enabled()
        s = grids[:,:,0].float()
        return Decision(s,s,energy,representatives(grids,energy))

    monkeypatch.setattr(ev.rollout,"deploy",deploy)
    return ev.Systems("frozen",reader,{m:(m,m) for m in ev.TRAINED},source)


def test_no_labels_matched_warm_timing_and_sealed_predictions(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,"LENGTH",9)
    calls = []
    bundle = systems(monkeypatch,calls)
    x = torch.ones(3*ev.BATCH,9,dtype=torch.long)
    arrays,times = ev.collect(bundle,x,17,0,3)
    assert len(calls) == 4*len(ev.METHODS)  # first batch repeated for parity
    assert arrays["methods"].tolist() == list(ev.METHODS)
    assert arrays["grid"].shape == (48,7,8,9)
    assert arrays["choice"][:,0].tolist() == [1]*48
    assert np.all(arrays["choice"][:,1:]==4)
    assert arrays["recipient_selected"][:,1:].all()
    assert arrays["recipient_changed"][:,1:,0].all()
    assert not arrays["recipient_changed"][:,0].any()
    assert not arrays["support"][:,[0,4]].any()
    assert np.all(arrays["support"][:,[1,2,3,5,6]]==1)
    for m in ev.METHODS:
        assert len(times[m]["seconds"]) == 3 and times[m]["ms"] > 0
    left,_ = ev.collect(bundle,x[:16],17,0,1)
    right,_ = ev.collect(bundle,x[16:],17,1,3)
    for key in arrays.keys()-{"methods"}:
        np.testing.assert_array_equal(arrays[key],np.concatenate([left[key],right[key]]))
    stub = SimpleNamespace(save_json=lambda path,obj: path.write_text(json.dumps(obj)))
    monkeypatch.setitem(sys.modules,"io_utils",stub)
    frozen = tmp_path/"frozen.json"
    frozen.write_text("{}")
    ev.seal(tmp_path,ev.digest(frozen),arrays,times)
    seal = json.loads((tmp_path/"sealed.json").read_text())
    assert seal["predictions"] == ev.digest(tmp_path/"predictions.npz")
    assert seal["timing"] == ev.digest(tmp_path/"timing.json")
    assert seal["inference_only"] and seal["protected_parity"] and seal["replay_parity"]
    with np.load(tmp_path/"predictions.npz",allow_pickle=False) as rec:
        assert set(rec.files) == {"methods","score","keep","choice","grid","support","rms",
                                  "indices","draws","recipient_selected","recipient_changed"}


def test_protected_grids_and_duplicate_choices_are_enforced(monkeypatch):
    monkeypatch.setattr(ev,"LENGTH",9)
    bundle = systems(monkeypatch,[])
    x = torch.ones(ev.BATCH,9,dtype=torch.long)
    rows = {m:ev.measure(bundle,x,ev.draws(17,0),m)[0] for m in ev.METHODS}
    ev.validate(rows)
    rows["linked"]["grid"][0,0,0] += 1
    with pytest.raises(ValueError,match="protected"):
        ev.validate(rows)
    rows["linked"]["grid"][0,0,0] -= 1
    rows["single"]["choice"][0] = 2
    with pytest.raises(ValueError,match="decision"):
        ev.validate(rows)


def test_real_controller_rollout_and_energy_free_reader_on_cpu(monkeypatch):
    from experiments.cooperative.test_rollout import fixture
    from experiments.reader_challenge.challengers import Challenger

    monkeypatch.setattr(ev,"LENGTH",16)
    base,net,x,p = fixture(monkeypatch)
    reader = Challenger("no_energy",shape=(4,4)).eval()
    with torch.no_grad():
        reader.confidence[-1].weight.normal_(0.,.25)
    protected = dict(p=p,grid=p[:,:,:,-1].argmax(-1).byte())
    bundle = ev.Systems(base.eval(),reader,{m:(base,net.eval()) for m in ev.TRAINED},
                        lambda *_:protected)
    rows = {m:ev.measure(bundle,x,ev.draws(53,0),m)[0] for m in ev.METHODS}
    ev.validate(rows)
    np.testing.assert_array_equal(rows["native"]["grid"],rows["off"]["grid"])
    assert rows["linked"]["support"].shape == (2,2,4)
    assert rows["linked"]["support"].any() and not rows["off"]["support"].any()
