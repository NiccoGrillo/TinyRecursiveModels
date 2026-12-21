"""C5 deployment contract on synthetic arrays. No test cases or trained weights."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ..answer_archive.reader import Decision, representatives
from . import c5_evaluate as ev, c5_fresh as fresh


def test_global_batch_schedule_and_question_only_guard(tmp_path,monkeypatch):
    for k in (1,2,7,23):
        batches = [b for i in range(k) for b in range(*ev.bounds(i,k))]
        assert batches == list(range(4096))
        assert all(ev.draws(17,b)==fresh.draws(17,b) for b in batches)
    with pytest.raises(ValueError):
        ev.bounds(2,2)
    monkeypatch.setattr(ev,"COUNT",48)
    monkeypatch.setattr(fresh,"COUNT",48)
    monkeypatch.setattr(ev,"LENGTH",4)
    path = tmp_path/"questions.bin"
    path.write_bytes(b"SG #"*16 + b"# SG"*16 + b"#GS "*16)
    spec = dict(test=dict(seed=fresh.SEED,rows=48),d4_disjoint=True,
                draws=fresh.draw_manifest(),questions_sha256=ev.digest(path))
    meta = tmp_path/"fresh.json"
    meta.write_text(json.dumps(spec))
    data,_ = ev.inputs(tmp_path,ev.digest(meta),1,2)
    np.testing.assert_array_equal(data,np.tile([1,2,3,4],(16,1)))
    with pytest.raises(ValueError,match="cohort"):
        ev.inputs(tmp_path,"wrong",1,2)
    (tmp_path/"test.csv").write_bytes(b"")
    with pytest.raises(ValueError,match="labels"):
        ev.inputs(tmp_path,ev.digest(meta),1,2)


def test_receipt_checks_staged_sources_and_ema(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,"HERE",tmp_path)
    lock = tmp_path/"LOCK.md"
    lock.write_text("test lock")
    folder = tmp_path/"175"
    folder.mkdir()
    code = {"c5_train.py":"a"*64,"c5_evaluate.py":"b"*64}
    stage, weights = folder/"code.txt",folder/"final.pt"
    stage.write_text(f"{code['c5_train.py']}  c5_train.py\n{ev.digest(lock)}  LOCK.md\n")
    weights.write_bytes(b"synthetic bytes only")
    receipt = dict(job=folder.name,arm="full",step=3600,seed=17,sha256=ev.digest(weights),
                   code=ev.digest(stage),gain=.5)
    (folder/"done.json").write_text(json.dumps(receipt))
    assert ev.fit_receipt(folder,"full",code)["gain"] == .5
    with pytest.raises(ValueError,match="identity"):
        ev.fit_receipt(folder,"private",code)
    with pytest.raises(ValueError,match="code"):
        ev.fit_receipt(folder,"full",dict(code,unexpected="wrong"))
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checkpoint"):
        ev.fit_receipt(folder,"full",code)


def systems(monkeypatch, calls):
    def source(base,x,seed,k):
        assert not torch.is_grad_enabled()
        calls.append(("source",base,seed,k))
        token = {4:1,3:2,8:3}[k]
        grid = torch.full((len(x),k,x.shape[1]),token,dtype=torch.uint8)
        p = torch.full((*grid.shape,3,6),float(token))
        return dict(grid=grid,p=p)
    def prefix(base,x,draw):
        assert not torch.is_grad_enabled()
        calls.append(("prefix",base,draw))
        return SimpleNamespace(args=(x,),draw=draw)
    def suffix(base,state,coeff):
        assert not torch.is_grad_enabled()
        calls.append(("suffix",base,state.draw,coeff))
        token = 4 if coeff is None else coeff
        x, = state.args
        return SimpleNamespace(grid=torch.full_like(x,token,dtype=torch.uint8),
                               logp=x.float(),intermediate=x.float())
    def writer(arm):
        def apply(x,p,mode):
            assert p.shape == (len(x),7,x.shape[1],3,6)
            assert p[:,:4].eq(1).all() and p[:,4:].eq(2).all()
            calls.append(("writer",arm,mode))
            return dict(full=5,private=2,first4=1,endpoint=0,single=4)[mode]
        return apply
    def reader(x,panel,zeros,clocks):
        assert panel.shape==(len(x),8,x.shape[1]) and clocks==1 and not zeros.any()
        score = panel.float().mean(-1)
        return Decision(score,score,zeros,representatives(panel,zeros))
    monkeypatch.setattr(ev.roll,"prefix",prefix)
    monkeypatch.setattr(ev.roll,"suffix",suffix)
    return ev.Systems("source","retry","release",reader,{m:(m,writer(m)) for m in ev.TRAINED},source)


def test_shared_and_direct_proposals_and_noises(monkeypatch):
    calls = []
    s = systems(monkeypatch,calls)
    tokens = torch.ones(16,8,dtype=torch.long)
    seeds = fresh.draws(17,331)
    rec = ev.shared(s,tokens,seeds)
    assert [r for r in calls if r[0]=="source"] == [
        ("source","source",seeds[0],4),("source","retry",seeds[1],3),("source","retry",seeds[3],8)]
    assert [r for r in calls if r[0]=="prefix"] == [
        ("prefix","release",seeds[2]),("prefix","retry",seeds[2])]
    assert [r[2] for r in calls if r[0]=="suffix"] == [seeds[2]]*9
    assert [r[1:] for r in calls if r[0]=="writer"] == [
        ("full","full"),("private","private"),("standard","full"),("full","single"),
        ("full","endpoint"),("full","first4"),("full","private")]
    assert rec["choice"][0].tolist()==[7,4,7,7,7,7,4,4,4,0]
    for m in ev.METHODS:
        ev.check_live(rec,m,ev.execute(s,tokens,seeds,m))
    bad = ev.execute(s,tokens,seeds,"retry")
    bad[0][0,0,0] = 0
    with pytest.raises(ValueError,match="replay"):
        ev.check_live(rec,"retry",bad)


def test_progress_costs_and_private_archive(monkeypatch,tmp_path):
    monkeypatch.setattr(ev,"LENGTH",6)
    monkeypatch.setattr(ev,"TIMED",2)
    calls,progress = [],[]
    x = torch.zeros(48,6,dtype=torch.long)
    data,costs = ev.collect(systems(monkeypatch,calls),x,31,34,progress.append)
    assert [p["batches"] for p in progress] == [1,2,3]
    assert progress[-1]["next_global_batch"] == 34 and progress[-1]["eta_seconds"] == 0
    assert all(len(v["seconds"])==2 and v["ms"]==sum(v["seconds"])*1000/32 for v in costs.values())
    assert data["indices"].tolist()==list(range(31*16,34*16))
    assert data["methods"].tolist()==list(ev.METHODS)
    assert data["draws"].tolist()==[list(fresh.draws(17,b)) for b in range(31,34)]
    for k,n in (("protected",7),("slot",9),("adapted",8)):
        assert data[k].shape==(48,n,6) and data[k].dtype==np.uint8
    assert data["choice"].shape==(48,10) and data["choice"].dtype==np.uint8
    assert data["keep"].shape==data["score"].shape==(48,10,8)
    assert data["keep"].dtype==bool and data["score"].dtype==np.float32
    monkeypatch.setitem(sys.modules,"io_utils",SimpleNamespace(
        save_json=lambda path,value:path.write_text(json.dumps(value,allow_nan=False))))
    frozen = tmp_path/"frozen.json"
    frozen.write_text("{}")
    with pytest.raises(ValueError,match="frozen"):
        ev.seal(tmp_path,"bad",data,costs)
    ev.seal(tmp_path,ev.digest(frozen),data,costs)
    seal = json.loads((tmp_path/"sealed.json").read_text())
    assert all(seal[k] is True for k in ("inference_only","protected_parity","replay_parity"))
    for k,name in (("frozen","frozen.json"),("predictions","predictions.npz"),("timing","timing.json")):
        assert seal[k]==ev.digest(tmp_path/name)
    with np.load(tmp_path/"predictions.npz",allow_pickle=False) as rec:
        assert set(rec.files)==set(data)
        for key in data:
            np.testing.assert_array_equal(data[key],rec[key])
