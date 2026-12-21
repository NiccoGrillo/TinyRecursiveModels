"""Synthetic CPU tests of deployment, nested draws, clocks and sealed receipts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.answer_revision import revision, rivals
from experiments.prefix_memory import metrics
from experiments.reader_challenge.challengers import Challenger


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard(ok, message):
    if not ok:
        raise ValueError(message)


def load(monkeypatch):
    stub = SimpleNamespace
    spec = importlib.util.spec_from_file_location("_revision_eval", Path(__file__).with_name("revision_eval.py"))
    m = importlib.util.module_from_spec(spec)
    def step(base, z, x, eps=None):
        return .98*z + .05*x + (.4*torch.randn_like(z) if eps is None else eps)
    backbone = stub(ALPHABET="# SGo", step=step, fresh=lambda base,x: torch.randn_like(x))
    cache = stub(BATCH=16, DEPTH=42, READS=(18,30,42), RANGES=dict(dev=(768,1024)),
                 embeddings=lambda base,x,k: base.input_embeddings(x).repeat(k,1,1),
                 signature=lambda s: [s])
    def reference(base, tokens, draw, k):
        torch.cuda.manual_seed(draw)
        x = cache.embeddings(base, tokens, k)
        z = backbone.fresh(base, x)
        obs = []
        for t in range(1,43):
            z = step(base, z, x)
            if t in cache.READS:
                v = base.decode(z)
                obs.append(v.double().log_softmax(-1).exp().half())
        def unpack(a):
            return a.reshape(k,len(tokens),*a.shape[1:]).transpose(0,1).contiguous()
        return dict(grid=unpack(v.argmax(-1).byte()), p=unpack(torch.stack(obs,-2)))
    cache.source_bank = reference
    utils = stub(digest=digest, save_json=lambda p,d: p.write_text(json.dumps(d)),
                 sources=lambda: {"metrics.py":"test","revision_eval.py":"test","fit":"locked"},
                 start=None, table=None)
    with monkeypatch.context() as patch:
        modules = {"models.losses":stub(log_stablemax=torch.log_softmax),
                   "backbone":backbone, "branches":stub(load_base=None,prime=None),
                   "feedback":stub(verify=None), "io_utils":utils, "metrics":metrics, "pg_cache":cache,
                   "revise":stub(CACHES={17:"cache"}, READERS={17:"reader"}, check=guard, frozen=None),
                   "revision":revision, "rivals":rivals}
        for key,value in modules.items():
            patch.setitem(sys.modules,key,value)
        spec.loader.exec_module(m)
    monkeypatch.setattr(torch.cuda, "manual_seed", torch.random.default_generator.manual_seed)
    return m


def setup():
    torch.manual_seed(1783)
    base = SimpleNamespace(input_embeddings=lambda x:torch.eye(6)[x], decode=lambda z:z)
    reader = Challenger("no_energy", shape=(5,5)).eval()
    torch.nn.init.normal_(reader.confidence[-1].weight, std=.5)
    torch.nn.init.normal_(reader.frequency, std=.25)
    nets = {a:revision.Revision((5,5), width=32).eval() for a in revision.ARMS}
    for net in nets.values():
        with torch.no_grad():
            net.head[-1].bias[-2] = 2.
    return base, reader, nets, torch.randint(0,6,(3,25))


def test_nested_and_native(monkeypatch):
    m = load(monkeypatch)
    base, _, _, tokens = setup()
    wide, p = m.trajectories(base,tokens,405,12,True)
    assert torch.equal(wide[:,8:],m.extra_four(base,tokens,405))
    for k in range(8,13):
        panel, history = m.trajectories(base,tokens,405,k,True)
        assert torch.equal(panel,wide[:,:k]) and torch.equal(history,p)
        ref = m.source_bank(base,tokens,405,k)
        native, _ = m.trajectories(base,tokens,405,k,False,native=True)
        assert torch.equal(native,ref["grid"])
        assert torch.equal(native,panel) == (k == 8)


def test_shared_and_standalone(monkeypatch):
    m = load(monkeypatch)
    base,reader,nets,tokens = setup()
    all_grids,out = m.shared(base,reader,nets,tokens,331,parity=True)
    other = m.packed_widths(base,reader,nets,tokens,331)
    assert torch.equal(other["packed_grids"],torch.cat([all_grids[:,:k] for k in m.WIDER.values()],1))
    assert torch.equal(other["packed_choice"],out["choice"][:,-4:])
    assert torch.equal(other["packed_scores"],out["scores"][:,-4:])
    assert all_grids.shape == (3,44,25)
    assert out["scores"].shape == (3,13,12) and out["scores"].dtype == torch.float32
    assert out["edits"].shape == (3,8,4) and out["edits"].dtype == torch.int16
    assert (out["borrowed"]+out["absent"] <= out["edits"]).all()
    assert (out["edits"][:,5:] <= 1).all()
    for i, method in enumerate(m.METHODS):
        ids = torch.tensor(m.indices()[i],dtype=torch.long)
        k = m.WIDTHS.get(method,12)
        panel = all_grids[:,ids[:k]]
        choice, values = m.rank(reader,tokens,panel)
        assert torch.equal(choice,out["choice"][:,i])
        assert torch.equal(values,out["scores"][:,i,:k])
        assert not out["scores"][:,i,k:].any()
    failed = dict(out, choice=(out["choice"]+1)%8)
    with pytest.raises(ValueError,match="standalone/shared"):
        m.parity_check(base,reader,nets,tokens,331,all_grids,
                       m.trajectories(base,tokens,331,8,True)[1],failed)


def test_packing_cannot_change_native_histories(monkeypatch):
    """Deliberately corrupt every wider kernel. All scored methods must be identical."""
    m = load(monkeypatch)
    base,reader,nets,tokens = setup()
    before,decisions = m.shared(base,reader,nets,tokens,502)
    step = m.step
    widths = []
    def perturbed(base,z,x,eps=None):
        size = len(z)//len(tokens)
        widths.append(size)
        out = step(base,z,x,eps)
        if size>8:
            out[...,2] += 10.
        return out
    m.step = perturbed
    after,same = m.shared(base,reader,nets,tokens,502,parity=True)
    assert set(widths) == {4,8}
    assert torch.equal(before,after)
    assert all(torch.equal(same[k],decisions[k]) for k in same)
    diagnostics = m.packed_widths(base,reader,nets,tokens,502)
    assert (diagnostics["packed_grids"] == 2).all() and (after != 2).any()


def test_attribution_uses_true_peer(monkeypatch):
    m = load(monkeypatch)
    order = torch.tensor([[2,3,1,0]])
    endpoints = torch.arange(8).view(1,8,1).expand(1,8,5)
    proposed = torch.tensor([[[2,3,0,4,5],[1,1,2,2,3],[1,1,1,1,1],[2,2,2,2,2]]])
    edits,borrowed,absent = m.attribution(endpoints,order,proposed)
    assert edits.tolist() == [[4,4,0,5]]
    assert borrowed.tolist() == [[1,2,0,5]]
    assert absent.tolist() == [[2,0,0,0]]


def test_timing_uses_whole_sequences_and_fallback(monkeypatch):
    m = load(monkeypatch)
    def record(*times):
        return dict(seconds=list(times)*6, extra_bytes=[123]*12)
    clocks = {k:record(1.,1.) for k in m.TIMED}
    iid = {k:record(1.2,1.3) for k in m.WIDTHS if k!="width8"}
    clocks["width9"] = record(1.1,1.1)
    iid["width9"] = record(.6,1.4)
    clocks["width10"] = record(1.04,1.04)
    clocks["width11"] = clocks["width12"] = record(1.06,1.06)
    result = m.timing_summary(clocks,iid)
    assert result["matched_width"] == 9 and result["eligible_widths"] == [8,9,10]
    assert result["timing"]["width9"] == iid["width9"]
    assert result["ordinary_timing"]["nested"]["width9"] == clocks["width9"]
    clocks["paired"] = record(.5,.5)
    result = m.timing_summary(clocks,iid)
    assert result["matched_width"] == 8 and result["eligible_widths"] == []


def test_private_storage_local_first_and_tamper(monkeypatch,tmp_path):
    m = load(monkeypatch)
    m.N = 2
    texts = "question,answer\n" + ("#"*900+","+"#"*900+"\n")*m.N
    path = tmp_path/"test.csv"
    path.write_text(texts)
    m.EXPECTED = digest(path)
    questions = m.column(path,"question")
    grids = np.ones((m.N,44,900),dtype=np.uint8)
    # Identical grids shared between disjoint methods must remain eligible.
    grids[:,[8,12,14,16],0] = 3
    grids[:,13,1] = 2
    scores = np.full((m.N,13,12),-1.,dtype=np.float32)
    choice = np.zeros((m.N,13),dtype=np.uint8)
    extra = np.concatenate([grids[:,:k] for k in m.WIDER.values()],1)
    extra[0,0,3] = 4
    extra[1,-1,3] = 4
    fast = dict(packed_grids=extra, packed_scores=scores[:,-4:], packed_choice=choice[:,-4:])
    hashes = m.archive(tmp_path,grids,dict(scores=scores,choice=choice),fast)
    scorer = SimpleNamespace(EMPTY=2, PATH=5, score_maze=lambda x,g,y:dict(shortest_path=True))
    result, drift = m.score_sealed(tmp_path,hashes,path,questions,scorer)
    assert result == digest(tmp_path/"groups.npz") and drift == digest(tmp_path/"drift.npz")
    with np.load(tmp_path/"drift.npz") as d:
        assert d["widths"].tolist() == [9,10,11,12]
        assert d["changed"].sum() == 2 and d["changed"][0,0,0] and d["changed"][1,3,11]
        assert d["answer_changed"].sum() == 1 and d["answer_changed"][0,0]
        assert not d["strict"][0,0,0] and d["strict"][1,3,0]
        assert not d["first"][0,0,9:].any()
    with np.load(tmp_path/"groups.npz") as g:
        assert (g["first"][:,:2,8] == 8).all() and (g["first"][:,0,10] == 8).all()
        assert (g["first"][:,8,8:] == 0).all()
        assert g["strict"][:,:,0].all() and not g["strict"][:,0,8].any()
    (tmp_path/"decisions.npz").write_bytes(b"tamper")
    m.column = lambda *_: pytest.fail("answer key accessed despite changed decision receipt")
    with pytest.raises(ValueError,match="changed decisions"):
        m.score_sealed(tmp_path,hashes,path,questions,scorer)


def test_restore_refuses_nonidentical_training_runs(monkeypatch,tmp_path):
    m = load(monkeypatch)
    monkeypatch.setattr(torch.nn.Module,"cuda",lambda net:net)
    run = tmp_path/"100"
    model = revision.Revision()
    identity = dict(seed=17, reader="reader", code={"fit":"locked"},
                    cache={"17":dict(job="cache",sha=m.CACHE_SHA[17],source=[17])})
    for arm,job in zip(m.ARMS,["1","2"],strict=True):
        root = tmp_path/job
        root.mkdir()
        cfg = dict(identity=identity, arm=arm, seed=17, steps=m.STEPS,
                   parameters=sum(p.numel() for p in model.parameters()))
        path = root/"ema_8000.pt"
        torch.save(dict(ema=model.state_dict(),seed=17,step=m.STEPS,arm=arm,
                        config=cfg,schedule_sha="locked"),path)
        done = dict(config=cfg,seed=17,steps=m.STEPS,arm=arm,
                    ema_sha=digest(path),schedule_sha="locked",unique=7000)
        m.save_json(root/"config.json",cfg)
        m.save_json(root/"done.json",done)
    nets,fits = m.restore(run,17,["1","2"])
    assert fits["paired"]["job"] == "1" and not nets["private"].training
    done["schedule_sha"] = "wrong"
    m.save_json(tmp_path/"2/done.json",done)
    with pytest.raises(ValueError,match="training schedule"):
        m.restore(run,17,["1","2"])
