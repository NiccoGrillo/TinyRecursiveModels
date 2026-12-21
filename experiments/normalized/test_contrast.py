"""Synthetic training panels and A1 receipts. No trained weights or real data."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from . import contrast as c


def test_pooled_and_final_contrasts():
    flags = np.array([[[0,0],[0,0]],   # never exact
                      [[1,1],[1,1]],   # no comparison
                      [[1,0],[1,0]],   # only time separates candidates
                      [[0,0],[0,1]],   # mixed at final time
                      [[1,1],[0,1]]])  # mixed earlier
    before = flags.copy()
    report = c.summarize(flags)
    assert report["last"] == report["by_time"][-1]
    assert report["last"] == dict(layouts=5, candidates=2, correct=5, total=10,
                                  available=3, unavailable=2, all_correct=2, mixed=1)
    assert report["all"] == dict(layouts=5, candidates=4, correct=10, total=20,
                                 available=4, unavailable=1, all_correct=1, mixed=3)
    assert report["mixed_at_any_one_time"] == 2
    assert report["mixed_only_across_times"] == report["correct_only_before_last"] == 1
    assert c.summarize(flags[:,::-1]) == report
    assert c.summarize(flags.repeat(3, axis=1))["all"]["mixed"] == 3
    np.testing.assert_array_equal(before, flags)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("bad", [np.zeros((2,2)), np.empty((1,1,0)), [[[2]]],
                                 [[[-1]]], [[[np.nan]]], [[[.12]]], [[["1"]]]])
def test_reject_ambiguous_or_nonbinary_data(bad):
    with pytest.raises(ValueError):
        c.summarize(bad)


def test_exact_all_tokens_no_broadcasting():
    y = np.array([[1,2,3],[4,2,1]], dtype=np.uint8)
    g = np.broadcast_to(y[:,None,None], (2,3,4,3)).copy()
    g[1,2,3,0] = 0
    flags = c.exact_flags(g,y)
    assert flags.shape == (2,3,4) and flags.sum() == 23 and not flags[1,2,3]
    with pytest.raises(ValueError):
        c.exact_flags(g, y[:1])
    with pytest.raises(ValueError):
        c.exact_flags(g.astype(float), y)


def audit(seed, x):
    return dict(seed=seed, training_only=True, train="train", code="code", steps=c.STEPS, clocks=c.CLOCKS,
                **c.summarize_series(x))


def test_do_not_count_repeated_snapshots_as_independent_training_layouts():
    x = np.zeros((10,1000,8,3), bool)
    zero = audit(17,x)
    assert zero["mixture"]["effective_layouts"] == 0
    x[:, :250, 0, 0] = True
    final = [audit(seed,x) for seed in c.SEEDS]
    assert final[0]["mixture"]["mixed_panels"] == 2500
    assert final[0]["mixture"]["effective_layouts"] == 250
    assert c.recommend(final) == "final_ema"
    x[-1] = False
    final[-1] = audit(107,x)
    assert c.recommend(final) == "uniform_ten_ema"
    x[1:, 40:] = False
    final[-1] = audit(107,x)
    assert final[-1]["mixture"]["distinct_layouts"] == 250
    assert final[-1]["mixture"]["effective_layouts"] < 200
    assert c.recommend(final) == "out_of_fold"
    with pytest.raises(ValueError):
        c.recommend(final[:2])
    final[-1]["training_only"] = False
    with pytest.raises(ValueError):
        c.recommend(final)


def test_fake_bank_keeps_alignment_trims_padding_and_never_takes_labels():
    import torch

    calls = []

    def prefix(ops, base, x, draw, starts):
        assert x.shape == (16,2) and starts == 8
        calls.append(draw)
        return x, None

    def finish(ops, base, x, bank, last):
        assert last == 168
        col = torch.arange(24)[None].expand(len(x),-1)
        e = 100*x[:,0,None]+col
        return SimpleNamespace(e=e.float(), y=torch.stack((col//8,col%3),2).byte())

    solver = SimpleNamespace(prefix=prefix, finish=finish)
    x = torch.arange(36).reshape(18,2)
    g,e = c._collect(None,x,17,solver,None)
    assert g.shape == (18,8,3,2) and e.shape == (18,8,3)
    assert e[17,6,2] == 3422 and g[17,6,2].tolist()==[2,1]
    assert calls == [47700000,47700100]
    assert c.exact_flags(g,np.zeros((18,2),int)).sum() != c.exact_flags(g,np.ones((18,2),int)).sum()


def test_receipt_rejects_mismatched_hash_and_additional_split(tmp_path):
    from . import solver

    arrays = tmp_path/"arrays"
    train = arrays/"train"
    train.mkdir(parents=True)
    (train/"only").write_bytes(b"synthetic inputs")
    fake = SimpleNamespace(sha=solver.sha, __file__=__file__, TRAIN_SHA="train", SOURCE_SHA="source",
                           REVISION="R", PRESET="fast", BUILT={"only":solver.sha(train/"only")})
    last = 0
    jobs = []
    for stop in (12234,50000):
        folder = tmp_path/str(stop)
        folder.mkdir()
        identity = dict(seed=17, train="train", split=fake.BUILT, revision="R", source="source",
                        driver=solver.sha(__file__), preset="fast")
        cfg = dict(training_only=True, check_only=False, identity=identity,
                   config=dict(eval_interval_steps=None,seed=17), initial_step=last,
                   resume_sha=str(last) if last else None)
        solver.write(folder/"frozen.json", cfg)
        solver.write(folder/"status.json", dict(seed=17, step=stop, initial_step=last,
                     completed=stop==50000, frozen_sha=solver.sha(folder/"frozen.json"),
                     checkpoints={str(t):str(t) for t in c.STEPS if last<t<=stop}, resume_sha=str(stop)))
        jobs.append((folder,solver.sha(folder/"status.json")))
        last = stop
    arrays.rename(folder/"arrays")
    _, paths = c._jobs(fake,17,jobs)
    assert paths[10000][0].parents[1] == jobs[0][0]
    assert paths[15000][0].parents[1] == jobs[1][0]
    with pytest.raises(ValueError,match="resume"):
        c._jobs(fake,17,jobs[1:])
    with pytest.raises(ValueError,match="fit"):
        c._jobs(fake,53,jobs)
    (folder/"arrays/test").mkdir()
    with pytest.raises(ValueError,match="training arrays"):
        c._jobs(fake,17,jobs)
    (folder/"status.json").write_text("{}")
    with pytest.raises(ValueError,match="digest"):
        c._jobs(fake,17,jobs)


def test_ema_drops_trainer_carry_and_rejects_untrusted_bytes(monkeypatch, tmp_path):
    import torch
    from . import solver

    path = tmp_path/"synthetic"
    path.write_bytes(b"not a runnable checkpoint")
    loads = []
    spec = dict(seed=17, eval_interval_steps=None)

    def load_checkpoint(path, map_location):
        loads.append(path)
        return dict(step=5000, config=dict(spec,checkpoint_path="ignored"), model={},
                    ema=dict(mu=.999,shadow={"a":torch.ones(1)}),
                    carry=dict(labels="forbidden"), train_dataset={"inputs":"forbidden"})

    class Fake:
        training = False

        def requires_grad_(self, active):
            assert active is False
            return self

        def eval(self):
            return self

    def load_model(payload, config, metadata, device, build_device):
        assert set(payload)=={"config","model","ema"}
        inner = Fake()
        inner.config = config.arch
        return SimpleNamespace(model=SimpleNamespace(inner=inner)), 15

    def override(model, settings):
        vars(model.model.inner.config).update(settings)

    def eval_config(payload, device):
        assert set(payload)=={"config","model","ema"}
        return SimpleNamespace(arch=SimpleNamespace(cycles=21,forward_dtype="bfloat16"))

    common = SimpleNamespace(eval_config=eval_config,load_model=load_model,apply_arch_overrides=override)
    monkeypatch.setitem(sys.modules,"evaluators",SimpleNamespace(common=common))
    monkeypatch.setitem(sys.modules,"utils.checkpoint",SimpleNamespace(load_checkpoint=load_checkpoint))
    with pytest.raises(ValueError,match="digest"):
        c._ema(solver,(path,"invalid",spec),5000,None,None)
    assert not loads
    assert isinstance(c._ema(solver,(path,solver.sha(path),spec),5000,None,None),Fake)
    assert len(loads)==1


def test_public_report_preserves_hashes_and_time_major_candidates():
    import torch

    values = torch.arange(24).reshape(1,8,3)
    grids, scores = c.as_time_major(values[...,None], -values)
    assert grids.shape == (1,24,1) and scores.shape == (1,24)
    assert grids[0,:,0].tolist() == [3*i+j for j in range(3) for i in range(8)]
    assert torch.equal(grids[:,:,0], -scores)
    measured = c.summarize_series(np.zeros((10,2,8,3), dtype=bool))
    frozen = dict(checkpoint_digests={n: str(n) for n in c.STEPS})
    result = c.assemble(frozen, measured, banks={})
    assert len(result["checkpoints"]) == len(result["checkpoint_digests"]) == 10
    with pytest.raises(TypeError):
        c.assemble(dict(checkpoints={}), measured)
