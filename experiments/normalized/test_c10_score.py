"""Synthetic archive round trip with the actual A3 selection code."""
import copy
import json

import numpy as np
import pytest
import torch

from . import c10_score as score
from .test_c10_roll import Model,Codes,Ops
from .test_mix_eval import example


def test_share_and_quietly_different_backbones():
    base = torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.Linear(4,4)).requires_grad_(False)
    alt = copy.deepcopy(base)
    score.share(base,alt)
    assert all(x is y for x,y in zip(base.parameters(),alt.parameters()))
    changed = copy.deepcopy(base)
    changed[1].bias.add_(.1)
    with pytest.raises(ValueError,match="different"):
        score.share(base,changed)


def test_code_summary_keeps_batch_and_slot_order():
    x,_ = example(24)
    summary = score.code_summary(Codes(),x)
    expected = sum(int((v[:,0]!=v[:,0].roll(1)).sum()) for v in x.split(16))*4
    assert summary["puzzles"]==24 and summary["changed_attempts"]==expected
    for arm in score.ARMS:
        gen = score.c10_model.Generator(arm,hidden=16,shape=(3,4),rank=4).eval()
        checks = score.code_summary(gen,x)
        assert bool(checks["changed_attempts"])==gen.conditioned
        assert (checks["between_queries"]>.001)==gen.multiple


def test_round_trip(tmp_path,monkeypatch):
    x,reader = example(6)
    originals = {k:Model() for k in score.SEEDS}
    models = {k:(Model(True),Codes()) for k in score.ARMS}
    records = score.predict(tmp_path,x,Ops(),models,originals,reader.reader)
    assert [r["repeat"] for r in records]==[0,1,2]
    seal = dict(records=records,policies=list(score.live.NAMES),readers=list(score.live.READERS))
    # Synthetic equality task. No real maze or reference data.
    class Scorer:
        @staticmethod
        def score_maze(x,g,y):
            return {"shortest_path":np.array_equal(g,y)}
    rows = score.grade(tmp_path,seal,x.numpy(),x.numpy(),Scorer)
    assert rows["flags"].shape==(len(score.live.NAMES),3,6,8,3)
    assert rows["picks"].shape==(len(score.live.NAMES),3,6,4)
    assert rows["early"].shape==(3,6,2,4,3)
    assert rows["masks"].shape==(3,6,2,2,4)
    monkeypatch.setattr(score.c10_stats,"N",6)
    report = score.analyze(**rows)
    json.dumps(report,allow_nan=False)
    assert not report["positive_coverage"] and not report["positive_return"]
    assert report["replay"]["matches"] is False
    assert report["rates"]["slots"]["strict"]["n"]==18
    assert report["rates"]["slots"]["strict"]["readers"]["local"]["retrieval_pct"] is None
    records[0]["bank"] = "0"*64
    with pytest.raises(ValueError,match="changed prediction bank"):
        score.grade(tmp_path,seal,x.numpy(),x.numpy(),Scorer)
