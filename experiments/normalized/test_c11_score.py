"""Audit C11 evaluation on synthetic arrays and frozen public aggregate counts."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from . import c11_score as score
from .test_c11_live import Ops, settings
from .test_c11_stats import empty


class FakeMaze:
    @staticmethod
    def score_maze(x, grid, y):
        return {"shortest_path": np.array_equal(grid, y)}


def test_pinned_controls_and_fail_closed():
    assert score.SEEDS == score.stats.SEEDS == score.live.SEEDS
    assert score.ARMS == score.live.ARMS
    assert score.stats.METRICS == score.width_grade.METRICS
    archived = json.loads((Path(__file__).parent/"evidence/c9_results.json").read_text())
    for seed, conditions in score.EXPECTED.items():
        for key, counts in conditions.items():
            previous = archived["by_seed"][seed][key]["correct"]
            assert counts == [previous["available"], previous["local"]]
    result = score.analyze(*empty())
    assert not result["replay"]["matches"]
    assert not result["positive_coverage"] and not result["positive_return"]
    assert not result["system_passes"]


def test_grade_sealed_grids_in_order(tmp_path):
    originals, gens, reader, x = settings(5)
    records = score.predict(tmp_path, x, Ops(), gens, originals, dict.fromkeys(score.SEEDS, reader))
    seal = dict(records=records, readers=list(score.live.READERS), policies=list(score.live.NAMES))
    out = score.grade(tmp_path, seal, x.numpy(), x.numpy(), FakeMaze)
    assert out["flags"].shape == (11, 3, 3, 5, 8, 3)
    assert out["picks"].shape == (11, 3, 3, 5, 4)
    for i, record in enumerate(records):
        s, r = divmod(i, 3)
        assert record["seed"] == score.SEEDS[s] and record["repeat"] == r
        with np.load(tmp_path/f"bank-{score.SEEDS[s]}-{r}.npz") as bank:
            assert np.array_equal(bank["choices"].swapaxes(0, 1), out["picks"][:, s, r])
    records[0]["bank"] = "0"*64
    with pytest.raises(ValueError, match="changed prediction bank"):
        score.grade(tmp_path, seal, x.numpy(), x.numpy(), FakeMaze)


def test_restoring_a_verified_parent_only(tmp_path, monkeypatch):
    folder = tmp_path/"123"
    folder.mkdir()
    monkeypatch.setattr(score, "HERE", tmp_path)
    for path in (tmp_path/"fit.txt", folder/"code.txt", folder/"receipts.sha256"):
        path.write_text("test manifest")
    arm, steps = "peer_team", score.train.STEPS
    identity = score.train.identity(arm, score.sha(tmp_path/"fit.txt"))
    net = score.model.Generator(arm)
    torch.save(dict(ema=net.state_dict(), step=steps, identity=identity), folder/"final.pt")
    teachers = [dict(job=k, weights=v) for k,v in score.train.TEACHERS.items()]
    score.write(folder/"config.json",dict(identity=identity, initial="zero",
                teachers=teachers, training_only=True))
    score.write(folder/"audit.json",dict(initial="zero", zero_parity=True, forward_parity=True,
                frozen=True, gen_grad=1., field_grad=1.))
    score.write(folder/"trace.json",[dict(step=steps, updates=steps, fit_seconds=123.)])
    hashes = {k:score.sha(folder/(k+".json")) for k in ("config","audit","trace")}
    score.write(folder/"done.json",dict(step=steps, arm=arm, job="123", seconds=123.,
                schedule="plan", weights=score.sha(folder/"final.pt"),
                ema=score.train.folds.digest(net), **hashes))
    restored, receipt = score.restore(folder, arm, "cpu")
    assert not restored.training and all(not v.requires_grad for v in restored.parameters())
    assert receipt["steps"] == steps and receipt["params"] == sum(v.numel() for v in net.parameters())
    with pytest.raises(ValueError, match="training receipt"):
        score.restore(folder, "solo", "cpu")
    (folder/"final.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="training receipt"):
        score.restore(folder, arm, "cpu")
