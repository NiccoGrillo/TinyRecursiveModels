"""Diagnostic tests for pairing, zero events, cost checks and artifact validation."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ..history_control.history import Control
from .challengers import ARMS, METHODS, Challenger, active_parameters
from .challenge import config, digest, outcomes
from . import report as r


def panels(n=32):
    bank = np.zeros((2, n, 8), bool)
    bank[:, :n//2, 0] = True
    bank[:, n//2:] = True
    choice = np.zeros((2, n, len(METHODS), 4), dtype=np.uint8)
    choice[:, :, r.INDEX["native"]] = 1
    for a in r.CHEAP:
        choice[:, 0:n//2:2, r.INDEX[a]] = 5
    h = np.stack([outcomes(idx, good) for idx, good in zip(choice, bank, strict=True)])
    return dict(strict=h, shortest=h, exact=h, bank=bank, choice=choice,
                drift=np.zeros((2, n, 4), bool), slot_delta=np.zeros((2, n, 4), bool))


def test_calc_units_and_variation():
    d = panels()
    result = r.analyze(d)
    json.dumps(result, allow_nan=False)
    assert result["mixed_panels"] == 32
    assert result["decisions_per_arm"] == 256
    assert result["primary"]["gains"] == 64 and result["primary"]["losses"] == 0
    assert result["primary"]["change_pp"] == 25
    assert result["primary"]["reader_pp"] == [25]*4
    assert result["beats_all_cheap"]
    assert result["scores"]["private"]["repaired"] == 128
    assert result["scores"]["native"]["mixed_pct"] == 0
    x = d["strict"][:, :, r.INDEX["private"]]
    y = d["strict"][:, :, r.INDEX["patch"]]
    single = r.contrast(x[:1, :, :1], y[:1, :, :1])
    for key in ("low_pp", "high_pp", "change_pp"):
        assert result["primary"][key] == single[key]
    d["drift"][0, 0, 0] = True
    assert not r.analyze(d)["beats_all_cheap"]


def test_tie_is_not_superiority():
    d = panels()
    d["strict"][:, :, r.INDEX["histogram"]] = d["strict"][:, :, r.INDEX["private"]]
    q = r.analyze(d)
    assert q["gates"]["patch_bounds"] and not q["beats_all_cheap"]
    assert q["contrasts"]["private-histogram"]["low_pp"] is None
    d["bank"][:] = True
    assert r.analyze(d)["scores"]["private"]["mixed_pct"] is None


def mock_timing():
    results = {}
    for kind in METHODS:
        net = Challenger(kind) if kind in ARMS else (Control(kind) if kind == "private" else None)
        n = 0 if net is None else sum(p.numel() for p in net.parameters())
        results[kind] = dict(parameters=n, active=active_parameters(kind, net),
                             seconds=[.001]*44, extra_bytes=[3072]*44)
    return results


def test_timing_and_parameters():
    rows = mock_timing()
    result = r.timing(rows)
    assert result["private"]["parameters"] == 44260
    assert result["combined"]["ms_per_layout"] == pytest.approx(.0625)
    assert result["patch"]["connected_parameters"] < result["private"]["connected_parameters"]
    rows["no_counts"]["active"] += 1
    with pytest.raises(ValueError):
        r.timing(rows)


def test_sealed_receipt_and_rejoin(tmp_path, monkeypatch):
    folder = tmp_path/"710"
    folder.mkdir()
    original = tmp_path/"source"
    cfg = config(r.sources())
    monkeypatch.setattr(r, "HALF", 16)
    monkeypatch.setattr(r, "ORIGINAL", original)
    shards = {}
    monkeypatch.setattr(r, "SHARDS", shards)
    data = panels()
    def write(path, obj):
        path.write_text(json.dumps(obj))
    write(folder/"environment.json", {"job": "710", "seed": r.START, "gpu": "GH200",
                                     "precision": "bf16 autocast, high FP32 matmul"})
    locked, completed = {}, {}
    for idx, seed in enumerate(r.SOLVERS):
        for half, part in enumerate(("first", "last")):
            job = str(10*idx+half+1)
            path = original/job
            path.mkdir(parents=True)
            sl = slice(16*half, 16*half+16)
            choice = data["choice"][idx, sl]
            flags = data["bank"][idx, sl]
            hits = data["strict"][idx, sl]
            energy = np.zeros((16, 8))
            energy[:, 1] = -1
            np.savez(path/"groups.npz", e=energy, short=choice[:, r.INDEX["private"]],
                     **{k: flags for k in r.METRICS})
            meta = dict(job=job, seed=seed, part=part, table=r.TABLE, n=16, offset=16*half,
                        fit_sha=r.REFERENCE, groups_sha=digest(path/"groups.npz"))
            write(path/"score.json", meta)
            shards[job] = digest(path/"score.json")
            np.savez(folder/f"choices_{job}.npz", choice=choice)
            np.savez(folder/f"groups_{job}.npz", **{k: hits for k in r.METRICS})
            locked[job] = dict(seed=seed, part=part, choices_sha=digest(folder/f"choices_{job}.npz"),
                               shard_sha=shards[job], seconds=1.)
            completed[job] = dict(**locked[job], private_choice_delta=0, private_strict_delta=0,
                                  selected=hits.sum(0).tolist(), available=int(flags.any(1).sum()),
                                  groups_sha=digest(folder/f"groups_{job}.npz"))
    stamp = dict(job="710", config=cfg, fit_sha="fixture")
    write(folder/"locked.json", dict(**stamp, rows=locked))
    write(folder/"score.json", dict(**stamp, rows=completed))
    got, jobs = r.collect([folder], "fixture")
    assert jobs == ["710"]
    assert np.array_equal(got["strict"], data["strict"])
    assert np.array_equal(got["choice"], data["choice"])
    with pytest.raises(ValueError):
        r.collect([folder, folder], "fixture")
    np.savez(folder/"choices_1.npz", choice=np.zeros(4))
    with pytest.raises(ValueError):
        r.collect([folder], "fixture")
