"""Audit synchronized deployment bookkeeping with synthetic CPU inputs."""
import json

import numpy as np
import pytest
import torch

from . import width_time as wt
from .selection import LocalReader


def setup(monkeypatch, mismatch=None):
    reader = LocalReader(shape=(2, 2), width=4).eval()
    reader.clock.zero_()
    tokens = torch.arange(4000, dtype=torch.int32).reshape(1000,4) % 6
    calls, reads = [], []

    def data(x, draw, width, depth, mixed):
        lane = torch.arange(width).float()[None,:]
        donor = (lane >= width//2).int()*int(mixed)
        grids = (x[:,None,:] + (lane.int()+donor+draw+depth)[:,:,None]) % 6
        energy = (600. + lane).expand(len(x),width).contiguous()
        return grids.byte(), energy

    def fake_bank(ops, models, x, draw, depth, blocks, history, packed):
        assert len(x) == 16 and not history and not torch.is_grad_enabled()
        assert blocks == tuple(sorted(blocks))
        assert not any(blocks) or blocks.count(1) == blocks.count(0)
        if draw == 1062:
            assert torch.equal(x[8:], x[:1].expand(8,-1))
        width = 4*len(blocks)
        key = ("mix_" if any(blocks) else "") + f"w{width}d{depth}"
        calls.append((key, packed, draw))
        y,e = data(x,draw,width,depth,any(blocks))
        if packed and width == 16 and depth == 42:
            y[0,0,0] = (y[0,0,0]+1)%6
            e[0,0] = 605
        if mismatch == "warm" and calls.count((key,packed,draw)) > 1:
            e[0,0] += 1
        return wt.width_roll.a.Bank(e,y)

    def getbank(key, index):
        reads.append((key,index))
        width, depth = (int(t) for t in key.split("w")[1].split("d"))
        x = tokens[index*16:(index+1)*16]
        y,e = data(x,1000+index,width,depth,key.startswith("mix_"))
        i = np.zeros(len(x),np.uint8)
        if mismatch == "energy":
            e[0,0] += 1
        if mismatch == "grid":
            y[0,0,0] += 1
        if mismatch == "choice":
            i[0] = 1
        if mismatch == "padded" and index == 62:
            i = np.zeros(16,np.uint8)
        return y.numpy(),e.numpy(),i

    monkeypatch.setattr(wt.width_roll, "bank", fake_bank)
    return (object(), (0,1,2), reader, tokens, lambda b:1000+b, getbank), calls, reads


def test_measure_all_shapes_replay_and_reporting(monkeypatch):
    args, calls, reads = setup(monkeypatch)
    report = wt.measure(*args)
    json.dumps(report, allow_nan=False)
    assert report["batch"] == 16 and report["batches"] == list(range(8))+[62]
    assert report["sampled_rows"] == 136 and report["padded_rows"] == 8
    assert len(report["canonical"]) == 13 and len(report["packed"]) == 6
    assert len(calls) == 19*10 and len(set(reads)) == len(reads) == 13*9
    assert calls[:19] == calls[19:38]
    assert calls[38][0] == calls[1][0]
    assert calls[-1][-1] == 1062
    for key, entry in report["canonical"].items():
        assert entry["warmup_replay"] and entry["paired_with_scored_policy"]
        assert entry["steps"] in (336, 672, 1344)
        assert entry["executed_steps"] == 144*entry["steps"]
        assert entry["executed_depth"] == entry["steps"]//4
        assert entry["peak_bytes"] == entry["extra_bytes"] == 0
        assert entry["median_batch_ms"] > 0 and entry["p95_batch_ms"] > 0
        for field in ("ms_per_layout","projected_full_pass_ms_per_layout"):
            t = entry[field]
            assert t["total"] == pytest.approx(t["generation"] + t["reader"])
        if key.startswith("mix_"):
            assert key not in report["packed"]
    wide = report["packed"]["w16d42"]
    assert wide["grids_changed"] == wide["choices_changed"] == wide["answers_changed"] == 9
    assert wide["energies_changed"] == 9 and wide["max_energy_delta"] == 5
    assert not wide["paired_with_scored_policy"] and not wide["timing_matches_scored_choices"]
    assert wide["logical_depth"] == wide["executed_depth"] == 42
    assert wide["serial_step_calls"] == 54
    assert report["canonical"]["w16d42"]["serial_step_calls"] == 216
    assert report["canonical"]["w32d21"]["serial_step_calls"] == 168


@pytest.mark.parametrize(("mismatch","message"), [
    ("energy", "canonical grids"), ("grid", "canonical grids"),
    ("padded", "unpadded reference"), ("warm","warmup replay"),
])
def test_bad_replay(monkeypatch, mismatch, message):
    args, _, _ = setup(monkeypatch,mismatch)
    with pytest.raises(ValueError,match=message):
        wt.measure(*args)


def test_reference_choices_must_not_inherit_changed_timing(monkeypatch):
    args, _, _ = setup(monkeypatch,"choice")
    record = wt.measure(*args)["canonical"]["w8d42"]
    assert not record["timing_matches_scored_choices"] and not record["paired_with_scored_policy"]
    assert record["choices_changed"] == record["answers_changed"] == 9
    assert record["grids_changed"] == record["energies_changed"] == 0


def test_reader_must_be_blind(monkeypatch):
    args, _, _ = setup(monkeypatch)
    args[2].clock.copy_(torch.eye(3))
    with pytest.raises(ValueError,match="clock-blind"):
        wt.measure(*args)
