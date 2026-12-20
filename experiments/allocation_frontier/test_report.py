"""Synthetic and receipt-only checks for the allocation report, with no training."""
import json

import numpy as np
import pytest
import torch

from ..live_budget.test_adaptive import toy
from .paths import METHODS, POLICY, REPS, collect
from .report import (BATCH, FAMILY, FROZEN, code, comparison, decide, diagnostic, ledger,
                     metric, read, representatives, timing, validate)
from .test_paths import frozen


@torch.no_grad()
def panels():
    op, x, readers = toy()
    a = {k: v.numpy() for k, v in collect(op, op, readers, x, 7122, frozen()).items()}
    y = a.pop("grids")
    first = np.empty(y.shape[:2], np.int16)
    for i, row in enumerate(y):
        _, at, inv = np.unique(row, axis=0, return_index=True, return_inverse=True)
        first[i] = at[inv]
    flags = dict(first=first, exact=y[:, :, 0] == 0, strict=y[:, :, 0] < 2,
                 shortest=y[:, :, 0] < 4)
    return a, flags, read(FROZEN)["policies"]


def test_reproduction_and_corruptions():
    a, outcomes, policies = panels()
    result = validate(a, outcomes, policies, BATCH)
    assert not result["compact_drift"].any()
    assert diagnostic(result)["wide18_changed_of_16"] == 0
    assert diagnostic(result)["wide16_changed_of_8"] == 0
    assert metric([result, result], "strict")["contrasts"]["gain-replay_gain"]["gains"] == 0
    assert metric([result, result], "strict")["contrasts"]["gain-risk"]["adjusted_low_pp"] is None
    for name in ("route", "choice", "compact_drift", "distinct_calls", "scores", "features",
                 "probs", "priority", "energy", "first"):
        v = (a if name in a else outcomes)[name]
        original = v.flat[0]
        v.flat[0] = not original if v.dtype == bool else original+1
        with pytest.raises(ValueError):
            validate(a, outcomes, policies, BATCH)
        v.flat[0] = original
    # A changed duplicate may still be a legal flag triplet, but is inconsistent with its grid.
    first = outcomes["first"]
    i, j = np.argwhere(first != np.arange(first.shape[1]))[0]
    outcomes["strict"][i, j] ^= True
    with pytest.raises(ValueError, match="inconsistent flags"):
        validate(a, outcomes, policies, BATCH)


def test_deduplication():
    ids = np.asarray([[1, 1, 5, 5, 1], [1, 1, 1, 1, 1]])
    e = np.asarray([[77, 52, 4, 4, 52], [8, 8, 2, 1, 3]])
    np.testing.assert_array_equal(representatives(ids, e),
                                  [[0, 1, 1, 0, 0], [0, 0, 0, 1, 0]])


def test_block_bootstrap_and_multiplicity():
    x = np.zeros((2, BATCH*32, 4), dtype=bool)
    y = x.copy()
    x[:, :BATCH*8] = True
    result = comparison(x, y, True)
    assert result["gains"] == BATCH*64
    assert result["change_pp"] == 25
    # The only nonzero batch outcome is 1, repeated in exactly eight batches.
    rng = np.random.default_rng(27611)
    draws = rng.multinomial(32, [.75, .25], size=20000)[:, 1]*100/32
    assert result["low_pp"] == np.quantile(draws, .025)
    assert result["adjusted_low_pp"] == np.quantile(draws, .025/3)
    assert result["adjusted_high_pp"] == np.quantile(draws, 1-.025/3)
    assert result["adjusted_low_pp"] <= result["low_pp"]
    constant = comparison(x, x, True)
    assert constant["adjusted_low_pp"] is None and constant["low_pp"] is None


def test_gates_and_paired_clock():
    t = {name: dict(seconds=np.arange(1, REPS+1) * (2 if name == "full" else 1),
                    extra_bytes=[42]*REPS, peak_bytes=[120]*REPS) for name in METHODS}
    clocks = [timing(t), timing(t)]
    assert clocks[0]["speedup_vs"]["gain"]["full"] == {"speedup": 2., "low": 2., "high": 2.}
    assert clocks[0]["standalone"]["risk"]["peak_extra_bytes"] == 42
    strict = {"gain-"+name: dict(adjusted_low_pp=.01, reader_pp=[1]*4, solver_pp=[.7, 1.3])
              for name in FAMILY}
    strict["gain-full"] = dict(low_pp=-.098)
    ok = decide(strict, clocks)
    assert ok["efficiency_pass"] and all(v["superiority"] for v in ok["secondary"].values())
    json.dumps(ok, allow_nan=False)
    strict["gain-risk"]["adjusted_low_pp"] = 0
    strict["gain-wide18"]["reader_pp"][1] = -1
    gate = decide(strict, clocks)["secondary"]
    assert not gate["risk"]["superiority"] and not gate["wide18"]["superiority"]
    assert gate["wide16"]["superiority"]
    strict["gain-full"]["low_pp"] = -.10
    assert not decide(strict, clocks)["secondary"]["wide16"]["superiority"]
    strict["gain-full"]["low_pp"] = None
    assert not decide(strict, clocks)["efficiency_pass"]
    strict["gain-full"]["low_pp"] = -.09
    clocks[0]["speedup_vs"]["gain"]["full"]["speedup"] = 1.49
    assert not decide(strict, clocks)["efficiency_pass"]


def test_ledger_and_code(tmp_path):
    assert code()["policy.json"] == POLICY
    log = tmp_path/"jobs.txt"
    ledgerfile = tmp_path/"allocation.psv"
    log.write_text("11 front1 240 score 17\n12 front1 240 score 53\n")
    ledgerfile.write_text("JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES\n"
                          "11|ph-front-17|COMPLETED|0:0|60|240|gres/gpu=1\n"
                          "12|ph-front-53|COMPLETED|0:0|55|240|gres/gpu=1\n")
    assert ledger(tmp_path) == ({17: ("11", 60), 53: ("12", 55)}, 115, [])
    log.write_text("11 front1 240 score 17\n12 front1 240 score 17\n")
    with pytest.raises(ValueError):
        ledger(tmp_path)
