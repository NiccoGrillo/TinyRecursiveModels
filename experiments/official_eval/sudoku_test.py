"""Synthetic-only tests for the pinned full-split evaluation and receipt merger."""
import copy
import subprocess
import sys

import numpy as np
import pytest

from . import sudoku as official
from . import sudoku_stage


def test_staged_import_and_model_control(tmp_path):
    """Import from a staged tree without access to project-only source files."""
    package = tmp_path/"staged"
    sudoku_stage.stage(package)
    script = """
import torch
from experiments.official_eval import sudoku
from experiments.branch_controls.policies import COUNTS, solve
from experiments.decision_stability.model import load_model, smoke_config
assert len(sudoku.check_source()) == 64
torch.set_num_threads(1)
torch.manual_seed(7)
model = load_model(dict(smoke_config(), H_cycles=3, L_cycles=6, L_layers=2, halt_max_steps=16))
x = torch.ones(2, 81, dtype=torch.uint8)
x[:, 2] = 8
with torch.no_grad():
    sudoku.parity(model, x)
    for m in sudoku.POLICIES:
        trace = []
        handle = model.inner.L_level.register_forward_hook(lambda *_: trace.append(1))
        answer = solve(model, x, m, sudoku.SEED)
        handle.remove()
        row = sudoku.method_info(m)
        assert answer.shape == x.shape
        assert (row["candidates"], row["total_steps"], row["depth"]) == COUNTS[m]
        assert row["module_calls"] == len(trace)
        assert row["block_calls"] == 2*len(trace)
"""
    subprocess.run([sys.executable, "-c", script], cwd=package, check=True)
    with pytest.raises(FileExistsError):
        sudoku_stage.stage(package)


@pytest.mark.parametrize("shards", [1, 2, 3, 5, 37])
def test_bounds_preserve_global_batch_indices(shards):
    pieces = [official.bounds(i, shards) for i in range(shards)]
    assert pieces[0][0] == 0 and pieces[-1][1] == 422786
    assert all(x[1] == y[0] for x, y in zip(pieces, pieces[1:]))
    assert all(start % 64 == 0 for start, _ in pieces)
    assert [b for a, end in pieces for b in range(a, end, 64)] == list(range(0, 422786, 64))
    with pytest.raises(ValueError):
        official.bounds(shards, shards)


def test_tokenization_and_whole_grid_scoring(monkeypatch, tmp_path):
    test = tmp_path/"test.csv"
    header = "source,question,answer,rating\n"
    text = header+"a,9"+(".0"*40)+","+"9"*81+",3\nb,"+"."*81+","+"1"*81+",4\n"
    test.write_text(text)
    monkeypatch.setattr(official, "N", 2)
    x = official.column(test, 0, 2)
    y = official.column(test, 0, 2, answers=True)
    assert x[0, 0] == 10 and (x[:, 1:] == 1).all()
    assert (y[0] == 10).all() and (y[1] == 2).all()
    assert np.array_equal(official.column(test, 1, 2), x[1:])
    guess = y.copy()
    guess[0, 0] = 2  # A missed clue fails, even if every original blank is right.
    assert official.matches(guess, y).tolist() == [False, True]
    guess[1, 5] = 0  # A raw padding prediction fails. No projection to a digit.
    assert official.matches(guess, y).tolist() == [False, False]
    test.write_text(text.replace("9"*81, "Z"*81))
    assert np.array_equal(official.column(test, 0, 2), x)
    with pytest.raises(ValueError):
        official.column(test, 0, 2, answers=True)
    test.write_text(text.splitlines()[0]+"\n")
    with pytest.raises(ValueError):
        official.column(test, 0, 2)


def receipts():
    result = []
    for i in range(3):
        start, stop = official.bounds(i, 3)
        n = stop-start
        hit = dict(serial16=np.arange(n) % 3 != 0, hybrid=np.arange(n) % 5 != 0)
        rows = []
        for m, flags in hit.items():
            count = int(flags.sum())
            rows.append(dict(official.method_info(m), count=count, n=n, exact=100*count/n,
                             seconds=i+1, ms=1000*(i+1)/n, peak_bytes=50))
        result.append(dict(job=str(i), shard=i, shards=3, start=start, stop=stop, n=n,
                           dataset="test", split="test", revision=official.TEST_REVISION,
                           test_sha256=official.TEST_HASH, model="TRM-MLP",
                           model_revision=official.CHECKPOINT_REVISION, files=official.FILES,
                           code="fixed", config={}, batch=official.BATCH, methods=list(hit),
                           seed=official.SEED, gpu="GH200", torch="torch", parity=True,
                           elapsed=20, frozen="A", locked="B", flags="C", rows=rows,
                           comparisons=official.paired(hit)))
    return result


def test_aggregate_by_puzzle_and_retain_direction():
    reports = receipts()
    result = official.merge(reports[::-1])
    a, b = result["rows"]
    assert a["ms"] == b["ms"] == 6000/422786
    assert a["count"] == sum(s["rows"][0]["count"] for s in reports)
    assert result["jobs"] == ["0", "1", "2"]
    pair, = result["comparisons"]
    assert (pair["a"], pair["b"]) == ("hybrid", "serial16")
    assert pair["wins"]-pair["losses"] == b["count"]-a["count"]
    assert pair["delta"] == pytest.approx(b["exact"]-a["exact"])
    assert pair["low"] < pair["delta"] < pair["high"]
    assert official.intervals(dict(wins=0, losses=0), official.N)["low"] is None


def test_no_partial_results_or_inconsistent_accounting():
    inputs = receipts()
    for parts in (inputs[:2], inputs + inputs[:1]):
        with pytest.raises(ValueError):
            official.merge(parts)
    for key in ("code", "test_sha256", "start", "seed", "batch", "methods", "parity"):
        parts = copy.deepcopy(inputs)
        parts[0][key] = None
        with pytest.raises(ValueError):
            official.merge(parts)
    for key in ("ms", "exact", "depth", "total_steps", "count", "module_calls", "block_calls"):
        parts = copy.deepcopy(inputs)
        parts[0]["rows"][1][key] += 1
        with pytest.raises(ValueError):
            official.merge(parts)
    parts = copy.deepcopy(inputs)
    parts[1]["comparisons"][0]["wins"] += 1
    with pytest.raises(ValueError):
        official.merge(parts)
