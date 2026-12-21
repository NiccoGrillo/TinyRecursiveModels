"""CPU-only synthetic tests for the frozen official Maze-Hard evaluator."""
import hashlib
import json

import numpy as np
import pytest
import torch

from experiments.live_budget.test_adaptive import toy
from experiments.marginal_value.test_priority import params
from experiments.native_comparison import confidence, native
from experiments.official_eval import maze, maze_stage


def test_staging(tmp_path):
    root = tmp_path / "source"
    maze_stage.stage(root)
    lines = (root/"hashes.txt").read_text().splitlines()
    for line in lines:
        digest, name = line.split()
        assert digest == hashlib.sha256((root/name).read_bytes()).hexdigest()
    assert hashlib.sha256((root/"policy.json").read_bytes()).hexdigest() == maze.paths.POLICY
    assert (root/"maze.py").is_file()
    assert (root/"maze_protocol.md").is_file()
    assert not list(root.glob("*.csv"))
    with pytest.raises(ValueError):
        maze.field(root/"hashes.txt", "question")


@torch.no_grad()
def test_standalone_readouts_and_cost():
    ops, x, readers = toy()
    x[:, 0] = 2
    draw = 90917
    bank, obs = native.observed(ops, ops, readers, x, draw)
    rows = torch.arange(len(x))
    indices = {
        "continued_archive": bank["native"][:, -1],
        "continued_energy": bank["native"][:, -2],
        "release_energy": bank["native"][:, -2],
        "continued_energy42": bank["native"][:, 3],
        "continued_mode": obs["choice"][:, -1, confidence.CONTROLS.index("mode")],
        "continued_full": bank["choice"][:, 1, 0],
        "release_full": bank["choice"][:, 1, 0],
        "continued_short": bank["choice"][:, 0, 0],
    }
    assert len(set(maze.IDS)) == len(maze.METHODS)
    for method in maze.METHODS:
        ops.shapes.clear()
        out, extra, checks = maze.deploy(ops, (ops, ops, ops), readers[0], x, draw, params(), method)
        assert all(t.isfinite().all() for t in checks)
        assert out.shape == x.shape
        assert sum(ops.shapes) == (651 if method.id == "continued_gain" else method.depth*method.starts)*16
        if method.id in indices:
            assert torch.equal(out, bank["grids"][rows, indices[method.id].long()])
        if method.id == "continued_gain":
            ref = maze.paths.deploy(ops, ops, readers[0], x, draw, params(), "gain")
            assert torch.equal(out, ref) and len(extra[0]) == 5
        if method.id in ("mixed", "two"):
            ref = maze.engine.deploy(ops, (ops, ops, ops), readers[0], x, draw,
                                     maze.engine.METHODS.index(method.id))
            assert torch.equal(out, ref)


def test_partial_batch_excludes_padding_from_competition():
    scores = torch.arange(16)
    assert maze.tail_rows(scores, 8).tolist() == [6, 7, 8, 9, 10]
    assert maze.tail_rows(scores, 16).tolist() == [11, 12, 13, 14, 15]
    scores[:] = 1
    assert maze.tail_rows(scores, 8).tolist() == [0, 1, 8, 9, 10]
    gain = maze.cost(next(m for m in maze.METHODS if m.id == "continued_gain"))
    assert gain["mean_depth"] == pytest.approx(81.312)
    assert gain["total_steps"] == pytest.approx(650.496)
    assert gain["max_steps"] == 1344


def test_reporting():
    flags = {k: np.ones((2, 1000, len(maze.METHODS)+1), dtype=bool) for k in maze.METRICS}
    flags["exact"][0, :3, 0] = False
    flags["exact"][1, 1, 1] = False
    times = {seed: {k: [dict(seconds=.16, real=16)]*62 + [dict(seconds=.16, real=8)]
                    for k in maze.IDS} for seed in maze.SEEDS}
    report = maze.summarize(flags, times)
    assert report["rows"][0]["exact"] == 99.85
    assert report["rows"][0]["ms"] == pytest.approx(10.08)
    assert report["rows"][0]["full_batch_ms"] == pytest.approx(10)
    assert report["pairs"][0]["gains"] == 3 and report["pairs"][0]["losses"] == 1
    assert report["pairs"][0]["delta_pp"] == .1
    json.dumps(report, allow_nan=False)
    flags["strict"][0, 0, 1] = False
    with pytest.raises(ValueError):
        maze.summarize(flags, times)


def test_receipts_and_integrity(tmp_path):
    from experiments.official_eval import maze_verify as audit
    code = {k: audit.digest(v) for k, v in maze_stage.sources().items()}
    env = {"gpu": "GH200 test fixture", "seed": maze.START}
    cfg = dict(cycles=21, step_size=250, training_noise_scale=.4, forward_dtype="bfloat16", init_std=1)
    times = {seed: {k: [dict(seconds=.16, real=(8 if i == 62 else 16),
                             draw=maze.STREAMS[seed]+100*i, extra_bytes=100, peak_bytes=200)
                        for i in range(63)] for k in maze.IDS} for seed in maze.SEEDS}
    flags = {k: np.ones((2, 1000, len(maze.METHODS)+1), dtype=bool) for k in maze.METRICS}
    np.savez_compressed(tmp_path/"outcomes.npz", **flags)
    (tmp_path/"environment.json").write_text(json.dumps(env))
    (tmp_path/"timing.json").write_text(json.dumps(times))
    seal = dict(**audit.expected(), job="9999999", code=code, environment=env, config=cfg,
                timing_sha=audit.digest(tmp_path/"timing.json"))
    (tmp_path/"sealed.json").write_text(json.dumps(seal))
    report = dict(**seal, **maze.summarize(flags, times), sealed_sha=audit.digest(tmp_path/"sealed.json"),
                  outcomes_sha=audit.digest(tmp_path/"outcomes.npz"))
    (tmp_path/"score.json").write_text(json.dumps(report))
    assert audit.verify(tmp_path) == report
    report["rows"][3]["exact"] -= .05
    (tmp_path/"score.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="recomputed rows mismatch"):
        audit.verify(tmp_path)
