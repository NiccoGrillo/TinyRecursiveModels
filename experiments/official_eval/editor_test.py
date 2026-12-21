"""CPU-only fixtures for the official editor study. No data or training."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import editor, editor_stage


def test_staged_fits(tmp_path):
    root = tmp_path/"editor"
    editor_stage.stage(root)
    for line in (root/"hashes.txt").read_text().splitlines():
        sha, name = line.split()
        assert sha == hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name in ("maze.py", "editor.py", "evaluate.py", "revision_eval.py", "revision.py",
                 "expected.json", "editor_fits.json", "queue.sh", "evaluate.slurm"):
        assert (root/name).is_file()
    assert not list(root.glob("*.csv"))
    fits = json.loads((root/"editor_fits.json").read_text())
    for seed, job in editor.LONG.items():
        by_id = fits[str(seed)]
        assert set(by_id) == set(editor.IDS[1:])
        for arm in ("paired", "private"):
            assert by_id[arm+"_16000"]["job"] == job
            assert by_id[arm+"_8000"]["schedule"] == by_id[arm+"_16000"]["prefix"]


def test_accounting():
    for key in editor.IDS:
        row = editor.specification(key)
        assert row["total_steps"] == row["max_steps"] == 336
        assert row["depth"] == row["mean_depth"] == 42
        assert row["editor_rounds"] == (0 if key == "width8" else 4)
        assert row["editor_worker_rounds"] == (0 if key == "width8" else 16)
        assert row["candidates"] == (8 if key == "width8" else 12)


def test_timing_and_containment(monkeypatch, tmp_path):
    x = torch.zeros(editor.N, 900, dtype=torch.uint8)
    x[:, 0] = torch.arange(editor.N) % 6
    timings = {seed: {key: [] for key in editor.IDS} for seed in editor.SEEDS}
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 10)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 15)
    ticks = iter(np.arange(10000)*.16)
    monkeypatch.setattr(editor.maze, "clock", lambda: float(next(ticks)))
    bad = False

    def execute(solver, reader, models, tokens, draw, arm):
        assert len(tokens) == 16
        k = 8 if arm == "width8" else 12
        if arm != "width8":
            assert models[arm].startswith(arm+"_")
        panel = tokens[:, None].repeat(1, k, 1)
        if bad and arm == "paired":
            panel[:, 1, 0] += 1
        return panel[:, 0], panel, torch.zeros(16, dtype=torch.long), torch.zeros(16, k)

    api = SimpleNamespace(execute=execute, save_json=lambda *args: None)
    nets = {k: k for k in editor.IDS[1:]}
    for seed in editor.SEEDS:
        result, indices = editor.generate(api, None, None, nets, x, seed, timings, 0, tmp_path)
        assert result.shape == (1000, 5, 900)
        assert np.all(result == x.numpy()[:, None]) and not indices.any()
    flags = {m: np.ones((2, 1000, 5), bool) for m in editor.maze.METRICS}
    flags["exact"][0, :3, 0] = False
    flags["exact"][1, :2, 3] = False
    summary = editor.summarize(flags, timings)
    assert summary["rows"][0]["exact"] == 99.85
    assert summary["rows"][0]["ms"] == pytest.approx(10.08)
    assert summary["rows"][0]["full_batch_ms"] == pytest.approx(10)
    assert summary["pairs"][0]["gains"] == 3 and summary["pairs"][0]["losses"] == 2
    assert summary["pairs"][0]["delta_pp"] == .05
    json.dumps(summary, allow_nan=False)
    from . import maze_verify as audit
    expected, code = audit.editor_expected()
    env = {"gpu": "GH200 test fixture", "seed": editor.maze.START}
    cfg = dict(cycles=21, step_size=250, training_noise_scale=.4, forward_dtype="bfloat16", init_std=1)
    np.savez_compressed(tmp_path/"outcomes.npz", **flags)
    (tmp_path/"environment.json").write_text(json.dumps(env))
    (tmp_path/"timing.json").write_text(json.dumps(timings))
    seal = dict(**expected, job="9999999", code=code, environment=env, config=cfg,
                timing_sha=audit.digest(tmp_path/"timing.json"))
    (tmp_path/"sealed.json").write_text(json.dumps(seal))
    report = dict(**seal, **summary, sealed_sha=audit.digest(tmp_path/"sealed.json"),
                  outcomes_sha=audit.digest(tmp_path/"outcomes.npz"))
    (tmp_path/"score.json").write_text(json.dumps(report))
    assert audit.verify(tmp_path) == report
    bad = True
    with pytest.raises(ValueError, match="unmatched eight originals"):
        editor.generate(api, None, None, nets, x, seed, timings, 0, tmp_path)
