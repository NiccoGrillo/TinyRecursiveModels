"""The scoreboard needs both correct counts and the right unit of observation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from . import editor, maze, sudoku
from .publish import maze_intervals, verify_files


def test_schedules_equal_frozen_design():
    plan = json.loads((Path(__file__).parent / "evidence/design.json").read_text())
    assert plan["maze"] == [maze.cost(m) for m in maze.METHODS]
    assert plan["sudoku"] == [sudoku.method_info(m) for m in sudoku.POLICIES]
    assert plan["editor"] == [editor.specification(k) for k in editor.IDS]


def test_two_draws_on_one_maze_count_together(tmp_path):
    flags = np.zeros((2, 1000, 3), dtype=bool)
    flags[:, :10, 0] = True
    flags[:, :10, 2] = True
    path = tmp_path / "outcomes.npz"
    np.savez_compressed(path, exact=flags)
    report = dict(rows=[dict(id=k) for k in ("solver","base","continued_gain")],
                  pairs=[dict(a=a,b="base",metric="exact",gains=20,losses=0)
                         for a in ("solver","continued_gain")])
    maze_intervals(report,path)
    regular, adaptive = report["pairs"]
    assert regular["resampling_unit"]=="maze"
    assert adaptive["resampling_unit"]=="batch"
    assert regular["low"] > 0
    assert adaptive["low"] == 0
    assert adaptive["high"] > regular["high"]
    report["pairs"][0]["losses"]=1
    with pytest.raises(ValueError):
        maze_intervals(report,path)


def test_seals_exclude_incomplete_output(tmp_path):
    names=["done.json","frozen.json","locked.json","actual.slurm","code.txt"]
    for name in names:
        (tmp_path/name).write_bytes(b"sample")
    sha=hashlib.sha256(b"sample").hexdigest()
    lines=[f"{sha}  {name}\n" for name in names]
    seal=tmp_path/"receipts.sha256"
    seal.write_text("".join(lines[:-1]))
    with pytest.raises(ValueError):
        verify_files(tmp_path)
    seal.write_text("".join(lines))
    assert set(verify_files(tmp_path)) == set(names)
    (tmp_path/names[0]).write_bytes(b"edited")
    with pytest.raises(ValueError):
        verify_files(tmp_path)
