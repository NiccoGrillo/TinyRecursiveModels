"""Small synthetic fixtures for the post-score audit of C8."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from . import c8_audit as audit


def test_identifiers_match_completed_public_run():
    folder = Path(__file__).with_name("evidence")
    raw = (folder/"c8_results.json").read_bytes()
    score = json.loads(raw)
    job = next(j for j in json.loads((folder/"c8.json").read_text())["jobs"] if j["id"] == audit.JOB)
    assert job["verified"] and job["aggregate"] == audit.AGG == hashlib.sha256(raw).hexdigest()
    assert job["receipts"] == audit.RECEIPTS
    assert score["deployment"]["test"] == audit.TEST


def test_repeated_baseline_and_displaced_selections():
    before = np.zeros((1, 1, 4, 4), bool)
    before[0, 0, 1:4, -1] = True
    before[0, 0, [1, 2], 0] = True
    after = np.zeros((2, 1, 4, 4), bool)
    after[:, 0, [0, 2, 3], -1] = True
    after[:, 0, 3, 0] = True
    after[0, 0, [0, 2], 0] = True
    assert audit.changes(before, after) == dict(
        n=8, new=2, new_selected=1, lost=2, lost_selected=2,
        both=4, both_gained=2, both_displaced=1, net_selected=0)
    after[0, 0, 1, 0] = True
    with pytest.raises(ValueError):
        audit.changes(before, after)


def test_separate_shortest_from_preserved_board_and_chosen_vs_available():
    x = np.array([[3, 2, 1, 4]]*4, np.uint8)
    grids = np.repeat(x[:, None], 8, axis=1)
    grids[:, :, 1] = 5
    grids[0, 0, 0] = 5
    grids[1, :, [2, 3]] = 2
    grids[2, 0, 2] = 5
    f = np.ones((4, 8, 3), bool)
    f[0, 0, :2] = False
    f[1, :, :2] = False
    f[2, 0] = False
    assert audit.corruption(x, grids, f, np.zeros(4, int)) == dict(
        n=4, shortest_slots=31, damaged_slots=9, first_slot_damaged=2, picked_damaged=2,
        strict_also_available=1, one_cell_only=1, bad_cells=3,
        start_to_path=1, wall_to_blank=1, goal_to_blank=1)
    f[0, 0, 1] = True
    with pytest.raises(ValueError):
        audit.corruption(x, grids, f, np.zeros(4, int))


def test_order_and_duplicate_neutral_grid_assignment():
    # The first layout has separate roles. The second offers the same answer twice.
    grids = np.ones((2, 2, 8, 3), np.uint8)
    grids[0, 0, :4] = 2
    grids[0, 1, 4:] = 2
    energy = np.full((2, 2, 8), 5., np.float32)
    energy[:, 0, :4] += 4
    energy[:, 1, 4:] += 4
    flags = np.repeat((grids[..., :1] == 2), 3, axis=-1)
    choices = np.array([[1, 0], [4, 0]], np.uint8)
    rows = audit.role_rows(grids, energy, choices, flags)
    summary = audit.preference([rows])
    assert summary["n"] == 4 and summary["median_energy_by_role"] == [9., 5.]
    assert summary["median_paired_min_energy_A_minus_B"] == 4.
    assert summary["chosen_slot_A"] == 1
    assert summary["chosen_grid_shared"] == 2
    assert summary["chosen_grid_A_only"] == summary["chosen_grid_B_only"] == 1
    assert summary["strict"] == summary["exact"] == dict(A_only=2, B_only=0, A_only_selected=1, B_only_selected=0)
