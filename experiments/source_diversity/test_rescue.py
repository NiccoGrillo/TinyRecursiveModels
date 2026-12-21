"""Synthetic CPU fixtures and replay integrity for the rescue diagnostic."""
import numpy as np
import pytest

from . import report as r
from . import rescue as d


def example():
    n = 16
    first = np.tile(np.arange(8, dtype=np.uint8), (n, 4, 1))
    # One, two, three and four unique grids among the four retained starts.
    for row in range(3):
        first[row, :3, row+1:4] = 0
    # In split row 0 each half is constant. The joint control has eight
    # distinct grids here and instead has eight identical grids on row 4.
    first[0, 2, 4:] = 4
    first[4, 3] = 0
    energy = np.zeros_like(first, dtype=np.float32)
    scores = np.zeros((n, 4, 4, 8), np.float32)
    choices = np.zeros((n, 4, 4), np.uint8)
    flags = np.zeros_like(first, dtype=bool)

    def correct(row, arm, num=4):
        flags[row, arm, 4] = True
        scores[row, arm, :num, 4] = 2.
        choices[row, arm, :num] = 4

    correct(0, 0, 3)
    correct(1, 1)
    correct(2, 0)
    correct(2, 1, 3)
    correct(3, 0)
    # Row 4 has an available but overlooked split solution. It must not be
    # counted among the failures defined by availability.
    correct(4, 2, 0)
    correct(4, 1)
    return dict(first=first, energy=energy, scores=scores, choices=choices,
                **{k: flags.copy() for k in r.METRICS})


def test_recoveries_are_matched_and_denominators_differ():
    result = d.analyze({s: example() for s in r.SEEDS}, 16)
    groups = result["by_distinct_first_four"]
    assert [groups[str(k)]["panels"] for k in range(1, 5)] == [2, 2, 2, 24]
    total = result["split_failed"]
    assert total["panels"] == 30 and total["distinct_layouts"] == 15
    assert total["availability_switches"]["both"] == 2
    assert total["availability_switches"]["mixed_only"] == 4
    assert total["availability_switches"]["two_only"] == 2
    assert total["returned_switches"]["trials"] == 120
    assert total["returned_switches"]["net_by_anchor"] == [4, 4]
    mixed = groups["1"]["methods"]["mixed"]
    assert mixed["available"]["panels"] == 2 and mixed["available_pct"] == 100
    assert mixed["missed_available"] == 2 and mixed["returned_pct"] == 75
    assert mixed["returned_by_reader"] == [2, 2, 2, 0]
    assert result["outside_split_failure"]["two_only"] == 8


def test_split_duplicates_do_not_define_joint_unanimity():
    result = d.analyze({s: example() for s in r.SEEDS}, 16)
    split = result["split_failed_each_half_constant"]
    joint = result["joint_failed_all_eight_identical"]
    assert split["panels"] == joint["panels"] == 2
    assert split["availability_switches"]["mixed_only"] == 2
    assert joint["availability_switches"]["two_only"] == 2
    assert result["packing"]["joint_identical_and_split_constant_halves"]["panels"] == 0
    assert result["packing"]["joint_identical_outside_split_failure"]["panels"] == 2


def test_empty_group_and_bad_deployments():
    panels = {s: example() for s in r.SEEDS}
    for v in panels.values():
        v["first"][4, 3] = np.arange(8)
    assert d.analyze(panels, 16)["joint_failed_all_eight_identical"]["methods"]["mixed"]["returned_pct"] is None
    with pytest.raises(ValueError, match="incomplete"):
        d.analyze({17: panels[17]}, 16)
    panels[17]["first"][0, 2, 4:] = 0
    with pytest.raises(ValueError, match="duplicate"):
        d.analyze(panels, 16)
    panels[17] = example()
    panels[53]["choices"][0, 0, 0] = 0
    with pytest.raises(ValueError, match="choice"):
        d.analyze(panels, 16)


def test_seals_and_frozen_report(tmp_path, monkeypatch):
    (tmp_path/"report.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected registered"):
        d.verified(tmp_path)
    result = d.report()
    assert result == r.read(r.EVIDENCE/"rescue.json")
    assert result["exploratory"] and "primary_pass" not in result
    assert result["split_failed"]["panels"] == 418
    original = r.sha
    monkeypatch.setattr(r, "sha", lambda p: "a"*64 if p.name == "decisions.npz" else original(p))
    with pytest.raises(ValueError, match="changed decisions"):
        d.report()
