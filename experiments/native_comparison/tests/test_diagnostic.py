"""Synthetic selector outcomes and pinning tests. No solver or reader inference."""
import json

import numpy as np
import pytest

from experiments.native_comparison import diagnostic as d
from experiments.native_comparison import report as r
from .test_report import record


def records():
    # The first half has equal valid copies at 1 and 10, and a valid grid at 20.
    # In the second half only 20 succeeds. Energy picks 10 in the archive.
    picks = np.zeros((32, len(r.WINDOWS), len(r.CONTROLS)), dtype=np.uint8)
    picks[:, 1] = 8
    picks[:, 2] = 20
    return [(record(), dict(choice=picks.copy())) for _ in r.SEEDS]


def test_union_eligibility_and_no_mixing():
    panels = records()
    # On a single stream let one archive rule rescue a further case.
    panels[0][1]["choice"][16, 3, -1] = 20
    out = d.outcomes(panels, "strict")
    assert out["slots"][0, 0, 0] == 3 and out["distinct"][0, 0, 0] == 2
    assert out["union"].shape == (2, 32, 1)
    assert out["union"][0, 16, 0] and not out["union"][1, 16, 0]
    assert out["expanded"].all()
    u = d.union_summary(out, "union")
    assert u["coverage"]["successes"] == 33 and u["coverage"]["decisions"] == 64
    assert u["overlooked_panels"] == u["recovered_by_all_fits"] == 31
    assert u["overlooked_layouts"] == 16 and u["overlooked_by_distinct_valid_grids"][1] == 31
    assert u["full_minus_union"]["gains"] == 124
    assert d.union_summary(out, "expanded")["full_minus_union"]["gains"] == 0


def test_reader_harms_and_partial_recovery():
    out = d.outcomes(records(), "strict")
    out["full"][0, 0, :] = False
    out["full"][0, 1, 1] = False
    out["full"][1, 16, :] = False
    out["full"][1, 17, 1] = False
    u = d.union_summary(out, "union")
    assert (u["lost_by_any_fit"], u["lost_by_all_fits"]) == (2, 1)
    assert (u["recovered_by_all_fits"], u["recovered_by_no_fit"]) == (30, 1)
    assert u["full_minus_union"]["gains"] == 123 and u["full_minus_union"]["losses"] == 5


def test_early_failure_accounting():
    out = d.outcomes(records(), "strict")
    out["available"][0, 31] = False
    out["short"][0, 0, 1] = False
    out["energy"][0, 16] = True
    out["energy"][1, 1] = False
    c = r.contrast(out["short"], out["energy"])
    p = d.early_vs_fixed(out, "energy", c)
    assert p["short_wins"] == 4 and p["short_losses_with_early_answer"] == 1
    assert p["short_losses_without_early_answer"] == p["no_archive_answer"] == 4
    assert p["no_early_answer_but_late_available"] == 124 and p["short_missed_available"] == 1
    assert p["fixed_failures"] == 128 and p["fixed_missed_available"] == 124
    with pytest.raises(ValueError, match="decomposition"):
        d.early_vs_fixed(out, "energy", dict(c, gains=3))
    out["short"][0, 31, 0] = True
    with pytest.raises(ValueError, match="eligibility"):
        d.early_vs_fixed(out, "energy", c)


def test_same_draw_comparisons_and_metric_choice():
    panels = {f: records() for f in r.FAMILIES}
    # Make the listed-last selector win on strict. Retain it when exact changes.
    for a, fixed in panels["continued"]:
        fixed["choice"][:, 3, -1] = 20
        a["exact"][:, 20] = False
    result = d.summarize(panels)
    json.dumps(result, allow_nan=False)
    for m in r.METRICS:
        part = result[m]
        assert set(part["continued"]["short_minus_archive_control"]) == set(d.FIXED)
        assert part["continued"]["short_vs_best"]["control"] == "consensus"
        assert part["released"]["short_vs_best"]["control"] == "energy"
    common = result["strict"]["common_descent_budget"]
    assert common["continued_full_minus_released_terminal"]["gains"] == 256
    assert common["continued_full_minus_released_full"]["gains"] == 0
    assert result["exact"]["overlap"]["released_available_same_stream"] == 32
    assert result["exact"]["overlap"]["all_four_archives_empty"] == 0


def test_changed_frozen_report_is_rejected(tmp_path, monkeypatch):
    file = tmp_path/"report.json"
    file.write_text('{"accounting":{"job":"9723358"}}')
    with pytest.raises(ValueError, match="unexpected"):
        d.verified(tmp_path)
    monkeypatch.setattr(d, "REPORT_SHA", r.sha(file))
    monkeypatch.setattr(r, "report", lambda root: {})
    with pytest.raises(ValueError, match="audit differs"):
        d.verified(tmp_path)
