"""Verify the hindsight comparisons and the archived receipt chain."""
import numpy as np
import pytest

from . import selector_union as union
from .test_diagnostic import fixture


def test_fixed_outputs_and_original_view_are_different_pools():
    d = fixture()
    c = d["choice"][:, 1]
    c[:, [union.METHODS.index(m) for m in union.CONTROLS]] = 2
    c[:, union.diagnostic.READER] = 3
    d["strict"][0, 1, 0] = True   # Only identity recovers this.
    d["strict"][1, 1, 3] = True   # Only readers recover this.
    d["strict"][2, 1, 2] = True   # All controls recover this.
    d["strict"][3, 1, 4] = True   # Omitted learned ablation cannot enter the union.
    c[3, union.METHODS.index("counts")] = 4
    d["strict"][4, 1, 7] = True   # A single fixed rule suffices.
    c[4, union.METHODS.index("q")] = 7
    d["shortest"][:] = d["strict"]
    d["exact"][0, 1, 0] = True
    out = union.summarize(d)["by_clock"]
    s = out["400"]["strict"]
    assert s["available"] == 5 and s["unavailable"] == 2*union.BATCH-5
    assert s["reader_overlooked_by_fit"] == [4]*4
    assert s["extra_layouts_from_identity"] == 1
    a, b = s["selector_union"], s["union_plus_identity"]
    assert (a["solved"], b["solved"]) == (2, 3)
    assert (a["overlooked"], b["overlooked"]) == (3, 2)
    assert a["recovered_by_every_fit"] == b["recovered_by_every_fit"] == 1
    assert b["recovered_by_no_fit"] == 1
    assert b["layouts_lost_by_every_fit"] == 3
    assert b["reader_minus_oracle"]["losses"] == [3]*4
    assert b["reader_minus_oracle"]["gains"] == [1]*4
    assert b["reader_minus_oracle"]["change_pp"] == -200/(2*union.BATCH)
    assert "criterion" not in a["reader_minus_oracle"]
    assert out["400"]["exact"]["selector_union"]["solved"] == 0
    assert out["400"]["exact"]["union_plus_identity"]["solved"] == 1
    assert out["100"]["strict"]["available"] == 0
    assert out["100"]["strict"]["selector_union"]["reader_minus_oracle"]["low_pp"] is None


def test_duplicate_views_count_and_fit_specific_harms():
    d = fixture()
    d["first"][0, 0, 1:3] = 0
    d["strict"][0, 0, :3] = True
    d["strict"][1, 0, :4] = True
    d["shortest"][:] = d["strict"]
    d["choice"][0, 0, union.diagnostic.READER] = [3, 0, 0, 5]
    s = union.summarize(d)["by_clock"]["100"]["strict"]
    assert s["by_successful_views"]["3"]["layouts"] == 1
    assert s["by_successful_views"]["4"]["layouts"] == 1
    assert s["successful_minority"]["reader_by_fit"] == [0, 1, 1, 0]
    assert s["successful_minority"]["layouts"] == 1
    a = s["selector_union"]
    assert a["reader_minus_oracle"]["losses"] == [1, 0, 0, 1]
    assert a["layouts_lost_by_any_fit"] == 1 and a["layouts_lost_by_every_fit"] == 0
    # Two equal-sized batches. Paired resampling keeps all four reader fits together.
    assert a["reader_minus_oracle"]["low_pp"] == -50/union.BATCH
    assert a["reader_minus_oracle"]["high_pp"] == 0
    d["choice"][0, 0, union.METHODS.index("q"), 0] = 3
    with pytest.raises(ValueError, match="control decisions"):
        union.summarize(d)


def test_sealed_replay_reproduces_the_saved_diagnostic():
    evidence = union.diagnostic.ROOT
    row = union.analyze()
    assert row == union.transfer.load(evidence/"selector_union.json")
    assert row["sources"]["report_sha"] == union.transfer.digest(evidence/"report.json")
    for panels in row["by_clock"].values():
        for result in panels.values():
            groups = list(result["by_successful_views"].values())
            assert sum(v["layouts"] for v in groups) == row["layouts"]
            assert sum(v["selector_union"] for v in groups) == result["selector_union"]["solved"]
            reader = np.sum([v["reader_by_fit"] for v in groups], axis=0)
            assert reader.tolist() == result["reader_solved_by_fit"]
