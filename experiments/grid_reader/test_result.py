"""Check the frozen transfer result and distinct-vs-equal candidate choices."""
from .report import HERE, read, report


def test_reproduction():
    d = report(HERE/"evidence/jobs/9703656")
    assert read(HERE/"evidence/report.json") == d
    assert not d["primary_pass"] and d["grid_minus"]["scalar"]["gains"] == [0, 0]
    assert d["diagnostic"]["selected_index_diff_mean"]["halt"] > 0
    assert sum(d["diagnostic"][k] for k in ("both", "neither", "first_two_only", "last_only")) == d["test"]
    assert d["grid_minus"]["serial26"]["low_pp"] > 0
