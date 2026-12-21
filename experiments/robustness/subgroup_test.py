"""Synthetic cases and aggregate checks. No test boards or private job files needed."""
import numpy as np
import pytest

from . import subgroups as s


def test_paired_limits_keep_uncertainty_at_the_boundary():
    lo, hi = s.paired_limits(0, 0, 100, 30)
    assert hi == pytest.approx(1e2 * (1-(.05/120)**.01))
    assert lo == -hi and hi > 0
    for w, l in [(100, 0), (0, 93), (20, 7), (1, 1)]:
        start, stop = s.paired_limits(w, l, 100, 30)
        assert -100 <= start <= w-l <= stop <= 100
        assert s.paired_limits(l, w, 100, 30) == pytest.approx((-stop, -start))
        narrower = s.paired_limits(w, l, 100, 1)
        assert start <= narrower[0] <= narrower[1] <= stop
    with pytest.raises(ValueError):
        s.paired_limits(60, 41, 100, 30)


def test_same_rating_stays_together_and_source_check_uses_the_same_cuts(monkeypatch):
    rating = np.array([3,3,3,3,3,17,17,17,17,34,34,34,34,35,50,80])
    source = np.array(["A"]*15+["B"])
    monkeypatch.setattr(s, "MIN_SOURCE", 2)
    full, checks = s.bands(rating, source)
    assert [mask.sum() for _, _, mask in full] == [5,4,4,3]
    np.testing.assert_array_equal(sum(mask for _, _, mask in full), np.ones_like(rating))
    assert [name for name, _, _ in checks] == ["A"]*3
    hits = {m: np.zeros_like(rating, dtype=bool) for m in s.sudoku.POLICIES}
    hits["views"][13:] = True
    hits["hybrid"][13] = True
    group = s.summarize(rating, source, hits, checks[-1], 21)
    assert group["label"] == "35–80" and group["n"] == 2
    pair = group["comparisons"][1]
    assert (pair["wins"], pair["losses"], pair["delta"]) == (0, 1, -50.)


def test_reconcile_public_aggregates_and_family():
    report, original = s.publish.read(s.DEST), s.publish.read(s.SCOREBOARD)
    assert report["scoreboard_sha256"] == s.sudoku.sha(s.SCOREBOARD)
    assert report["test_sha256"] == original["test_sha256"] == s.sudoku.TEST_HASH
    s.reconcile(report["groups"], original)
    groups = report["groups"]+report["sensitivity"]
    assert report["family"] == len(groups)*len(s.PAIRS)
    for group in groups:
        n = group["n"]
        assert sum(group["source_counts"].values()) == n
        solves = {r["id"]: r["count"] for r in group["rows"]}
        assert list(solves) == original["methods"]
        for r in group["rows"]:
            assert r["n"] == n and r["exact"] == pytest.approx(100*r["count"]/n)
        for pair, (a, b) in zip(group["comparisons"], s.PAIRS, strict=True):
            w, l = pair["wins"], pair["losses"]
            assert (pair["a"], pair["b"], pair["n"]) == (a, b, n)
            assert w-l == solves[a]-solves[b]
            assert pair["delta"] == pytest.approx(100*(w-l)/n)
            limits = s.paired_limits(w, l, n, report["family"])
            assert (pair["low"], pair["high"]) == pytest.approx(limits)
    report["groups"][1]["comparisons"][0]["wins"] += 1
    with pytest.raises(ValueError, match="paired"):
        s.reconcile(report["groups"], original)
