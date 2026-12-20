"""Small hand-counted availability and selection examples."""
import numpy as np
import pytest

from .headroom import coverage, reference, selection


def test_timelines_and_complementary_continuations():
    a = np.zeros((1, 7, 24), dtype=bool)
    a[0, 0, 1] = True
    a[0, 1, 8] = True
    a[0, 2, 6] = True
    a[0, 3, [4, 9]] = True
    a[0, 4, 12] = True
    a[0, 5, 23] = True
    out = coverage(a)
    assert [v["total"] for v in out["first_success"].values()] == [3, 2, 1, 1]
    bank = out["equal_budget"]
    assert [bank[k]["total"] for k in ("initial_four", "continuation_only", "fresh_only",
                                        "both", "neither", "hindsight")] == [1, 1, 1, 1, 3, 4]
    values = list(bank["by_continuation_count"].values())
    assert [v["subsets"] for v in values] == [1, 16, 36, 16, 1]
    # At k=2 the two exclusive options each succeed half the time and the
    # either-option succeeds with probability 3/4, in addition to the prefix.
    assert [v["hits"] for v in values] == [3, 45, 99, 45, 3]
    assert values[2]["pct"] == pytest.approx(100 * 2.75 / 7)
    with pytest.raises(ValueError):
        coverage(a[:, :, :16])


def test_late_gain_need_not_require_late_availability():
    flags = np.zeros((1, 4, 24), dtype=bool)
    flags[0, 0, 10] = True
    flags[0, 1, [1, 10]] = True
    flags[0, 2, 0] = True
    short = np.zeros((1, 4, 2), dtype=np.uint8)
    full = np.full_like(short, 10)
    r = selection(flags, short, full)
    assert r["decisions"] == 8
    for name in ("new_solution_needed", "early_alternative", "lost", "missed_early", "missed_full"):
        assert r[name]["total"] == 2
        assert r[name]["by_solver_reader"] == [[1, 1]]
    assert r["short_errors"]["total"] == 6
    assert r["full_errors"]["total"] == 4
    assert r["mixed_early"]["total"] == 4
    assert r["mixed_full"]["total"] == 6


def test_reference_may_be_one_of_several_good_answers():
    valid = np.array([[[1, 1], [1, 0], [1, 1], [1, 1]]], dtype=bool)
    exact = np.array([[[1, 0], [1, 0], [0, 1], [0, 1]]], dtype=bool)
    individual = np.zeros((1, 4, 1), dtype=np.uint8)
    linked = 1 - individual
    result = reference(valid, exact, individual, linked)
    assert result["both_strict"] == dict(linked_only=2, individual_only=1)
    assert result["one_strict"] == dict(linked_only=0, individual_only=1)
    with pytest.raises(ValueError):
        reference(valid, ~exact, individual, linked)
