"""C9 cross-draw analysis. Synthetic grades and frozen aggregate identities only."""
import json
from pathlib import Path

import numpy as np
import pytest

from . import c9_matched as replay, c9_recount as recount


def cases():
    cases = np.zeros((3, 3, 4, 3, 8), bool)
    cases[..., 0] = True
    cases[0, :2, 0, :, 0] = False  # Two eligible screens on one maze.
    cases[0, 0, 0, 1, 5] = True
    cases[0, 2, 0, 0, 7] = True  # Only native finds it on target 2.
    return cases


def test_separate_eligibility_and_comparison():
    r = replay.describe(cases(), 200)
    a, b = r["one_screen"], r["two_screens"]
    assert a["mazes"] == b["mazes"] == 1
    assert (a["comparisons"], a["same"], a["partners"], a["gains"], a["losses"]) == (8, 2, 1, 1, 4)
    assert (b["comparisons"], b["same"], b["partners"], b["losses"]) == (2, 1, 0, 2)
    assert b["undefined_resamples"] > 0 and b["paired_pp_95"] is None
    assert r["panel"]["native_miss_with_another_draw_hit"] == 2


def test_exhaustive_enumeration():
    rng = np.random.default_rng(42)
    grades = rng.random((3, 3, 33, 3, 8)) < 0.15
    grades[..., :4] = grades[..., :1, :4]
    r = replay.describe(grades, 80)
    for k, key in enumerate(("one_screen", "two_screens"), 1):
        outcomes = []
        for panel in grades:
            for i, j in np.ndindex(3, 33):
                misses = sum(not panel[t, j, 0].any() for t in range(3) if t != i)
                times = misses if k == 1 else int(misses == 2)
                for _ in range(times):
                    for donor in (1, 2):
                        outcomes.append((panel[i, j, 0, 4:].any(), panel[i, j, donor, 4:].any()))
        a, b = np.array(outcomes).T
        assert (r[key]["same"] * 2, r[key]["partners"]) == (a.sum(), b.sum())
        assert (r[key]["gains"], r[key]["losses"]) == ((~a & b).sum(), (a & ~b).sum())


def test_no_misses_or_malformed_guards():
    g = cases()
    g[..., 0] = True
    r = replay.describe(g, 50)
    assert r["one_screen"]["net_pp"] is None
    assert r["panel"]["preserve_one"]["upper_envelope"]["estimate_pp"] == 0
    g[1, 2, 0, 1, 1] = True
    with pytest.raises(ValueError):
        replay.describe(g, 50)


def test_released_frequencies_and_tamper():
    recount.main([])
    patterns = np.loadtxt(recount.HERE / "c9_layout_counts.csv", delimiter=",", skiprows=1, dtype=int)
    reference = json.loads((recount.HERE / "c9_matched.json").read_text())
    patterns[2, recount.COLUMNS.index("two_losses")] += 1
    with pytest.raises(ValueError, match="totals"):
        recount.verify(patterns, reference)


def test_second_count_from_grade_arrays():
    grades = np.random.default_rng(42).random((3, 3, 1000, 3, 8)) < 0.14
    grades[..., :4] = grades[..., :1, :4]
    patterns = recount.tabulate(np.repeat(grades[..., None], 3, axis=-1))
    recount.verify(patterns, replay.describe(grades))


def test_envelope_and_frozen_counts():
    p = np.linspace(0, 1, 8193)
    r = (1-p)**8
    upper = np.minimum(8*p, 1) - (1-r)
    assert np.all(upper <= r*(1-r*r)/(1-(7/8)**16) + 1e-14)
    d = json.loads((Path(__file__).parent / "evidence/c9_matched.json").read_text())
    panel, a = d["panel"], d["all_eight_vs_mixed"]
    assert d["native_misses"] == 360 and d["one_screen"]["comparisons"] == 4*360
    assert panel["native_miss_with_another_draw_hit"] == 360 - 89*3
    assert sum(row["mixed"] for row in panel["pairs"]) == a["partners"] == 17576
    assert sum(row["net"] for row in d["first_four"].values()) == a["gains"]-a["losses"] == 296
    assert panel["preserve_one"]["upper_envelope"]["estimate_pp"] == round(100*93/9000/(1-(7/8)**16), 4)
