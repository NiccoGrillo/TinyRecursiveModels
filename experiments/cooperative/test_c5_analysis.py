import json

import numpy as np
import pytest

from .c5_analysis import REQUIRED, summarize


def outcome(protected, worker):
    worker = np.asarray(worker, bool)
    available = protected | worker
    return np.stack((available, available, worker, available), -1)


def fixture(protected):
    return {k: outcome(protected, np.zeros_like(protected)) for k in REQUIRED}


def test_generation_and_selection_separate():
    protected = np.array([[0, 0], [0, 1], [0, 0], [1, 1], [1, 1]], bool)
    results = fixture(protected)
    results["full"] = outcome(protected, [[1, 1], [1, 0], [0, 0], [1, 0], [0, 0]])
    results["private"] = outcome(protected, [[0, 0], [0, 1], [1, 0], [0, 0], [0, 0]])
    for arm, i, j in (("full", 1, 0), ("full", 3, 0), ("private", 4, 1)):
        results[arm][i, j, [0, 3]] = False
    results["full"][0, 0, 3] = False  # valid alternative route
    results["all_adapted"] = np.zeros_like(results["full"])
    results["endpoint"] = results["private"].copy()
    report = summarize(protected, results)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["opportunity"]["hits"] == 5
    assert report["opportunity"]["layouts_with_failure"] == 3
    full = report["methods"]["full"]
    assert full["exact"]["hits"] == 5 and full["returned"]["hits"] == 6
    assert full["conditional_worker"]["pct"] == 60 and full["conditional_returned"]["pct"] == 40
    assert full["repeated_worker"]["n"] == 2 and full["repeated_returned"]["hits"] == 1
    assert full["reader_miss"]["pct"] == 20 and full["protected_harm"]["pct"] == 10
    pair = report["contrasts"]["private"]
    assert pair == report["contrasts"]["endpoint"]
    assert pair["panel_transitions"] == [[1, 1, 2], [0, 0, 1], [1, 1, 3]]
    primary = pair["conditional_worker"]
    assert (primary["n"], primary["gains"], primary["losses"], primary["change_pp"]) == (5, 3, 1, 40)
    assert primary["discordant"] == 4 and primary["layouts_any_difference"] == 3
    assert primary["positive_each_draw"] and [d["n"] for d in primary["by_draw"]] == [3, 2]
    assert pair["available"]["net"] == 2
    assert pair["reader_miss"]["net"] == pair["returned"]["net"] == 1
    assert pair["protected_harm"]["gains"] == pair["protected_harm"]["losses"] == 1
    other = report["contrasts"]["all_adapted"]
    assert "conditional_worker" not in other and "protected_harm" not in other
    assert other["returned"]["net"] == 6


def test_layout_bootstrap_resamples_the_denominator():
    protected = np.zeros((32, 2), bool)
    protected[16:, 1] = True
    results = fixture(protected)
    gains = np.zeros_like(protected)
    gains[:16] = True
    results["full"] = outcome(protected, gains)
    results["private"] = outcome(protected, ~gains)
    report = summarize(protected, results)
    paired = report["contrasts"]["private"]["conditional_worker"]
    # Sixteen layouts with two gains, sixteen with one eligible loss.
    # An unweighted average of within-layout percentages would give zero.
    assert paired["change_pp"] == pytest.approx(100 / 3)
    # A resample with k of the first kind has effect (3k-32)/(32+k).
    # Central 95% of Binomial(32,.5) places k around 10-11 to 21-22.
    lo, hi = paired["ci95_pp"]
    assert -5 < lo < 3 and 58 < hi < 64
    assert paired["valid_resamples"] == 50_000
    assert summarize(protected[::-1], {k: x[::-1] for k, x in results.items()}) == report


def test_sparse_and_absent_opportunities():
    protected = np.ones((32, 1), bool)
    report = summarize(protected, fixture(protected))
    assert report["methods"]["full"]["conditional_worker"]["pct"] is None
    pair = report["contrasts"]["release"]["conditional_worker"]
    assert pair["n"] == 0 and pair["ci95_pp"] is pair["change_pp"] is None
    assert pair["positive_each_draw"] is None and pair["layout_ties"] == 0
    assert "repeated_worker" not in report["methods"]["full"]
    protected[:2] = False
    results = fixture(protected)
    results["full"][0] = True
    results["private"][1] = True
    pair = summarize(protected, results)["contrasts"]["private"]["conditional_worker"]
    assert pair["ci95_pp"] == [-100, 100]
    assert 41_000 < pair["valid_resamples"] < 45_000


def test_opposing_draws_are_not_independent_or_repeated_rescues():
    protected = np.zeros((4, 2), bool)
    results = fixture(protected)
    results["full"][:, 0] = True
    results["retry"][:, 1] = True
    report = summarize(protected, results)
    assert report["methods"]["full"]["repeated_worker"]["hits"] == 0
    pair = report["contrasts"]["retry"]["conditional_worker"]
    assert pair["layout_ties"] == pair["layouts_both_gains_and_losses"] == 4
    assert pair["discordant"] == 8 and pair["ci95_pp"] is None
    assert pair["interval_status"] == "constant_layout_ratio"


def test_invalid_or_inconsistent_outcomes():
    protected = np.ones((3, 2), bool)
    results = fixture(protected)
    for bad in (protected.astype(int), protected[:, 0], protected[:0], np.ma.array(protected)):
        with pytest.raises(ValueError, match="protected"):
            summarize(bad, results)
    with pytest.raises(ValueError, match="aligned"):
        summarize(protected, dict(results, full=results["full"][:, :1]))
    with pytest.raises(ValueError, match="seven protected"):
        summarize(protected, dict(results, full=np.zeros_like(results["full"])))
    results["private"][0, 0, 0] = False
    with pytest.raises(ValueError, match="exact"):
        summarize(protected, results)
    del results["standard"]
    with pytest.raises(ValueError, match="require methods"):
        summarize(protected, results)
