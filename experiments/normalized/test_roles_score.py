"""Synthetic C7 panels with observable selection errors and shared anchors."""
import json

import numpy as np
import pytest

from experiments.normalized import paired, roles_score as r


def panels():
    return {name: dict(choice=np.full((3,1000), 4, dtype=np.uint8),
                       **{m: np.zeros((3,1000,8), dtype=bool) for m in r.METRICS})
            for name in r.POLICIES}


def set_hit(row, layouts, slot=4, anchors=slice(None), metric="exact"):
    for name in r.METRICS[r.METRICS.index(metric):]:
        row[name][anchors, layouts, slot] = True


def test_conditional_denominators_gains_losses_and_overlooked_rescues():
    data = panels()
    for row in data.values():
        set_hit(row, slice(0, 100), slot=0)
        row["choice"][:, :99] = 0  # one protected success per seed is lost
        set_hit(row, slice(100, 110), metric="strict")
        set_hit(row, 110, metric="shortest")
    set_hit(data["targeted"], slice(120, 150))
    set_hit(data["targeted"], slice(150, 155), slot=6)  # available, reader misses
    set_hit(data["base"], slice(120, 125), slot=5)  # target gains from reader changes
    set_hit(data["base"], slice(154, 160))
    out = r.aggregate(data, {k: [12.,14.,16.] for k in data})
    json.dumps(out, allow_nan=False)
    assert out["timing"]["ordinary"]["ms_per_maze"] == 14.
    exact = out["policies"]["targeted"]["exact"]
    assert exact["returned"]["counts_by_seed"] == [129]*3
    assert exact["available"]["correct"] == 135*3
    assert exact["reader_misses"] == 18
    assert exact["overlooked_rescues"] == 15 and exact["lost_protected"] == 3
    assert exact["conditional_available"]["correct"] == 105
    assert exact["conditional_available"]["n"] == 2700
    assert exact["conditional_returned"]["correct"] == 90
    assert exact["second_slots"]["n"] == 12000
    assert exact["second_slots"]["correct"] == 105
    assert out["policies"]["targeted"]["strict"]["returned"]["correct"] == 139*3
    assert out["policies"]["targeted"]["shortest"]["returned"]["correct"] == 140*3
    delta = out["comparisons"]["base"]["metrics"]["exact"]
    ret = delta["returned"]
    assert ret["gains"] == 90 and ret["losses"] == 18 and ret["change_pp"] == 2.4
    assert ret["gains_from_unavailable"] == 75 and ret["losses_to_unavailable"] == 15
    assert delta["available"]["gains"] == 87 and delta["available"]["losses"] == 15
    assert delta["available"]["conditional_change_pp"] == pytest.approx(100*24/900)
    assert out["passes"]


def test_clustered_anchors_are_one_layout_and_exactly_match_a3_interval():
    data = panels()
    set_hit(data["targeted"], slice(0, 2))  # six decisions, only two distinct layouts
    report = r.aggregate(data)
    delta = report["comparisons"]["ordinary"]["metrics"]["exact"]["returned"]
    assert delta["by_seed_pp"] == [.2]*3
    d = data["targeted"]["exact"][..., 4].astype(np.int8)
    assert delta["paired_ci95_pp"] == paired.bootstrap(d)
    assert delta["paired_ci95_pp"][0] == 0 and not report["passes"]


def test_positive_pooled_bound_and_better_coverage_do_not_override_tied_anchor():
    data = panels()
    set_hit(data["targeted"], slice(0, 100), anchors=slice(0, 2))
    set_hit(data["targeted"], slice(0, 100), slot=7, anchors=2)
    result = r.aggregate(data)
    stats = result["comparisons"]["base"]["metrics"]["exact"]
    assert stats["returned"]["paired_ci95_pp"][0] > 0
    assert stats["returned"]["by_seed_pp"] == [10.,10.,0.]
    assert stats["available"]["by_seed_pp"] == [10.]*3
    assert not result["passes"]


@pytest.mark.parametrize("rival", r.COMPARATORS)
def test_all_comparators_must_pass_on_exact_returns(rival):
    data = panels()
    set_hit(data["targeted"], slice(0, 40))
    set_hit(data[rival], slice(0, 40))
    set_hit(data["targeted"], slice(40, 100), metric="strict")
    result = r.aggregate(data)
    assert not result["passes"]
    assert [name for name,c in result["comparisons"].items() if not c["passes"]] == [rival]


def test_empty_conditionals_and_all_ties_are_reported_without_nan():
    data = panels()
    for row in data.values():
        set_hit(row, slice(None), slot=0)
        row["choice"].fill(0)
    report = r.aggregate(data)
    json.dumps(report, allow_nan=False)
    cond = report["policies"]["base"]["strict"]["conditional_available"]
    assert cond["percent"] is None and cond["by_seed"] == [None]*3 and not cond["n"]
    assert report["timing"] is None and not report["passes"]


@pytest.mark.parametrize("mistake", ["off_policy", "protected", "nesting", "shortest", "wrong_type",
                                     "truncated", "negative", "large", "float_choice", "masked"])
def test_invalid_panels(mistake):
    f = panels()
    row = f["shuffled"]
    if mistake == "off_policy":
        f.pop("ordinary")
    elif mistake == "protected":
        set_hit(row, 10, slot=3)
    elif mistake == "nesting":
        row["exact"][0,0,4] = True
    elif mistake == "shortest":
        row["strict"][0,0,4] = True
    elif mistake == "wrong_type":
        row["exact"] = row["exact"].astype(np.uint8)
    elif mistake == "truncated":
        row["exact"] = row["exact"][:,:999]
    elif mistake == "negative":
        row["choice"] = row["choice"].astype(np.int64)-5
    elif mistake == "large":
        row["choice"][2,444] = 8
    elif mistake == "float_choice":
        row["choice"] = row["choice"].astype(float)
    else:
        row["choice"] = np.ma.masked_array(row["choice"], mask=False)
    with pytest.raises(ValueError):
        r.aggregate(f)


@pytest.mark.parametrize("bad", [[1,2], [1,np.nan,1], [1,-2,1], [0,2,1]])
def test_timing_validation(bad):
    f = panels()
    with pytest.raises(ValueError):
        r.aggregate(f, {k:bad for k in f})
