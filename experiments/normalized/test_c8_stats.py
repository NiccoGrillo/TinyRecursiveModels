"""Synthetic C8 outcome checks. No checkpoints, real layouts or training."""
import json

import numpy as np
import pytest

from experiments.normalized import c8_stats as c


def empty():
    return np.zeros((4,4,3,1000,4,3), dtype=bool)


def complementary(n=80, arm=3):
    x = empty()
    # A alone works on the first group, B alone on the second. Both halves
    # of each successful role work, so both orientations cover both groups.
    x[arm,0,:,:n] = True
    x[arm,3,:,n:2*n] = True
    x[arm,1:3,:,:2*n] = True
    return x


def test_complementary_coverage_and_returns_beat_both_homogeneous_roles():
    r = c.report(complementary())
    json.dumps(r, allow_nan=False)
    assert r["passes"] and r["gate"] == {"local_exact":True, "available_exact":True}
    rates = r["rates"]["split_pair"]
    assert rates["aa"]["n"] == rates["bb"]["n"] == 3000
    assert rates["mix"]["n"] == 6000
    assert rates["mix"]["correct"]["local"] == [960]*3
    assert rates["aa"]["percent"]["available"] == [8.]*3
    for key in c.PRIMARY:
        row = r["contrasts"][key]["local_exact"]
        assert row["gains"] == 480 and row["losses"] == 0
        assert row["layouts_improved"] == 80 and row["layouts_worsened"] == 0
        assert row["by_draw_pp"] == [8.]*3 and row["paired_ci95_pp"][0] > 0
    disagreement = r["disagreement"]["split_pair"]
    assert disagreement["aa_vs_bb"]["available"] == dict(
        left_only=[240]*3, right_only=[240]*3, both=[0]*3, neither=[2520]*3)
    assert disagreement["ab_vs_ba"]["local"]["both"] == [480]*3
    assert r["interactions"]["pair_effect_on_mix_vs_aa"]["local_exact"]["change_pp"] == 8.


def test_gain_over_average_alone_cannot_pass():
    x = empty()
    x[3,:3,:,:120] = True  # Both mixtures equal AA and dominate BB.
    r = c.report(x)
    assert r["contrasts"][c.PRIMARY[0]]["local_exact"]["paired_ci95_pp"] is None
    assert r["contrasts"][c.PRIMARY[1]]["local_exact"]["change_pp"] == 12.
    assert not r["passes"]


@pytest.mark.parametrize("selection_only", [True, False])
def test_gate_requires_returns_and_coverage_separately(selection_only):
    x = complementary()
    if selection_only:
        x[3,:,:,:160,3,:] = True  # Homogeneous roles also had the answer.
    else:
        x[3,1:3,:,:,0,0] = False  # Both mixtures return strict alternatives.
    result = c.report(x)
    assert not result["passes"]
    assert result["gate"]["local_exact"] == selection_only
    assert result["gate"]["available_exact"] != selection_only
    if not selection_only:
        r = result["rates"]["split_pair"]["mix"]
        assert r["reader_misses"] == [960,0,0]
        assert r["reader_regret_pp"] == [16.,0.,0.]
        assert result["contrasts"][c.PRIMARY[0]]["local_strict"]["change_pp"] == 8.


def test_orientations_weighted_equally_and_draws_retained_in_layout():
    x = empty()
    x[3,:3,1,:120] = True
    x[3,2,1,:60] = False  # Among mixed panels only AB solves these 60.
    result = c.report(x)
    mix = result["rates"]["split_pair"]["mix"]
    assert mix["correct"]["local"] == [180]*3
    assert mix["percent"]["local"] == [3.]*3
    assert result["contrasts"][c.PRIMARY[1]]["local_exact"]["by_draw_pp"] == [0.,9.,0.]
    assert result["contrasts"][c.PRIMARY[0]]["local_exact"]["losses"] == 60
    assert result["disagreement"]["split_pair"]["ab_vs_ba"]["local"]["left_only"] == [60]*3


def test_repeated_draws_and_both_orientations_are_not_extra_layouts():
    r = c.report(complementary(n=2))
    test = r["contrasts"][c.PRIMARY[0]]["local_exact"]
    assert test["gains"] == 12 and test["layouts_improved"] == 2
    assert test["paired_ci95_pp"][0] == 0 and not r["passes"]


def test_factorial_interaction_keeps_signed_two_and_original_denominator():
    x = empty()
    x[0,:,:,:40] = True
    x[3,:,:,:40] = True
    # +4 for split roles and -4 for tied ones on the same layouts.
    r = c.report(x)
    contrast = r["contrasts"]
    assert contrast["split_pair_mix_vs_split_mean_mix"]["local_exact"]["change_pp"] == 4.
    assert contrast["tied_pair_mix_vs_tied_mean_mix"]["local_exact"]["change_pp"] == -4.
    assert contrast["split_pair_mix_vs_tied_pair_mix"]["local_exact"]["change_pp"] == 4.
    result = r["interactions"]["split_by_pair"]["local_exact"]
    assert result["positive"] == 240 and result["net_units"] == 480
    assert result["change_pp"] == 8.
    p = np.zeros(25)
    p[12], p[24] = .96, .04
    draws = np.random.default_rng(2145307).multinomial(1000, p, size=50000)
    expected = np.quantile(draws[:,24]*.2, [.025,.975])
    np.testing.assert_allclose(result["paired_ci95_pp"], expected)


@pytest.mark.parametrize("failure", ["shape", "mask", "dtype", "tied", "strict", "shortest",
                                     "unavailable", "union"])
def test_invalid_arms_or_nesting_rejected(failure):
    x = empty()
    if failure == "shape":
        x = x[:,:,:2]
    elif failure == "mask":
        x = np.ma.array(x)
    elif failure == "dtype":
        x = x.astype(np.uint8)
    elif failure == "tied":
        x[1,:2,0,0] = True
    elif failure == "strict":
        x[2,:2,0,0,3,0] = True
    elif failure == "shortest":
        x[2,:2,0,0,3,1] = True
    elif failure == "unavailable":
        x[2,:2,0,0,1] = True
    elif failure == "union":
        x[2,0,0,0] = True
    with pytest.raises(ValueError):
        c.report(x)
