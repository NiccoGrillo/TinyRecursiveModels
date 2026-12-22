"""Synthetic, fully paired C9 tests. No training data or held-out grids."""
import json

import numpy as np
import pytest

from experiments.normalized import c9_stats as c


def panels(n=60):
    shape = (3, 1000, 4, 3)
    split = np.zeros((3, 4, *shape), bool)
    # Each role covers a disjoint set with both halves. AB and BA cover both.
    split[:, 0, :, :n] = True
    split[:, 3, :, n:2*n] = True
    split[:, 1:3, :, :2*n] = True
    return (split, np.zeros((3, *shape), bool), np.zeros(shape, bool),
            np.zeros((3, 2, *shape), bool))


def test_three_independent_controls_and_joint_gate():
    result = c.report(*panels())
    json.dumps(result, allow_nan=False)
    assert result["passes"] and result["system_passes"]
    assert result["primary"] == ["mix_vs_aa", "mix_vs_bb", "mix_vs_original"]
    rates = result["rates"]
    assert rates["mix"]["correct"]["available"] == [2160]*3
    assert rates["mix"]["n"] == rates["ensemble"]["n"] == 18000
    assert rates["aa"]["n"] == rates["ab"]["n"] == rates["original"]["n"] == 9000
    assert rates["tied"]["n"] == 3000
    assert result["by_seed"]["107"]["mix"]["n"] == 6000
    assert "tied" not in result["by_seed"]["53"]
    for key in ("mix_vs_aa", "mix_vs_bb"):
        row = result["contrasts"][key]["available_exact"]
        assert row["gains"] == 1080 and row["losses"] == 0
        assert row["layouts_improved"] == 60 and row["layouts_worsened"] == 0
        assert row["by_anchor_pp"] == row["by_draw_pp"] == [6.]*3
        assert row["paired_ci95_pp"][0] > 0


@pytest.mark.parametrize("target", ["aa", "bb", "original"])
def test_each_anchor_must_beat_each_reference(target):
    split, original, tied, ensemble = panels()
    control = dict(aa=split[:, 0], bb=split[:, 3], original=original)[target]
    control[1, :, :120] = True
    result = c.report(split, original, tied, ensemble)
    row = result["contrasts"]["mix_vs_"+target]["available_exact"]
    assert row["paired_ci95_pp"][0] > 0 and row["by_anchor_pp"][1] == 0
    assert not result["passes"] and not result["system_passes"]


@pytest.mark.parametrize("generation", [False, True])
def test_generation_and_selection_differ(generation):
    split, original, tied, ensemble = panels()
    if generation:
        split[:, 1:3, :, :, 0, 0] = False  # Reader chooses another valid path.
    else:
        split[:, :, :, :120, 3] = True  # Both homogeneous roles also found it.
    result = c.report(split, original, tied, ensemble)
    assert result["gate"] == dict(available_exact=generation, local_exact=not generation)
    assert result["passes"] == generation and not result["system_passes"]
    if generation:
        assert result["rates"]["mix"]["reader_misses"] == [2160, 0, 0]
        assert result["contrasts"]["mix_vs_aa"]["local_strict"]["change_pp"] == 6.
    else:
        assert result["contrasts"]["mix_vs_bb"]["available_exact"]["paired_ci95_pp"] is None


def test_bootstrap_retains_all_eighteen_observations_per_layout():
    result = c.report(*panels(n=2))
    row = result["contrasts"]["mix_vs_aa"]["available_exact"]
    p = np.zeros(37)
    p[18], p[36] = .998, .002
    draws = np.random.default_rng(2145307).multinomial(1000, p, size=50000)
    np.testing.assert_allclose(row["paired_ci95_pp"], np.quantile(draws[:, 36]/10., [.025,.975]))
    assert row["gains"] == 36 and row["paired_ci95_pp"][0] == 0
    assert not result["passes"]


def test_orientation_and_donor_order_and_tied_single_seed():
    split, original, tied, ensemble = panels(0)
    split[2, :2, 1, :90] = True  # AA and AB only.
    ensemble[2, 1, 1, :90] = True  # Previous donor, paired with BA.
    original[0, 0, :30] = True
    original[2, :, :100] = True
    tied[1, :30] = True
    result = c.report(split, original, tied, ensemble)
    assert result["ordered_pairs"] == [[17,53], [17,107], [53,107], [53,17], [107,17], [107,53]]
    contrast = result["contrasts"]
    mix = contrast["mix_vs_aa"]["vote_shortest"]
    assert mix["by_draw_pp"] == [0., -1.5, 0.] and mix["by_anchor_pp"] == [0., 0., -1.5]
    assert mix["losses"] == 90 and mix["change_pp"] == -.5
    donor = contrast["mix_vs_ensemble"]["local_exact"]
    assert donor["gains"] == donor["losses"] == 90
    assert donor["paired_ci95_pp"] is None  # Equal within every maze.
    assert contrast["tied_vs_original17"]["n"] == 3000
    tied_row = contrast["tied_vs_original17"]["energy_strict"]
    assert tied_row["losses"] == 30 and tied_row["gains"] == 30
    assert tied_row["by_anchor_pp"] == [0.] and tied_row["by_draw_pp"] == [-3., 3., 0.]


@pytest.mark.parametrize("bad", ["shape", "mask", "dtype", "union", "exact", "strict", "absent"])
def test_invalid_panels(bad):
    split, original, tied, ensemble = panels(0)
    if bad == "shape":
        split = split[:, :3]
    elif bad == "mask":
        ensemble = np.ma.array(ensemble)
    elif bad == "dtype":
        original = original.astype(np.uint8)
    elif bad == "union":
        split[1, 2, 2, 19] = True
    elif bad == "exact":
        tied[1, 0, -1, 0] = True
    elif bad == "strict":
        original[1, 1, 0, -1, 1] = True
    elif bad == "absent":
        ensemble[1, 1, 1, 0, 1] = True
    with pytest.raises(ValueError):
        c.report(split, original, tied, ensemble)
