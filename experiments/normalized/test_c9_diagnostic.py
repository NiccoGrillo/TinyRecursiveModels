"""Synthetic panels for C9 secondary ranking analysis."""
import json

import numpy as np
import pytest

from . import c9_diagnostic as diag


def panel(seeds=1, orders=1):
    prefix = (seeds, orders, 3, 1000)
    return np.zeros(prefix+(8, 3), bool), np.zeros(prefix+(3,), np.uint8)


def test_errors_and_transitions_are_decisions_on_fixed_candidates():
    flags, picks = panel()
    # Candidate 0 misses. Slots 1..3 provide increasingly strict success.
    flags[..., 1, 2] = True
    flags[..., 2, 1:] = True
    flags[..., 3, :] = True
    # In two mazes per draw the reference is unavailable. The second also
    # lacks any strict solution. Raw picks include every outcome class.
    flags[..., :2, 3, :] = False
    flags[..., 1, 2, :] = False
    picks[..., :6, 0] = [2, 1, 3, 2, 1, 0]
    picks[..., :6, 1] = [1, 0, 2, 3, 3, 3]
    picks[..., 2] = picks[..., 0]
    before, initial = flags.copy(), picks.copy()
    result = diag.report(flags, picks, "tied17", (17,))
    np.testing.assert_array_equal(before, flags)
    np.testing.assert_array_equal(initial, picks)
    json.dumps(result, allow_nan=False)
    assert result["n"] == 3000
    rates = result["rates"]
    assert rates["raw"]["correct"] == dict(exact=3, strict=9, shortest=15)
    assert rates["available"]["correct"] == dict(exact=2994, strict=2997, shortest=3000)
    assert rates["raw"]["errors"]["exact"] == dict(
        absent=6, alternative_valid=3, damaged_shortest=3, not_shortest=2985)
    assert rates["raw"]["errors"]["strict"] == dict(
        absent=3, damaged_shortest=3, not_shortest=2985)
    assert rates["raw"]["reader_misses"] == [2991, 2988, 2985]
    assert rates["raw"]["reader_regret_pp"] == [99.7,99.6,99.5]
    assert rates["aligned"] == rates["raw"]
    change = result["contrasts"]["constant_vs_raw"]
    assert change["transitions"] == [[0,3,0,0], [3,0,3,0], [3,0,0,3], [3,0,0,2982]]
    for metric, gains, losses in (("exact",9,3),("strict",6,3),("shortest",3,3)):
        assert change[metric]["gains"] == gains and change[metric]["losses"] == losses
        assert change[metric]["change_pp"] == (gains-losses)/30.
        assert result["contrasts"]["aligned_vs_raw"][metric]["paired_ci95_pp"] is None


def test_layout_bootstrap_and_within_layout_cancellation():
    flags, picks = panel(3, 2)
    flags[..., :2, 7, :] = True
    picks[..., 2] = 7
    flags[0, 0, 0, 2:32, 4, :] = True
    flags[2, 1, 1, 2:32, 4, :] = True
    picks[0, 0, 0, 2:32, 1] = 4
    picks[2, 1, 1, 2:32, 0] = 4
    picks[..., 2:32, 2] = picks[..., 2:32, 0]
    result = diag.report(flags, picks, "split_mix", (17,53,107))
    assert result["n"] == 18000 and result["orders"] == 2
    constant = result["contrasts"]["constant_vs_raw"]["strict"]
    assert constant["gains"] == constant["losses"] == 30
    assert constant["by_anchor_pp"] == [.5,0.,-.5]
    assert constant["by_draw_pp"] == [.5,-.5,0.]
    assert constant["paired_ci95_pp"] is None
    aligned = result["contrasts"]["aligned_vs_raw"]["exact"]
    assert aligned["gains"] == 36 and aligned["losses"] == 0
    assert aligned["layouts_improved"] == 2 and aligned["change_pp"] == .2
    p = np.zeros(37)
    p[18], p[36] = .998, .002
    draws = np.random.default_rng(2145307).multinomial(1000, p, size=50000)
    np.testing.assert_allclose(aligned["paired_ci95_pp"],
                               np.quantile(draws[:, 36]/10., [.025,.975]))


@pytest.mark.parametrize("bad", [
    "seed", "seed_order", "orders", "empty", "exact", "strict", "flags_type",
    "flags_mask", "missing_layout", "negative", "overflow", "float", "missing_pick", "picks_mask"])
def test_malformed_inputs(bad):
    flags, picks = panel()
    keys = (17,)
    name = "split_aa"
    if bad == "seed":
        keys = (53,)
    elif bad == "seed_order":
        flags, picks = panel(3, 2)
        keys = (107, 53, 17)
    elif bad == "orders":
        flags, picks = panel(1, 3)
    elif bad == "empty":
        name = " "
    elif bad in ("exact", "strict"):
        flags[0,0,0,0,0,int(bad=="strict")] = True
    elif bad == "flags_type":
        flags = flags.astype(np.uint8)
    elif bad == "flags_mask":
        flags = np.ma.array(flags)
    elif bad == "missing_layout":
        flags = flags[..., :-1, :, :]
    elif bad == "negative":
        picks = picks.astype(np.int8)
        picks.flat[1] = -1
    elif bad == "overflow":
        picks.flat[0] = 8
    elif bad == "float":
        picks = picks.astype(float)
    elif bad == "missing_pick":
        picks = picks[..., :2]
    else:
        picks = np.ma.array(picks)
    with pytest.raises(ValueError):
        diag.report(flags, picks, name, keys)
