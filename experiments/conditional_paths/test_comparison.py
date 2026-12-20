"""Synthetic public arrays only. No weights, maze layouts or model calls."""
import json

import numpy as np
import pytest

from .comparison import METHODS, comparison, _conditional, _pools, _check, _first_gate
from ..prefix_memory.metrics import paired


def blank(k, n):
    m = 6 if k == 8 else 3
    shape = (2, m, 4, n, k)
    decisions = (*shape[:-1], k//2)
    a = {name: np.zeros(shape, bool) for name in ("strict", "shortest", "exact")}
    a.update(first=np.broadcast_to(np.arange(k, dtype=np.int16), shape).copy(),
             energy=np.broadcast_to(np.arange(k, dtype=np.float32), shape).copy(),
             take=np.zeros(decisions, bool), changed=np.zeros(decisions, bool),
             logit=np.full(decisions, -1., np.float32))
    a["take"][:, 3:5] = True
    return a


def set_act(a, seed, method, segment, layout, b):
    a["take"][seed, method, segment, layout, b] = True
    a["logit"][seed, method, segment, layout, b] = 1.


def fixture():
    a, w = blank(8, 7), blank(32, 3)
    all_fits = slice(None)
    # Layout 0. Only peer fixes a complete miss, using a first-segment edit.
    set_act(a, all_fits, 1, 0, 0, 0)
    for method, time in [(1, slice(None)), (3, 0)]:
        a["strict"][:, method, time, 0, 1] = True
        a["energy"][:, method, time, 0, 1] = -1
        a["changed"][:, method, time, 0, 0] = True
    # Layout 1. A remains correct. An unchanged grid with lower energy now wins.
    a["strict"][:, :, :, 1, 0] = True
    set_act(a, all_fits, 1, 3, 1, 1)
    a["energy"][:, 1, 3, 1, 3] = -1
    # Layout 2. Peer removes the only valid B. Two different B workers acted.
    a["strict"][:, :, :, 2, 5] = True
    a["energy"][:, :, :, 2, 5] = -1
    set_act(a, all_fits, 1, 1, 2, 0)
    set_act(a, all_fits, 1, 3, 2, 2)
    a["strict"][:, 1, 3, 2, 5] = False
    a["changed"][:, 1, 3, 2, 2] = True
    # Layout 3. A temporal win confined to the first fit.
    set_act(a, 0, 2, 3, 3, 3)
    a["strict"][0, 2, 3, 3, 7] = True
    a["energy"][0, 2, 3, 3, 7] = -1
    a["changed"][0, 2, 3, 3, 3] = True
    # Layout 4. A tie goes to A0. The official scorer accepts B0 but strict does not.
    a["energy"][:, :, :, 4, 1] = 0.
    a["strict"][:, :, :, 4, 0] = True
    a["exact"][:, :, :, 4, 0] = True
    # At the first read, peer declines a harmful and a useful forced edit.
    a["strict"][:, :, 0, 5, 1] = True
    a["strict"][:, 3, 0, 5, 1] = False
    a["strict"][:, 3, 0, 6, 1] = True
    a["changed"][:, 3, 0, 5:7, 0] = True
    a["shortest"][:] = a["strict"]
    a["shortest"][:, :, :, 4, 1] = True
    # New draw. Widening from 8 to 16 gains a candidate, then loses selection.
    w["strict"][:, :, :, 0, 12] = True
    w["energy"][:, :, :, 0, 12] = -1
    w["energy"][:, :, :, 0, 23] = -2
    w["shortest"][:] = w["strict"]
    return a,w


@pytest.fixture(scope="module")
def result():
    return comparison(*fixture())


def test_locked_primary_seed_order_interleaving_and_ties(result):
    p = result["primary"]
    assert p["gains"] == [1, 1] and p["losses"] == [3, 2]
    assert p["change_pp"] == pytest.approx(-150/7)
    assert p["by_fit_pp"] == pytest.approx([-200/7, -100/7])
    assert not p["positive_lower_and_both_seeds"] and not p["vs_never_positive_point"]
    assert p["puzzles"] == 7 and p["fits"] == 2
    main = result["main"]
    assert main["strict"]["methods"]["peer"]["selected"] == [2, 2]
    assert main["strict"]["methods"]["peer"]["available"] == [3, 3]
    assert main["exact"]["methods"]["peer"]["selected"] == [1, 1]
    assert main["strict"]["comparisons"]["peer-peer_all"]["selected"]["gains"] == [1, 1]
    assert main["strict"]["comparisons"]["peer-cross"]["selected"]["losses"] == [2, 2]
    pools = _pools(fixture()[0], METHODS, 8)
    assert (pools["peer"].winner[:, 4] == 0).all()
    assert (pools["temporal"].winner[:, 2] == 5).all()
    json.dumps(result, allow_nan=False)


def test_diagnostics_separate_presence_from_selection(result):
    p = result["strict_partitions"]["peer-never"]
    assert p["wins_rival_empty"] == [1, 1]
    assert p["losses_own_empty"] == [1, 1]
    assert p["losses_both_available"] == [1, 1]
    s = result["subsets"]
    assert s["anchor_miss"]["eligible"] == [5, 5]
    assert s["never_selected_miss"]["eligible"] == [4, 4]
    assert s["never_available_miss"]["methods"]["peer"]["selected_pct"] == 25
    d = result["decisions"]["peer"]
    assert d["gains_without_changed_grid"] == [0, 0]
    assert d["losses_without_changed_grid"] == [1, 1]
    assert d["harmed_selected_hit_pct"] == pytest.approx(200/3)
    assert d["repaired_selected_miss_pct"] == 25
    assert d["beats_both_fixed"] == [1, 1]
    assert d["lane_harmed_hit_pct"] == 100
    assert d["lane_repaired_miss_pct"] == pytest.approx(100/27)
    assert result["depth_strict"]["peer"]["available_early_but_lost"] == [2, 2]


def test_gate_history_is_not_final_action(result):
    d = result["decisions"]["peer"]
    assert d["segments"]["168"]["takes"] == [2, 2]
    assert d["ever_edited_lanes"] == [4, 4]
    assert d["ever_edited_layouts"] == [3, 3]
    assert d["histories"]["both"]["lanes"] == [0, 0]
    assert d["histories"]["both"]["layouts"] == [1, 1]
    assert d["histories"]["early_only"]["gains"] == [1, 1]
    g = result["first_gate"]["peer"]
    assert g["forced_repairs"] == [2, 2] and g["forced_damage"] == [1, 1]
    assert g["pct_repairs_taken"] == 50 and g["pct_damage_taken"] == 0
    assert result["first_gate"]["temporal"]["pct_repairs_taken"] is None
    wit = result["witnesses_strict"]
    assert wit["peer_displaces_valid_choice"]["first"]["layout"] == 1
    w = wit["peer_repairs_empty_against_both"]["first"]
    assert w["seed"] == 17 and w["layout"] == 0
    assert w["methods"]["peer"]["b_edits"] == [[0], [], [], []]
    assert wit["temporal_repairs_empty_against_both"]["first_both_fits"] is None


def test_first_gate_combination_can_beat_both_fixed_actions():
    a = blank(8, 1)
    # B0 repairs a miss, but intervening on B1 as well would displace it.
    for i in (1, 3):
        a["strict"][:, i, 0, 0, 1] = True
        a["energy"][:, i, 0, 0, 1] = -1
    a["energy"][:, 3, 0, 0, 3] = -2
    set_act(a, slice(None), 1, 0, 0, 0)
    r = _first_gate(a, "peer")
    assert r["switchable"] == r["potential_rescues"] == [1, 1]
    assert r["potential_displacements"] == [0, 0]
    assert r["selected_vs_forced"]["gains"] == r["selected_vs_never"]["gains"] == [1, 1]
    a["energy"][0, 1, 0, 0, 1] = -1.02
    with pytest.raises(ValueError, match="first-segment gate"):
        _first_gate(a, "peer")


def test_widths_and_work_are_within_draw(result):
    main, wide = (result["width_strict"][k] for k in ("main", "wide"))
    assert set(main) == {"2", "4", "8"}
    assert wide["8"]["methods"]["peer"]["selected"] == [0, 0]
    assert wide["16"]["methods"]["peer"]["added"] == [1, 1]
    assert wide["32"]["methods"]["peer"]["displaced"] == [1, 1]
    assert wide["32"]["methods"]["peer"]["available"] == [1, 1]
    assert wide["32"]["peer_minus_temporal"]["selected"]["puzzles"] == 3
    assert wide["32"]["peer_minus_temporal_doubling"]["selected"]["low_pp"] is None
    work = result["matched_descents_strict"]
    assert set(work["main"]["336"]) == {"2x168", "4x84", "8x42"}
    assert set(work["wide"]["1344"]) == {"8x168", "16x84", "32x42"}
    assert work["wide"]["1344"]["16x84"]["vs_narrowest_same_method"]["peer"]["gains"] == [1, 1]


def test_conditional_pairing_and_denominators():
    # One layout contributes twice, the rest once. Eligible rows are not IID.
    a = np.array([[1, 0, 1, 1], [1, 0, 1, 0]], bool)
    b = ~a
    all_rows = np.ones_like(a)
    for key in ("low_pp", "high_pp", "change_pp"):
        assert _conditional(a,b,all_rows)[key] == pytest.approx(paired(a,b)[key])
    mask = np.array([[1, 1, 1, 1], [1, 0, 0, 0]], bool)
    d = _conditional(a,b,mask)
    assert d["change_pp"] == 60 and d["by_fit_pp"] == [50, 100]
    assert d["gains"] == [3, 1] and d["losses"] == [1, 0]
    zero = _conditional(a,b,~all_rows)
    assert zero["change_pp"] is zero["low_pp"] is zero["high_pp"] is None
    # Opposite outcomes in each fit of every layout cancel exactly.
    cancel = np.array([[True]*50, [False]*50])
    assert _conditional(cancel, ~cancel, np.ones_like(cancel))["high_pp"] is None


def test_no_events_and_positive_primary():
    main, wide = blank(8, 30), blank(32, 5)
    main["strict"][:, 1, -1, :25, 1] = True
    main["shortest"][:] = main["strict"]
    main["energy"][:, 1, -1, :25, 1] = -1
    main["take"][:, 1, -1, :25, 0] = True
    main["logit"][:, 1, -1, :25, 0] = 1.
    main["changed"][:, 1, -1, :25, 0] = True
    main["strength"] = np.full_like(main["logit"], .2)
    r = comparison(main, wide)
    assert r["primary"]["positive_lower_and_both_seeds"] and r["primary"]["vs_never_positive_point"]
    assert r["subsets"]["anchor_hit"]["eligible"] == [0, 0]
    assert r["decisions"]["peer"]["harmed_selected_hit_pct"] is None
    assert r["decisions"]["peer"]["segments"]["168"]["mean_applied_strength"] == pytest.approx([.2*25/120]*2)
    assert r["witnesses_strict"]["peer_displaces_valid_choice"]["first"] is None
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("key", ["energy", "strict", "logit", "take", "first"])
def test_axis_and_anchor_checks(key):
    a, _ = fixture()
    if key in ("energy", "strict"):
        a[key][1, 1, 0, 2, 0] = 1
        reason = "protected"
    else:
        a[key] = a[key][..., :-1]
        reason = "axes"
    with pytest.raises(ValueError, match=reason):
        _check(a, METHODS, 8)
