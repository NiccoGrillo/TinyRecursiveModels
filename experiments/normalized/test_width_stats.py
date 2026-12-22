"""Synthetic tests for the 1,000-layout width experiment. No model or dataset."""
import json

import numpy as np
import pytest

from experiments.normalized import width_stats as w


def empty():
    return {p: np.zeros((6 if p.startswith("mix_") else 3, 3, 1000, 4, 3), dtype=bool)
            for p in w.POLICIES}


def hit(a, layout, *, fit=slice(None), draw=slice(None), metric=0, selector=0):
    a[fit, draw, layout, selector, metric:] = True
    a[fit, draw, layout, 3, metric:] = True


def complete(data):
    # Propagate coverage of common starts, independently of selection.
    for wide, narrow in w.WIDER:
        data[wide][..., 3, :] |= data[narrow][..., 3, :]
        mix = "mix_"+wide
        if mix in data:
            data[mix][..., 3, :] |= data[narrow][..., 3, :].repeat(2, axis=0)
    for saved, early, later in (
        ("save_w8d42", "w8d21", "w8d42"), ("save_w4d84", "w4d42", "w4d84"),
        ("save_w8d84", "w8d42", "w8d84"), ("save_w16d84", "w16d42", "w16d84")
    ):
        data[saved][..., 3, :] |= data[early][..., 3, :] | data[later][..., 3, :]
    return data


def test_primary_rescues_losses_reader_misses_and_clock_union():
    data = empty()
    hit(data["w8d21"], slice(100))
    hit(data["w16d21"], slice(95))
    hit(data["w16d21"], slice(100,150))
    hit(data["w16d21"], slice(190,200))
    hit(data["w16d21"], 170, metric=1)
    hit(data["w16d21"], slice(200,205), metric=2)
    hit(data["w8d42"], slice(80))
    hit(data["w8d42"], slice(150,200))
    hit(data["save_w4d84"], 17)  # possible sole success at unrecorded w4d21
    result = w.report(complete(data))
    assert result["passes"]
    assert result["primary"] == "w16d21_vs_w8d42" and result["endpoint"] == "local_exact"
    ctr = result["contrasts"][w.PRIMARY]
    assert ctr["n"] == 9000
    exact = ctr["local_exact"]
    assert exact["gains"] == 65*9 and exact["losses"] == 40*9
    assert exact["by_anchor_pp"] == exact["by_draw_pp"] == [2.5]*3
    assert exact["paired_ci95_pp"][0] > 0
    assert ctr["local_strict"]["change_pp"] == 2.6
    assert ctr["local_shortest"]["change_pp"] == 3.1
    assert ctr["available_exact"]["change_pp"] == 3.
    m = result["mechanism"]
    assert m["exact"] == dict(n=9000, missed_at_21=900*9, extra_only=50*9,
                              continuation_only=40*9, both=10*9, neither=800*9,
                              lost_by_continuing=20*9)
    assert m["returned_deep_rows_wide_columns"] == [[805*9,0,65*9],[0,0,0],[39*9,9,90*9]]
    rates = result["rates"]
    assert rates["w16d21"]["reader_misses"] == [45]*3
    assert rates["w16d21"]["reader_regret_pp"] == [.5]*3
    assert rates["w16d21"]["percent"]["local"] == [15.5,15.6,16.1]
    assert rates["save_w8d42"]["correct"]["available"][0] == 150*9
    assert rates["save_w4d84"]["correct"]["available"][0] == 9
    assert len(json.dumps(result, indent=2, allow_nan=False)) < 70000


def test_whole_layout_bootstrap_does_not_inflate_evidence_from_copies():
    data = empty()
    hit(data["w16d21"], slice(2))
    report = w.report(complete(data))
    # Two distinct successes, despite all 18 changes having the same sign.
    primary = report["contrasts"][w.PRIMARY]["local_exact"]
    assert primary["gains"] == 18 and primary["change_pp"] == .2
    assert primary["paired_ci95_pp"][0] == 0 and not report["passes"]
    # Independent reference, with bins for the 19 possible signed sums.
    probs = np.zeros(19)
    probs[[9,18]] = [.998,.002]
    counts = np.random.default_rng(2145307).multinomial(1000, probs, size=50000)
    np.testing.assert_allclose(primary["paired_ci95_pp"],
                               np.quantile(counts[:,18]/10., [.025,.975]))


def test_tied_anchor_blocks_a_pooled_positive_interval_and_one_draw_is_not_three():
    data = empty()
    hit(data["w16d21"], slice(150), fit=0)
    hit(data["w16d21"], slice(90), fit=1, draw=2)
    hit(data["w16d21"], slice(150), fit=2, selector=3)
    result = w.report(complete(data))
    primary = result["contrasts"][w.PRIMARY]["local_exact"]
    assert primary["paired_ci95_pp"][0] > 0 and not result["passes"]
    assert primary["by_anchor_pp"] == [15.,3.,0.]
    assert primary["by_draw_pp"] == [5.,5.,8.]
    assert primary["change_pp"] == 6.


def test_mixed_pairs_preserve_anchor_order_and_repeat_only_in_paired_contrast():
    data = empty()
    for i, size in enumerate((100, 120, 140)):
        hit(data["w8d42"], slice(size), fit=i)
    for i, size in enumerate((110, 120, 130, 140, 150, 160)):
        hit(data["mix_w8d42"], slice(size), fit=i)
    result = w.report(complete(data))
    assert result["ordered_pairs"] == [[17,53],[17,107],[53,107],[53,17],[107,17],[107,53]]
    assert result["rates"]["w8d42"]["n"] == 9000
    assert result["rates"]["mix_w8d42"]["n"] == 18000
    paired = result["contrasts"]["mix_w8d42_vs_w8d42"]
    assert paired["n"] == 18000
    exact = paired["local_exact"]
    assert exact["gains"] == 270 and exact["losses"] == 0
    assert exact["change_pp"] == 1.5 and exact["by_anchor_pp"] == [1.5]*3


def test_prespecified_contrasts_and_degenerate_results():
    result = w.report(empty())
    assert len(result["rates"]) == 23 and len(result["contrasts"]) == len(w.PAIRS)
    assert set(result["contrasts"]) >= {
        "w16d21_vs_save_w4d84", "save_w4d84_vs_w4d84", "w16d21_vs_save_w8d42",
        "w16d42_vs_save_w8d84", "w32d42_vs_save_w16d84", "w32d42_vs_w8d168",
        "w8d42_vs_w4d42", "w16d21_vs_w8d21", "w8d42_vs_w8d21",
        *(m+"_vs_"+m.removeprefix("mix_") for m in w.MIXED)}
    assert not result["passes"]
    assert result["contrasts"][w.PRIMARY]["local_exact"]["paired_ci95_pp"] is None


@pytest.mark.parametrize("bad", [
    "missing", "unknown", "masked", "dtype", "shape", "repeats", "paired", "strict",
    "shortest", "unavailable", "narrow", "mixed", "archive", "omitted", "impossible"
])
def test_bad_keys_panels_and_prefixes_fail_closed(bad):
    d = empty()
    if bad == "missing":
        d.pop("save_w4d84")
    elif bad == "unknown":
        d["extra"] = d["w4d42"]
    elif bad == "masked":
        d["w4d42"] = np.ma.masked_array(d["w4d42"], mask=False)
    elif bad == "dtype":
        d["w4d42"] = d["w4d42"].astype(np.uint8)
    elif bad == "shape":
        d["w16d21"] = d["w16d21"][:, :, :-1]
    elif bad == "repeats":
        d["w16d21"] = d["w16d21"][:, :2]
    elif bad == "paired":
        d["mix_w8d42"] = d["w8d42"]
    elif bad == "strict":
        d["w4d42"][0,0,0,3,0] = True
    elif bad == "shortest":
        d["w4d42"][0,0,0,3,1] = True
    elif bad == "unavailable":
        d["w4d42"][0,0,0,1,:] = True
    elif bad == "narrow":
        hit(d["w8d21"], 5)
    elif bad == "mixed":
        hit(d["w8d21"], 5)
        complete(d)
        d["mix_w16d21"][1,0,5,3,:] = False
    elif bad == "archive":
        hit(d["save_w8d42"], 0)
    elif bad == "omitted":
        hit(d["w4d84"], 2)
        complete(d)
        d["save_w4d84"].fill(False)
    elif bad == "impossible":
        hit(d["save_w4d84"], 999)
    with pytest.raises(ValueError):
        w.report(d)
