import json

import numpy as np
import pytest

from .c4_analysis import REQUIRED, summarize


def blank(n=4):
    return tuple({arm: np.zeros(shape, bool) for arm in REQUIRED}
                 for shape in ((n, 2), (n, 2), (n, 2, 4)))


def test_paired_counts_transitions_and_draw_consistency():
    r, a, w = blank()
    # Gains from new availability and one better selection, plus a reversal.
    r["router"][:] = [[1, 1], [1, 0], [0, 0], [0, 0]]
    r["private"][:] = [[0, 0], [0, 1], [1, 0], [0, 0]]
    for arm in r:
        a[arm][:] = r[arm]
        w[arm][..., 0] = r[arm]
    a["private"][0, 0] = w["private"][0, 0, 1] = True
    result = summarize(r, a, w)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    pair = result["contrasts"]["private"]
    assert pair["panel_transitions"] == [[3, 0, 2], [0, 0, 1], [2, 0, 0]]
    ret = pair["returned"]
    assert (ret["gains"], ret["losses"], ret["ties"], ret["change_pp"]) == (3, 2, 3, 12.5)
    assert (ret["layout_gains"], ret["layout_losses"], ret["layout_ties"]) == (1, 1, 2)
    assert ret["layouts_offsetting"] == 1
    assert ret["layout_sign_matrix"] == [[0, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert [d["change_pp"] for d in ret["by_draw"]] == [25., 0.]
    assert not ret["positive_both_draws"]
    assert pair["available"]["net"] == pair["worker"]["net"] == 0
    assert result["methods"]["private"]["available_missed"]["hits"] == 1
    opp = result["opportunity"]["returned"]
    assert opp["layouts_differ_either_draw"] == 3 and opp["layouts_differ_both_draws"] == 2
    assert opp["router_missed_other_hit"]["hits"] == 2


def test_cancellation_and_donor_bounds():
    r, a, w = blank(3)
    for arm in r:
        a[arm][1:] = True
        w[arm][2, :, 0] = True
        r[arm][:, int(arm != "router")] = True
        if arm == "router":
            a[arm][0, 0] = w[arm][0, 0, 0] = True
        else:
            a[arm][0, 1] = w[arm][0, 1, 0] = True
    res = summarize(r, a, w)
    pair = res["contrasts"]["single"]["returned"]
    assert pair["layout_ties"] == pair["layouts_offsetting"] == 3
    assert pair["ci95_pp"] is None
    assert pair["zero_discordance_upper95_pct"] is None
    assert res["donor_status"] == dict(known_failed=1, known_solved=1, unknown=1)
    method = res["methods"]["router"]
    assert method["worker_hits_histogram"] == [3, 3, 0, 0, 0]
    assert method["other_three_fail"]["hits"] == 15
    assert method["other_seven_fail_lower"]["hits"] == 5
    assert method["other_seven_fail_upper"]["hits"] == 7


def test_no_observed_opportunity_is_not_proof_of_zero():
    ret = summarize(*blank(280))["contrasts"]["off"]["returned"]
    assert ret["ci95_pp"] is None
    assert 1.06 < ret["zero_discordance_upper95_pct"] < 1.07


def test_repeated_workers_and_draws_do_not_shrink_uncertainty():
    r, a, w = blank(32)
    for d in (r, a, w):
        d["router"][:16] = True
        d["extra"] = d["off"].copy()
    result = summarize(r, a, w, changed=None)
    pair = result["contrasts"]["extra"]
    # The 2.5% and 97.5% binomial quantiles are near discrete steps.
    # Sampling noise can move either endpoint by one of the 32 layouts.
    lo, hi = pair["returned"]["ci95_pp"]
    assert lo in (31.25, 34.375) and hi in (65.625, 68.75)
    for metric in ("worker", "returned", "available"):
        assert pair[metric]["ci95_pp"] == [lo, hi]
        assert pair[metric]["positive_both_draws"]
    assert pair["worker"]["n"] == 256 and pair["returned"]["n"] == 64
    reversed_input = [{k: d[k][::-1] for k in reversed(d)} for d in (r, a, w)]
    assert summarize(*reversed_input) == result


def test_invalid_panels():
    r, a, w = blank()
    r["router"][1, 0] = True
    with pytest.raises(ValueError, match="without availability"):
        summarize(r, a, w)
    a["router"][1, 0] = True
    with pytest.raises(ValueError, match="protected"):
        summarize(r, a, w)
    w["router"][1, 0, 1] = True
    for bad in (np.ma.array(w["router"]), w["router"].astype(int), w["router"][:, :1]):
        with pytest.raises(ValueError, match="boolean outcomes"):
            summarize(r, a, dict(w, router=bad))
    with pytest.raises(ValueError, match="layout"):
        summarize(*blank(0))
    del a["off"]
    with pytest.raises(ValueError, match="method"):
        summarize(r, a, w)
