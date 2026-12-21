"""Public-free checks of the offline matched-grid diagnostic."""
import json

import numpy as np
import pytest

from . import oracle


def synthetic():
    # One row solved uniquely by each H index, each ordinary 10 and 11,
    # and one by an unused round (13). Predictions are wrong on just one cell.
    y = np.full((11,81), 3, np.uint8)
    h = np.repeat(y[:,None],6,1)
    v = np.repeat(y[:,None],26,1)
    h[:,:,0] = 4
    v[:,:,0] = 4
    for i in range(6):
        h[i,i] = y[i]
    v[:,8], v[:,21] = h[:,0], h[:,3]
    for row,column in enumerate((9,22,10,23,25),start=6):
        v[row,column] = y[row]
    chosen = h[:,0].copy()
    chosen[1] = h[1,1]
    return h,v,chosen,y


def test_both_ranks_and_views_are_matched():
    results = oracle.outcomes(*synthetic())
    solved = {k:set(np.flatnonzero(mask)) for k,mask in results.items()}
    assert solved["hybrid"] == {0,1}
    assert solved["hybrid_available"] == set(range(6))
    assert solved["rank1_only"] == {1,4}
    assert solved["rank2_only"] == {2,5}
    assert solved["parents_only"] == {0,3}
    assert solved["replace_rank2"] == {0,1,3,4,8,9}
    assert solved["replace_rank1"] == {0,2,3,5,8,9}
    assert solved["relaxed_replace_both"] == {0,3,6,7,8,9}
    for rank in (1,2):
        name = f"replace_rank{rank}"
        assert solved["relaxed_"+name] == solved[name] | {6,7}
    assert not any(10 in values for values in solved.values())


def test_require_intact_selection_and_both_parents():
    h,v,chosen,y = synthetic()
    chosen[1,5] = 9
    with pytest.raises(ValueError,match="outside hybrid"):
        oracle.outcomes(h,v,chosen,y)
    for column in (8,21):
        h,v,chosen,y = synthetic()
        v[0,column,1] = 7
        with pytest.raises(ValueError,match="parents"):
            oracle.outcomes(h,v,chosen,y)


def test_paired_difference_and_resampling():
    n = 64*4
    strata = np.repeat([0,1], n//2)
    hybrid = np.zeros((3,n), bool)
    hybrid[0,:n//2] = True
    alternative = np.zeros_like(hybrid)
    alternative[1:,n//2:] = True
    masks = dict(hybrid=hybrid, replace_rank1=alternative)
    out = oracle.summarize(masks,strata,True)
    pair = out["replace_rank1"]["hybrid_minus_oracle"]
    assert out["replace_rank1"]["candidates"] == 6
    assert pair["by_draw_pp"] == [50,-50,-50]
    assert pair["by_stratum_pp"] == pytest.approx([100/3,-200/3])
    assert pair["delta_pp"] == pytest.approx(-100/6)
    assert pair["gains"] == n//2 and pair["losses"] == n
    assert pair["clusters"] == 4 and pair["trials"] == 3*n
    assert pair["ci95_pp"] == [None,None]  # no variation within either stratum
    assert pair["ci_adjusted_pp"] is None and "status" not in pair
    json.dumps(out,allow_nan=False)
    mixed = np.arange(n)%2
    with pytest.raises(ValueError,match="mixed fresh"):
        oracle.summarize(masks,mixed,True)
    public = oracle.summarize(masks,mixed,False)
    pair = public["replace_rank1"]["hybrid_minus_oracle"]
    assert pair["clusters"] == 4
    assert pair["ci95_pp"][0] < pair["delta_pp"] < pair["ci95_pp"][1]
    assert pair["by_stratum_pp"] == pytest.approx([-100/6]*2)


def test_changed_previously_published_evidence_rejected(monkeypatch,tmp_path):
    monkeypatch.setattr(oracle.analyze,"OUT",tmp_path)
    monkeypatch.setattr(oracle.analyze,"sudoku",lambda *_:dict(n=4))
    (tmp_path/"fresh.json").write_text('{"n":5}')
    with pytest.raises(ValueError,match="published"):
        oracle.verified_masks("fresh",tmp_path,tmp_path)
