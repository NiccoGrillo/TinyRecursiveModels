"""Paired C10 selection and replacement accounting on synthetic slots only."""
import json

import numpy as np
import pytest

from . import c10_stats as c


def empty():
    flags = np.zeros((2,3,1000,8,3),bool)
    picks = np.zeros((2,3,1000,2),np.uint8)
    return flags,picks,("original","change"),("local","second")


@pytest.fixture(scope="module")
def result():
    f,p,names,readers = empty()
    # Fifty copies of each disjoint case in each draw. Other mazes stay unsolved.
    a,b = f
    for i, (before,after) in enumerate((
        ((0,), (0,)),         # reader abandons a protected answer
        ((), (4,)),           # new and retrieved
        ((), (5,)),           # new and overlooked
        ((4,), ()),           # lost, previously retrieved
        ((5,), (6,)),         # sole success replaced by another slot
        ((4,), (4,)),         # sole success preserved
        ((6,), (4,)),         # common, new reader hit
        ((4,5), (5,)),        # redundant successful slot lost
        ((0,), (0,)),         # alternative vs damaged route below
        ((0,4), (0,)),        # damage despite surviving protected route
    )):
        for policy, slots in ((a,before),(b,after)):
            for slot in slots:
                policy[:,50*i:50*(i+1),slot] = True
    a[:,400:450,4,2] = True
    b[:,400:450,4,1:] = True
    b[:,450:500,4,2] = True
    p[:,:,:,0] = 4
    p[0,:,:50,0] = 0
    return c.report(f,p,names,readers)


def test_separate_strict_and_exact_from_shortest(result):
    json.dumps(result,allow_nan=False)
    row = result["rates"]["change"]
    strict = row["strict"]
    assert strict["n"]==3000 and strict["available"]==1350 and strict["available_pct"]==45
    assert strict["available_by_draw"]==[450]*3
    assert strict["first_four"]["misses"]==2550 and strict["first_four"]["rescued"]==900
    assert strict["last_four"]["per_slot"]==[600,300,150,0]
    h = strict["readers"]["local"]
    assert h["returned"]==600 and h["missed"]==750
    assert h["returned_pct"]==20 and h["retrieval_pct"]==44.444444
    assert h["first_four_miss_returned"]==450
    assert h["missed_by_type"]==dict(other_strict=0,shortest_only=150,not_shortest=600)
    assert row["exact"]["readers"]["local"]["missed_by_type"]["other_strict"]==150
    assert row["exact"]["readers"]["local"]["returned"]==450
    assert row["shortest"]["readers"]["local"]["returned"]==750


def test_replacement_does_not_equal_net_panel_change(result):
    contrast = result["contrasts"]["change_vs_original"]["strict"]
    slots, panel = contrast["slots"], contrast["available"]
    assert slots["n"]==12000 and slots["original"]==slots["current"]==1050
    assert slots["gains"]==slots["losses"]==750 and slots["lost_slots_with_surviving_answer"]==600
    assert slots["sole_last_four_success"]==dict(n=600,retained=150,replaced_elsewhere=300,lost=150)
    assert panel["gains"]==300 and panel["losses"]==150 and panel["net"]==150
    assert panel["change_pp"]==5 and panel["by_draw_pp"]==[5]*3
    assert panel["layouts_improved"]==100 and panel["layouts_worsened"]==50
    assert panel["discordant_layouts"]==150
    first = contrast["first_four"]
    assert first["n"]==2550 and first["original"]==750 and first["current"]==900
    assert first["net"]==150 and first["change_pp"]==5.882353


def test_common_availability_and_reader_transfer(result):
    r = result["contrasts"]["change_vs_original"]["strict"]["readers"]
    local = r["local"]
    assert local["returned"]["net"]==-150 and local["returned"]["change_pp"]==-5
    assert local["retrieval"]["original_pct"]==62.5
    assert local["retrieval"]["current_pct"]==44.444444
    assert local["retrieval"]["change_pp"]==-18.055556
    assert local["retrieval"]["paired_ci95_pp"][1]<0
    s = local["switches"]
    assert s["newly_available"]==300 and s["newly_available_returned"]==150
    assert s["lost_available"]==s["lost_available_returned"]==150
    assert s["common_available"]["gains"]==300 and s["common_available"]["losses"]==450
    assert s["common_available"]["n"]==1050
    assert r["second"]["return_change_vs_local"]["change_pp"]==5


def test_whole_layout_bootstrap_and_null_denominators():
    f,p,names,readers = empty()
    f[1,:,:2,4] = True
    p[1,:,:,0] = 4
    out = c.report(f,p,names,readers)
    json.dumps(out,allow_nan=False)
    compare = out["contrasts"]["change_vs_original"]["strict"]
    local = compare["readers"]["local"]
    assert out["rates"]["original"]["strict"]["readers"]["local"]["retrieval_pct"] is None
    assert local["retrieval"]["change_pp"] is None and local["retrieval"]["paired_ci95_pp"] is None
    assert local["switches"]["common_available"]["change_pp"] is None
    assert local["returned"]["gains"]==6 and local["returned"]["layouts_improved"]==2
    probs = np.zeros(7)
    probs[[3,6]] = [.998,.002]
    sampled = np.random.default_rng(c.RNG).multinomial(1000,probs,size=50000)
    np.testing.assert_allclose(local["returned"]["paired_ci95_pp"],
                               np.quantile(sampled[:,6]/10.,[.025,.975]))
    assert local["returned"]["paired_ci95_pp"][0]==0


def test_ratio_resampling_recomputes_changing_denominators():
    # 500 mazes offer both methods a hit. For the other 500, only the new
    # method offers a valid grid and only on draw one. The reader misses it.
    f,p,names,readers = empty()
    f[:,:,:500,0] = True
    f[1,0,500:,4] = True
    out = c.report(f,p,names,readers)
    row = out["contrasts"]["change_vs_original"]["strict"]["readers"]["local"]["retrieval"]
    assert row["change_pp"]==-25 and row["by_draw_pp"]==[-50,0,0]
    n = np.random.default_rng(c.RNG).multinomial(1000,[.5,.5],size=10000)[:,0]
    pp = -100*n/(n+(1000-n)*3)
    np.testing.assert_allclose(row["paired_ci95_pp"],np.quantile(pp,[.025,.975]),atol=1e-6)


def test_no_protected_misses_or_changes():
    f,p,names,readers = empty()
    f[:,:,:,0] = True
    d = c.report(f,p,names,readers)
    assert d["rates"]["change"]["strict"]["first_four"]["rescue_pct"] is None
    q = d["contrasts"]["change_vs_original"]["strict"]
    assert q["first_four"]["paired_ci95_pp"] is None and q["first_four"]["n"]==0
    assert q["readers"]["local"]["retrieval"]["paired_ci95_pp"] is None
    assert q["slots"]["retained_pct"] is None
    assert q["available"]["paired_ci95_pp"] is None


@pytest.mark.parametrize("kind", ["names","readers","duplicate","float","bad_index","int","mask",
                                  "fewer","changed","not_nested","transposed"])
def test_invalid_inputs(kind):
    f,p,names,readers = empty()
    if kind=="names":
        names = ("wrong","alternative")
    elif kind=="readers":
        readers = ("local","")
    elif kind=="duplicate":
        readers = ("local","local")
    elif kind=="float":
        f = f.astype(float)
    elif kind=="bad_index":
        p[0,0,0,0] = 8
    elif kind=="int":
        p = p.astype(np.int8)
    elif kind=="mask":
        f = np.ma.array(f)
    elif kind=="fewer":
        p = p[:,:2]
    elif kind=="changed":
        f[1,0,0,2] = True
    elif kind=="not_nested":
        f[1,0,0,4,0] = True
    elif kind=="transposed":
        f = f.swapaxes(1,2)
    with pytest.raises(ValueError):
        c.report(f,p,names,readers)
