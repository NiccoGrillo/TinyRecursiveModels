"""Synthetic C10 matched contrasts, fixed pools and retrospective prefix audits."""
import json

import numpy as np
import pytest

from . import c10_diagnostic as d


idx = d.NAMES.index


def blank():
    f = np.zeros((len(d.NAMES),3,1000,8,3),bool)
    p = np.zeros((len(d.NAMES),3,1000,4),np.uint8)
    early = np.zeros((3,1000,2,4,3),bool)
    masks = np.ones((3,1000,2,2,4),bool)
    masks[:,:,0,:,0] = masks[:,:,0,1,1] = False
    masks[:,:,1,:,3] = masks[:,:,1,1,2] = False
    return f,p,early,masks,d.NAMES,d.READERS


def pooled(sign):
    f,p,*rest = blank()
    # Query zero always helps on 100 mazes. On 50 others, only matching
    # query number to slot works. The local reader uses fixed fixture choices.
    f[idx("repeat0"),:,:100,4:] = True
    for i,name in enumerate(d.REPEATED):
        f[idx(name),:,100:150,4+i] = True
        p[idx(name),:,:,0] = 4+i
    for i,name in enumerate(d.CYCLES):
        for j in range(4):
            q = d.REPEATED[(j+sign*i)%4]
            f[idx(name),:,:,4+j] = f[idx(q),:,:,4+j]
        p[idx(name),:,:,0] = 4+(-sign*i)%4
    return f,p,*rest


def test_cycle_assignment_uses_registered_order():
    with pytest.raises(ValueError,match="cyclic assignments"):
        d.report(*pooled(-1))


def test_fixed_pool_keeps_all_panels_per_layout():
    report = d.report(*pooled(1))
    json.dumps(report,allow_nan=False)
    pool = report["fixed_pool"]
    comp = pool["available"]
    assert comp["n"]==12000 and comp["original"]==900 and comp["current"]==1350
    assert (comp["gains"], comp["losses"], comp["net"])==(900,450,450)
    assert comp["change_pp"]==3.75 and comp["by_draw_pp"]==[3.75]*3
    assert comp["layouts_improved"]==100 and comp["layouts_worsened"]==50
    assert pool["readers"]["local"]["returned"]==comp
    assert pool["readers"]["local"]["retrieval"]["cycles_pct"]==100
    assert pool["readers"]["vote"]["returned"]["net"]==0
    prob = np.zeros(25)
    prob[[3,12,21]] = [.05,.85,.10]
    sample = np.random.default_rng(2145307).multinomial(1000,prob,size=50000)
    pp = (sample[:,21]-sample[:,3])*(9*100/12000)
    np.testing.assert_allclose(comp["paired_ci95_pp"],np.quantile(pp,[.025,.975]))
    contrast = report["contrasts"]["slots_vs_board"]
    assert contrast["available"]["gains"]==450 and contrast["available"]["losses"]==0
    assert contrast["readers"]["local"]["returned"]["net"]==450
    assert contrast["readers"]["vote"]["returned"]["net"]==0


def test_pooled_ratio_recomputed_under_resampling():
    f,p,*rest = pooled(1)
    # Lose the cyclic slot-zero selections on the second kind of maze.
    p[idx("slots"),:,100:150,0] = 0
    pool = d.report(f,p,*rest)["fixed_pool"]
    r = pool["readers"]["local"]["retrieval"]
    assert r["repeats_n"]==900 and r["cycles_n"]==1350
    assert r["repeats_pct"]==100 and r["cycles_pct"]==88.888889
    assert r["change_pp"]==-11.111111
    assert r["paired_ci95_pp"][0] < r["change_pp"] < r["paired_ci95_pp"][1] < 0


@pytest.fixture(scope="module")
def observed():
    f,p,early,masks,names,readers = blank()
    # Native first four cover case 0. Cases 1, 2 and 3 have a sole correct
    # candidate. In case 4 the treatment loses two successes on one maze.
    f[:,:,0,0] = True
    for maze,slots in enumerate(((4,),(5,),(6,),(7,),(5,6))):
        for j in slots:
            f[0,:,maze,j,1:] = True
    for maze,j in ((0,4),(1,6),(3,7),(5,6)):
        f[idx("guard"),:,maze,j,1:] = True
    f[idx("random"),:,3,7,1:] = True
    early[:,6,0,2,1:] = True
    early[:,1,1,1,1:] = True
    early[:,2,1,2,1:] = True
    return d.report(f,p,early,masks,names,readers)


def test_late_losses_and_rescues(observed):
    at7 = observed["late"]["7"]
    assert at7["late_slots"]==18 and at7["late_by_slot"]==[3,6,6,3]
    assert at7["native_early_lost_by_42"]==3
    g = at7["policies"]["guard"]
    assert g["lost"]==12 and g["lost_by_slot"]==[0,6,6,0]
    assert g["lost_but_covered"]==3 and g["panels_with_loss"]==9
    assert g["panels_rescued_by_new_success"]==3
    assert g["panels_losing_last_solution"]==6
    assert g["sole_late"]==dict(n=9,retained=3,replaced_elsewhere=3,lost=3)
    v = g["no_early_or_protected_solution"]
    assert v["n"]==2994 and v["gains"]==3 and v["losses"]==6
    assert at7["policies"]["random"]["covered_by_protected"]==3
    assert observed["contrasts"]["guard_vs_random"]["available"]["net"]==6
    assert observed["contrasts"]["guard_vs_slots"]["available"]["net"]==9


def test_21_is_new_observation_retirement_is_not_rewind(observed):
    at21 = observed["late"]["21"]
    assert at21["late_slots"]==12
    g = at21["policies"]["guard"]
    assert g["lost"]==6 and g["panels_losing_last_solution"]==3
    assert g["sole_late"]["n"]==g["sole_late"]["retained"]==3
    m = g["by_mask"]
    assert m["retired_before"]["slots"]==3000 and m["retired_before"]["lost"]==0
    assert m["retired_now"]["slots"]==3000 and m["retired_now"]["lost"]==3
    assert m["active"]["slots"]==6000 and m["active"]["lost"]==3
    assert sum(v["late_slots"] for v in m.values())==at21["late_slots"]
    assert observed["late"]["7"]["policies"]["guard"]["by_mask"]["retired_before"]["slots"]==0


def test_zero_denom_and_unchanged_control():
    r = d.report(*blank())
    json.dumps(r,allow_nan=False)
    assert r["fixed_pool"]["readers"]["local"]["retrieval"]["change_pp"] is None
    assert r["late"]["21"]["policies"]["guard"]["retention_pct"] is None
    assert r["contrasts"]["guard_vs_random"]["available"]["paired_ci95_pp"] is None


@pytest.mark.parametrize("issue",("mask_type","prefix_order","reactivate","prefix_shape",
                                  "count","untouched","pool","slot","reader","name"))
def test_inconsistent_records_fail_closed(issue):
    f,p,e,m,n,r = blank()
    if issue=="mask_type":
        m = m.astype(np.uint8)
    elif issue=="prefix_order":
        e[0,0,0,0,1] = True
    elif issue=="reactivate":
        m[0,0,0,1] = [1,0,0,1]
    elif issue=="prefix_shape":
        e = e[:,:,:1]
    elif issue=="count":
        m[0,0,1,0] = True
    elif issue=="untouched":
        f[idx("random"),0,0,7] = True
    elif issue=="pool":
        f[idx("cycle3"),0,0,7] = True
    elif issue=="slot":
        f[idx("slots"),0,0,4] = True
    elif issue=="reader":
        r = ("local","energy","vote","constant")
    elif issue=="name":
        n = (*n[:-1],"unknown")
    with pytest.raises(ValueError):
        d.report(f,p,e,m,n,r)
