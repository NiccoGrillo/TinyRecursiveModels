"""Synthetic A3 outcomes only. No inference, checkpoints, data or model imports."""
import json

import numpy as np
import pytest

from . import paired
from . import selector_report as sr


def fixture():
    """Include strict failures, shortest-only and two different valid classes."""
    data = {}
    for seed, n in zip(sr.SEEDS,(70,90,110),strict=True):
        row = {name:{k:np.zeros(1000,bool) for k in sr.METRICS} for name in sr.ARMS}
        for k in sr.METRICS:
            row["full"][k][:n] = True
            row["local"][k][120:130] = True
            row["available"][k][:150] = True  # includes unseen successes
        for k in ("shortest","strict"):
            row["local"][k][:30] = True
            row["full"][k][120:124] = True
            row["full"][k][130:135] = True
            row["local"][k][130:135] = True
        row["local"]["shortest"][30:35] = True
        row["full"]["shortest"][135:140] = True
        row["available"]["shortest"][150:155] = True
        row["available"]["strict"][150:152] = True
        data[seed] = row
    return data


def test_rates_regret_switches_and_deterministic_order():
    inputs = fixture()
    r = sr.report(dict(reversed(list(inputs.items()))))
    assert json.loads(json.dumps(r,allow_nan=False)) == r == sr.report(inputs)
    m = r["metrics"]["exact"]
    assert r["passes"] and r["seeds"] == [17,53,107]
    assert m["decisions"] == 3000 and m["available"] == 450 and m["absent"] == 2550
    assert m["gains_by_seed"] == [70,90,110] and m["losses_by_seed"] == [10,10,10]
    assert (m["gains"],m["losses"],m["change_pp"]) == (270,30,8.)
    assert m["by_seed_pp"] == [6.,8.,10.] and m["sample_sd_pp"] == 2.
    full = m["rates"]["full"]
    assert full["correct"] == 270 and full["sample_sd"] == 2.
    assert full["overlooked"] == 180 and full["oracle_regret_pp"] == 6.
    assert full["overlooked_by_seed"] == [80,60,40]
    assert r["metrics"]["shortest"]["available"] == 465
    assert r["metrics"]["strict"]["available"] == 456
    sw = r["switches"]
    assert sw["alternate_to_reference"] == 90 and sw["reference_to_alternate"] == 12
    assert sw["known_valid_path_changes"] == 102 and sw["both_alternate_unresolved"] == 15
    assert sw["net_exact_from_ties"] == 78 and sw["net_exact_from_failures"] == 162
    assert sw["net_exact_from_ties"] + sw["net_exact_from_failures"] == m["gains"]-m["losses"]
    assert sw["strict_gain"]-sw["strict_loss"] == 162
    assert r["rows"][0]["by_seed"][2]["counts"]["exact"] == 110
    assert r["rows"][0]["mean"]["exact"] == 9. and r["rows"][0]["sample_sd"]["exact"] == 2.
    assert r["rows"][0]["total_steps"] == 8*168
    assert r["comparisons"]["full-scalar"]["metrics"]["exact"]["gains"] == 270
    assert r["comparisons"]["full-vote"]["metrics"]["exact"]["losses"] == 0


def test_reproduces_original_candidate_index_analysis():
    data = fixture()
    flags = {k:np.zeros((3,1000,8,3),bool) for k in paired.METRICS}
    selections = {}
    for i, method in enumerate(sr.ARMS):
        if method != "available":
            idx = np.zeros((3,1000,2),np.int64)
            idx[:,:,0] = i
            selections[method] = idx
        for k in paired.METRICS:
            flags[k][:,:,i,0] = np.stack([data[s][method][k] for s in sr.SEEDS])
    expected = paired.score(selections,flags,sr.SEEDS,np.arange(1000))
    out = sr.report(data)
    for key in ("draws","rng","layouts","passes","tested","baseline","primary","seeds"):
        assert out[key] == expected[key]
    for k in paired.METRICS:
        old, new = expected["metrics"][k], out["metrics"][k]
        for key in ("paired_ci95_pp","gains","losses","available","decisions"):
            assert new[key] == old[key]
        for method in sr.METHODS:
            for key, value in old["rates"][method].items():
                assert new["rates"][method][key] == pytest.approx(value)
    assert all(out["switches"][key] == value for key,value in expected["switches"].items())


def test_degenerate_clustered_outcomes_and_sign_gate():
    data = fixture()
    for row in data.values():
        row["full"] = row["local"]
    r = sr.report(data)
    assert not r["passes"] and r["metrics"]["exact"]["paired_ci95_pp"] is None
    assert r["switches"]["known_valid_path_changes"] == 0
    data = fixture()
    data[107]["full"]["exact"][:] = False
    r = sr.report(data)
    assert r["metrics"]["exact"]["paired_ci95_pp"][0] > 0
    assert not r["passes"] and not r["gate"]["positive_every_fit"]
    # One layout wins in every fit. These are three outcomes of one draw.
    data = fixture()
    for row in data.values():
        row["full"] = {k:v.copy() for k,v in row["local"].items()}
        row["full"]["exact"][0] = True
    r = sr.report(data)
    assert r["gate"]["positive_every_fit"] and not r["passes"]
    assert r["metrics"]["exact"]["paired_ci95_pp"][0] == 0


@pytest.mark.parametrize("bad",["seed","method","metric","dtype","shape","mask","nest","missing","extra"])
def test_reject_incomplete_or_inconsistent_records(bad):
    a = fixture()
    if bad == "seed":
        del a[107]
    elif bad == "method":
        del a[53]["energy"]
    elif bad == "metric":
        del a[17]["vote"]["exact"]
    elif bad == "dtype":
        a[17]["available"]["shortest"] = np.ones(1000,dtype=np.uint8)
    elif bad == "shape":
        a[107]["scalar"]["exact"] = np.zeros((1000,1),bool)
    elif bad == "mask":
        a[53]["energy"]["strict"] = np.ma.masked_all(1000,bool)
    elif bad == "nest":
        a[17]["full"]["strict"][0] = False
    elif bad == "missing":
        a[17]["available"]["exact"][0] = False
    elif bad == "extra":
        a[53]["adaptive"] = a[53]["full"]
    with pytest.raises(ValueError):
        sr.report(a)
