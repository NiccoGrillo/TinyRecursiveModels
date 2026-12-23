"""Synthetic replay checks. On-cluster grades and predictions stay private."""
import json
from pathlib import Path
import numpy as np
import pytest
from . import c9_audit as audit


def panels():
    return np.zeros((1000,3,5,8,3),bool),np.zeros((1000,3,5,3),np.uint8)


def test_virtual_orders_are_fixed_and_preserve_counts():
    f,p=panels()
    # Two distinct layouts solved by the original only, in opposing halves.
    f[0,:,4,0]=True
    f[1,:,4,7]=True
    # Another solved by A in the first half, and one by B in the second.
    f[2:4,:,0,0]=True
    f[2:4,:,1,0]=True
    f[4:7,:,3,7]=True
    f[4:7,:,1,7]=True
    summary,v=audit.compare(f,p)
    assert v.shape==(4,1000,3,3)
    assert v[:,:,:,0].sum((1,2)).tolist()==[3,9,12,3]
    assert summary["mixed_returns"][0]==[6,6,6]
    assert summary["persistence"]["missed_exact"]["total"]==9
    p[0,0,1,1]=8
    with pytest.raises(ValueError):
        audit.compare(f,p)


def test_receipts_and_audit_totals():
    folder=Path(__file__).parent/"evidence"
    row=json.loads((folder/"c9.json").read_text())["jobs"][-1]
    result=json.loads((folder/"c9_results.json").read_text())
    evidence=json.loads((folder/"c9_audit.json").read_text())
    assert audit.sha(folder/"c9_results.json")==audit.AGG==row["aggregate"]==evidence["aggregate"]
    assert row["verified"] and row["receipts"]==audit.RECEIPTS==evidence["receipts"]
    assert audit.JOB==row["id"]==evidence["job"]
    assert result["diagnostic_raw_reproduced"] and evidence["exploratory"]
    counts=[]
    for seed,details in evidence["by_seed"].items():
        m=result["by_seed"][seed]["mix"]
        assert details["mixed_returns"][0]==m["correct"]["local"]
        assert details["persistence"]["missed_exact"]["total"]==m["reader_misses"][0]
        bad=details["damage"]["mix"]
        assert bad["picked_damaged"]==m["correct"]["local"][2]-m["correct"]["local"][1]
        counts.append(details["original_plus_role_counts"])
    np.testing.assert_allclose(np.sum(counts,axis=(0,1))/360,
                               evidence["virtual"]["available_pct"],atol=1e-6)
    for i,tag in enumerate(evidence["readers"]):
        expected=result["diagnostic"]["mix"]["rates"][tag]["correct"]
        assert np.sum([k["mixed_returns"][i] for k in evidence["by_seed"].values()],
                      axis=0).tolist()==[expected[m] for m in evidence["metrics"]]
