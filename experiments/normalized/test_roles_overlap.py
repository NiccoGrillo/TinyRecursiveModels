"""Audit row-level changes on toy grids and verify public aggregate consistency."""
import json
from pathlib import Path
import numpy as np
import pytest

from . import roles_overlap as r


def test_repetition_novelty_and_energy_only_change():
    g=np.zeros((4,8,2),np.uint8)
    g[:,4]=1
    e=np.ones((4,8))
    f=np.zeros((4,8,3),bool)
    p=np.zeros(4,np.uint8)
    base=g,e,f,p
    y,h,b,q=(v.copy() for v in base)
    y[0,4]=0  # changed, duplicates another slot
    y[1,5]=2  # new but no success
    y[2,5]=3
    b[2,5]=True
    q[2]=5
    h[3,4]=.5
    q[3]=4
    a=r.compare(base,(y,h,b,q))
    assert a["slots_changed"]==3 and a["new_grid"]==2
    assert a["exact"]["gained"]==1 and a["exact"]["gained_returned"]==1
    assert a["returned_changed"]==2 and a["returned_changed_identical_grids"]==1
    y[3,0]=2
    with pytest.raises(ValueError):
        r.compare(base,(y,h,b,q))


def test_audit_agrees_with_both_paired_reports():
    folder=Path(__file__).parent/"evidence"
    obj=json.loads((folder/"roles_overlap.json").read_text())
    assert obj["totals"]==r.sums([row["tests"] for row in obj["by_seed"]])
    for (_,_,digest),name in zip(r.STUDIES,("roles","mix")):
        r.checked(folder/(name+".json"),digest)
    c=json.loads((folder/"roles.json").read_text())
    m=json.loads((folder/"mix.json").read_text())
    for method,key in (("targeted","base"),("targeted_vs_ordinary","ordinary"),("two_solvers",None)):
        stats=obj["totals"][method]
        for metric in ("exact","strict"):
            if key:
                contrast=c["comparisons"][key]["metrics"][metric]
                ret,available=contrast["returned"],contrast["available"]
            else:
                contrast=m["contrasts"]["mix_vs_split"]
                ret,available=contrast["local"][metric],contrast["available"][metric]
            x=stats[metric]
            assert x["gained"]==available["gains"] and x["lost"]==available["losses"]
            assert x["gains"]==ret["gains"] and x["losses"]==ret["losses"]
            assert x["gained_returned"]==ret["gains_from_unavailable"]
