import numpy as np
from .policy_report import load
from .selection import diagnose, paired_rows


def test_pool_ratio_preserves_missing_seed_histories():
    pool = np.repeat(np.arange(192),2)
    keep = np.tile([[True,False],[True,True]],(1,192))
    difference = np.tile([[1.,-10.],[0.,0.]],(1,192))
    d = paired_rows(pool,keep,difference)
    assert d["n"]==576 and np.allclose([d["pp"],*d["ci"]],100/3)


def test_post_hoc_accounting():
    r,_ = load()
    d = diagnose(r)
    v = d["orientation"]
    parts = v["by_inclusion"]
    assert sum(a["pairs"] for a in parts)==v["pairs"]
    assert sum(a["unequal"] for a in parts)==v["distinct"]
    assert np.isclose(sum(a["contribution_pp"] for a in parts),v["oracle_pp"])
    assert v["wins"]+v["losses"]==3*v["distinct"]
    assert d["retention"]["exceptions"]==[10944,11594]
    assert d["examples"]["3"]["exact_release"]==[0,3,5,9]
    assert d["examples"]["405"]["exact_release"]==[15]
