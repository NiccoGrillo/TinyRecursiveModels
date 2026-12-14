from pathlib import Path
import json
import numpy as np
from .target import labels, compare


def test_truth_and_orientation_sign():
    # The first two sites agree on rank, the third reverses and the fourth misses.
    symbols = np.array([[[0,1],[0,1],[0,1],[0,1]]])
    truth = np.array([[0,0,1,2]])
    assert np.array_equal(labels(symbols, truth),[[1,-1,0,-1,0,0]])
    outcomes = np.zeros((1,16,3),bool)
    outcomes[0,[4,7,10],:] = True
    hist = np.zeros((1,5,4,9))
    hist[0,3,:2,0] = 1
    hist[0,3,2,1] = 1
    r = compare(np.ones(1),np.zeros(1,bool),symbols,truth,outcomes,np.arange(4)[None],hist)[1]
    assert r["prefer_correct"]==2 and r["prefer_opposite"]==1
    assert r["truth_units"]==3 and r["trial"]["units"]==3 and r["oracle_units"]==9


def test_training_only_aggregate():
    root = Path(__file__).parent/"evidence"
    stats = json.loads((root/"target.json").read_text())
    ledger = json.loads((root/"bank-cluster.json").read_text())
    for name,file in ledger["raw"].items():
        meta = json.loads((root/file).read_text())
        assert stats["train"][name.split("/")[0]]==meta["parts"]["train"]["sha"]
    assert stats["train"].keys()==ledger["jobs"].keys()
    for d in stats["by_stage"].values():
        assert d["pairs"]==6*d["histories"]
        total = d["aligned"]+d["crossed"]
        assert total==d["prefer_correct"]+d["prefer_opposite"]+d["ties_both_present"]
        assert 0<d["truth_units"]<=d["oracle_units_both"]<=d["oracle_units"]
        for k in ("trial","parent","always_aligned"):
            a = d[k]
            assert a["correct"]+a["wrong"]<=total
            assert np.isclose(a["pp"],100*a["units"]/(6*d["pairs"]))
            assert np.isclose(a["accuracy"],.5+.5*(a["correct"]-a["wrong"])/total)
