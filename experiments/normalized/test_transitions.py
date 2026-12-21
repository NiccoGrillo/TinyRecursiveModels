"""Frozen-data integrity and directional switch checks."""
import json
import numpy as np
import pytest
from . import transitions as t


def test_order_and_explanations():
    a = np.array([[0,2,2,1,1,0,0,0]])
    b = np.array([[1,0,1,2,0,2,2,2]])
    p = t.paired(a,b)
    assert p["matrix"] == [[0,1,3],[1,0,1],[1,1,0]]
    assert p["strict_gain"] == 4 and p["strict_loss"] == 2
    assert p["net_exact_from_failures"] == 2 and p["net_exact_from_ties"] == 0
    with pytest.raises(ValueError):
        t.table(np.array([True]),np.array([False]))


def test_verified_results():
    audit = json.loads((t.HERE/"evidence/transitions.json").read_text())
    assert audit["transfer"] == t.fprm()
    assert audit["fresh"]["pairs"][0]["net_exact_from_ties"] == -23
    assert audit["public"]["pairs"][0]["strict_gain"] == 28
    assert audit["fresh"]["reader"]["strict"]["overlooked"] == 1
    for key,source in (("public","official_eval"), ("fresh","robustness")):
        old = json.loads((t.HERE.parent/source/"evidence/maze.json").read_text())
        assert audit[key]["sources"]=={old["job"]:old["outcomes_sha"]}
        group = old["natural"] if key == "fresh" else old
        for row in group["rows"]:
            if row["id"] in audit[key]["scores"]:
                for metric in ("strict","exact"):
                    rate = 100*audit[key]["scores"][row["id"]][metric]/(2*group["n"])
                    assert abs(rate-row[metric]) < .00001
