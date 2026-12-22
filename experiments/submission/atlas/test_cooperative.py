from copy import deepcopy

import pytest

from .build import collect,ROOT
from .cooperative import read_c3, validate_c3


def test_c5_independence_and_staging():
    c=read_c3(ROOT)
    v=c["c5"]
    files=validate_c3(c,ROOT)
    assert "experiments/cooperative/evidence/j2.sha256" in files
    assert v["fresh"]["excludes"]==295960+c["fresh"]["rows"]
    assert {j["arm"] for j in v["jobs"] if j["version"]=="f2"}>={"full","private"}
    v["fresh"]["excludes"]-=1
    with pytest.raises(AssertionError):
        validate_c3(c,ROOT)


def test_c3_not_counted_as_benchmark():
    d = collect()
    c = d["cooperative"]
    assert "experiments/cooperative/LOCK.md" in d["hashes"]
    assert set(j["id"] for j in c["jobs"]).isdisjoint(
        j["id"] for j in d["normalized"]["jobs"]+d["official"]["jobs"]+d["jobs"])
    fake = deepcopy(c)
    fake["fresh"]["rows"] = 1000
    with pytest.raises(AssertionError):
        validate_c3(fake,ROOT)


def test_c4_replay_matches_registered_counts():
    c = read_c3(ROOT)
    v = c["c4"]["verification"]
    assert v["verified"] and v["job"]=="9790543"
    files = validate_c3(c,ROOT)
    assert "experiments/cooperative/evidence/c4_replay.json" in files
    failed = v["panels"]["failed"]
    assert failed["returned"]["could_rescue"]==2
    assert failed["available"]["could_rescue"]==1
    failed["panels_with_worker_gain"]+=1
    with pytest.raises(AssertionError):
        validate_c3(c,ROOT)


def test_held_out_scores_are_paired_and_bound_to_replay():
    c = read_c3(ROOT)
    validate_c3(c, ROOT)
    for row, key in [
        (c["score"]["methods"]["linked"]["strict"]["overall"], "selected"),
        (c["c5"]["overlap"]["lost_release"], "any_match"),
        (c["c5"]["score"]["methods"]["full"]["conditional_worker"], "hits"),
        (c["c5"]["exposure"], "miss_visits"),
    ]:
        row[key] += 1
        with pytest.raises(AssertionError):
            validate_c3(c, ROOT)
        row[key] -= 1
