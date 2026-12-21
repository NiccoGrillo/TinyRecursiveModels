from copy import deepcopy

import pytest

from .build import collect,ROOT
from .cooperative import validate_c3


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
