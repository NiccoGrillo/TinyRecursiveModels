"""Check exact reproduction of the closed primary comparison on CPU."""
from .continued import main_cohort
from .report import EVIDENCE, read


def test_main_record():
    d = main_cohort()
    assert d == read(EVIDENCE/"continued.json")
    assert d["decisions"] == 8192*8 and d["batches"] == 512
    assert d["gates"] == dict(accuracy=False, speed=True, work=True)
    assert d["primary"]["gains"] == 10 and d["primary"]["losses"] == 86
    assert not d["priority_pass"] and not d["efficiency_pass"]
