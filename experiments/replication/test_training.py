import pytest

from ..paired_generation.training import audit as fitted, verify_counts
from .accounting import audit, report


def test_accounting():
    total = report()["total"]
    assert total["completed"]+len(total["active"])+len(total["failed"]) == total["job_count"] >= 13
    assert 0 < total["peak_running"] <= 5


def test_guard():
    row = dict(TimelimitRaw="600", ElapsedRaw="10", Start="2026-12-20T09:00:00",
               State="RUNNING", AllocTRES="cpu=72,gres/gpu=1")
    one = ("audit", row, 600)
    assert audit({"1": one})["open_reservation_seconds"] == 35990
    with pytest.raises(ValueError):
        audit({str(n): one for n in range(6)})
    with pytest.raises(ValueError):
        audit({"1": ("audit", dict(row, TimelimitRaw="601"), 601)})
    with pytest.raises(ValueError):
        audit({"1": ("audit", dict(row, AllocTRES="gres/gpu=2"), 600)})


def test_matched_early_fits():
    paired, single = (fitted(17, arm) for arm in ("paired", "single"))
    assert paired["schedule"] == single["schedule"]
    assert paired["checkpoint"] != single["checkpoint"]
    assert paired["final_quarter"]["updates"] == 2000
    assert paired["all_updates"]["events"]["layouts"] == 32000
    corrupted = dict(paired["dev"], harmed=42)
    with pytest.raises(ValueError):
        verify_counts(corrupted, 256)
