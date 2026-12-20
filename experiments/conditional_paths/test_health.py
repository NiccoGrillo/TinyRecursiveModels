"""Offline accounting fixtures. No trained state or task data."""
import pytest
import numpy as np

from .health import STAGES, schedule, trace
from .objective import COUNT_NAMES
from .schedule import PACK


def fixture(seed):
    rows = []
    prev = 0
    for step, (draws, layouts) in schedule(seed).items():
        counts = np.zeros((3,4,len(COUNT_NAMES)), dtype=int)
        counts[...,COUNT_NAMES.index("layouts")] = layouts
        counts[...,COUNT_NAMES.index("all_untreated_miss")] = layouts
        counts[...,COUNT_NAMES.index("anchor_miss")] = layouts
        counts[...,COUNT_NAMES.index("decisions")] = np.array([1,2,4])[:,None] * layouts
        row = dict(step=step, updates=step-prev, draws=draws, seconds=float(step),
                   peak_bytes=7, strata=counts.tolist(), descents=step*PACK*42,
                   scores=step*PACK*3//2, shadow_descents=step*PACK*6, loss=.1,
                   released=.05, gate_bce=.05, replacement=.4, decision=.01,
                   strength=.1, accept_probability=.4, native_miss=1., grad=.001)
        if step==250:
            row["dev"] = dict(native=.4, challenger=.4, any=.5, selected=.45, reference=.3)
        rows.append(row)
        prev = step
    return rows


@pytest.mark.parametrize("seed", [17,53])
def test_first_span_is_auditable(seed):
    rows = fixture(seed)
    result = trace(rows,seed)
    assert result["counters"]["decisions"] == STAGES[-1]*PACK//2
    assert result["seconds_100_to_200_per_step"] == 1.
    with pytest.raises(ValueError):
        trace(rows,70-seed)
    with pytest.raises(ValueError):
        trace(rows[:-1],seed)
    rows[-1]["strata"][0][0][COUNT_NAMES.index("displaced")] = 1
    with pytest.raises(ValueError,match="unbalanced changes"):
        trace(rows,seed)
    rows[-1]["grad"] = float("nan")
    with pytest.raises(ValueError,match="gradient"):
        trace(rows,seed)
