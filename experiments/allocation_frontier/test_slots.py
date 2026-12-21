import numpy as np
import pytest

from .slots import analyze, ranks


def test_identical_priority_and_replay():
    e = np.zeros((2, 32, 4), dtype=bool)
    e[:, 0] = True
    f = e.copy()
    f[:, 0], f[:, 1], f[:, 2], f[:, 16] = False, True, True, True
    p = np.zeros((2, 32, 2, 4))
    p[:, 2, 0] = 1
    r = ranks(p)
    assert np.array_equal(r[0, :4, 0, 0], [1, 2, 0, 3])
    a = analyze(e, f, p, r < 5)
    assert a["recoveries_per_batch"][1:3] == [8, 8]
    assert a["slots"]["0"]["risk"]["strict_pct"] == a["base_pct"]
    assert a["slots"]["16"]["gain"]["strict_pct"] == a["full_pct"]
    assert a["slots"]["1"]["gain"]["rescued"] == 16
    assert a["slots"]["1"]["risk"]["harmed"] == 8
    assert a["slots"]["1"]["gain_minus_risk"]["gains"] == 16
    assert a["slots"]["2"]["oracle_rescues"] == 24
    with pytest.raises(ValueError):
        analyze(e, f, p, r < 4)
    with pytest.raises(ValueError):
        ranks(p[:, :-1])
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        ranks(p)
