import numpy as np
import pytest

from .c5_overlap import ARMS, overlap


def test_wrong_grid_sources_and_intersections():
    team = np.zeros((5, 7, 2), np.uint8)
    team[:, :4, 0] = 1
    team[:, 4:, 0] = 2
    team[:, [1, 5], 0] = 3
    slots = np.full((5, len(ARMS), 2), 4, np.uint8)
    slots[:3, ARMS.index("full")] = [[1, 0], [2, 0], [3, 0]]
    slots[3, ARMS.index("full")] = [1, 1]  # partial match does not count
    slots[3, ARMS.index("private")] = [3, 0]
    valid = np.zeros(slots.shape[:2], dtype=bool)
    valid[:4, ARMS.index("release")] = True
    valid[4, ARMS.index("full")] = True
    valid[[0, 2], ARMS.index("first4")] = True
    valid[2, ARMS.index("hide")] = True
    valid[1, ARMS.index("private")] = True
    r = overlap(team, slots, valid)
    assert r["lost_release"] == dict(n=4, wrong=4, valid=0, first_four_only=1,
        last_three_only=1, both=1, neither=1, any_match=3, pct_of_wrong=75.)
    assert r["methods"]["full"]["n"] == 5
    assert r["restored"]["first4"]["any_match"] == 2
    assert r["restored"]["hide"]["both"] == 1
    assert r["restored"]["private"]["last_three_only"] == 1
    pair = r["both_wrong"]["private"]
    assert pair["full"]["n"] == 3
    assert pair["full_only"] == 2 and pair["other_only"] == 1
    assert r["both_wrong"]["release"]["full"]["pct_of_wrong"] is None
    valid[0, ARMS.index("full")] = True
    with pytest.raises(ValueError, match="valid slot"):
        overlap(team, slots, valid)
    with pytest.raises(ValueError, match="unmatched"):
        overlap(team[:, :-1], slots, valid)
