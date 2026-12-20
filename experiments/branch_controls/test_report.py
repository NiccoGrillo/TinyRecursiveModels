"""Small synthetic outcome records exercise the entire paired comparison."""
import json
import numpy as np
import pytest

from .report import BATCH, METHODS, REPS, TIMED, comparison, summarize, timing, validate
from .run import grade, panels
from .test_policies import Trace, fixture


@pytest.fixture
def generated():
    x = fixture()
    raw = {k: v.numpy() for k, v in panels(Trace(), x, 11498).items()}
    targets = np.full((len(x), 81), 2)
    targets[::2, 1] = 4
    return grade(raw, targets)


def test_puzzle_weighted_estimate_and_held_ties():
    x = np.array([True, True, False, False])
    control = np.array([[True, True, False], [True, False, True],
                        [False, False, True], [False, False, False]])
    a = comparison(x, control)
    assert a["change_pp"] == pytest.approx(100/12)
    assert a["gains"] == [0, 1, 1] and a["losses"] == [0, 0, 1]
    assert a["low_pp"] == 0 and not a["positive"]
    # Repeats are averaged per puzzle. Duplicating the same control changes no interval.
    b = comparison(x, np.tile(control, (1, 2)))
    assert a["low_pp"] == b["low_pp"] and a["high_pp"] == b["high_pp"]
    constant = comparison(x, ~x)
    assert constant["low_pp"] is None and not constant["positive"]  # fixed within strata
    assert comparison(x, x)["high_pp"] is None


def test_primary_replay(generated):
    result = summarize(generated, n=len(fixture()))
    assert result["overall"]["n"] == 8
    assert result["strata"]["high_search24"]["n"] == 4
    assert not result["broad_pass"] and not result["primary_pass"]
    assert result["overall"]["contrasts"]["uncertainty-random"]["trials"] == 3
    for m in METHODS:
        v = result["overall"]["accuracy"][m]
        assert v["solved"] <= result["overall"]["availability"][m]["solved"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kind", ["choice", "parent", "order", "infinite", "shape", "mask"])
def test_failed_capture(generated, kind):
    if kind == "choice":
        generated["choice_uncertainty"][0] = 255
    if kind == "parent":
        generated["hit_alternating"][1, 0] ^= True
    if kind == "order":
        generated["q_hybrid"][1, 0] = 0
    if kind == "infinite":
        generated["avg_serial16"][0, 0] = np.inf
    if kind == "shape":
        generated["avg_archive"] = generated["avg_archive"][:, :-1]
    if kind == "mask":
        generated["different_uncertainty"][0] = False
        generated["hit_uncertainty"][0, 1:3] = [False, True]
    with pytest.raises(ValueError):
        validate(generated, n=len(fixture()))


def test_complete_latency_receipt():
    times = {m: {"seconds": [.25]*REPS, "extra_bytes": [98765]*REPS} for m in TIMED}
    result = timing(times)
    assert result["archive"]["boards_per_second"] == BATCH*4
    assert result["hybrid"]["serial_dependency"] == 11
    assert result["alternating"]["updates"] == 26
    times["views"]["seconds"].pop()
    with pytest.raises(ValueError):
        timing(times)
