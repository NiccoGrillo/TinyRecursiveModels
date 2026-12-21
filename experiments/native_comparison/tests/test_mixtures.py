"""Synthetic CPU-only tests of frozen-panel selection and paired inference."""
import numpy as np
import pytest

from .. import mixtures as m
from .. import report as r


def data(n=32):
    return dict(e=np.ones((n, 24), np.float32),
                first=np.tile(np.arange(24, dtype=np.int16), (n, 1)),
                early_score=np.zeros((n, 4, 8), np.float32),
                full_score=np.zeros((n, 4, 24), np.float32),
                choice=np.zeros((n, 2, 4), np.uint8),
                strict=np.zeros((n, 24), bool))


def sealed(panel):
    for j, window in enumerate(m.WINDOWS):
        values, first, energy = m.rank_inputs(panel, window)
        panel["choice"][:, j] = r.choice(values.transpose(0, 2, 1), first, energy)
    return panel


@pytest.mark.parametrize("k", m.SPLITS)
def test_partitions_are_balanced(k):
    masks = m.patterns(k)
    assert (masks.sum(1) == k).all()
    assert (masks.sum(0) == len(masks)*k//8).all()
    assert len(np.unique(masks, axis=0)) == len(masks)


def test_excluded_duplicate_scores_and_flags_do_not_enter_choice():
    left, right = data(), data()
    use = m.patterns(4)[0]
    # The right-hand grids in slots 4 and 6 repeat an excluded grid in slot 0.
    # Among eligible copies, retain the lower energy in slot 6, even though
    # the excluded slot had an even lower energy and the highest score.
    right["first"][:, [4, 6]] = 0
    right["e"][:, [0, 4, 6]] = [0., 4., 1.]
    right["early_score"][:, :, [0, 4, 6]] = [20., 12., 3.]
    left["early_score"][:, :, [2, 7]] = [5., 40.]
    left["strict"][:, 2] = True
    args = [m.rank_inputs(p, "early") for p in (left, right)]
    assert (m.pick(*args, use) == 2).all()
    assert m.deploy(left, right, use, "early")["selected"].all()
    left["strict"][:] = False
    right["strict"][:] = True
    assert (m.pick(*args, use) == 2).all()
    row = m.deploy(left, right, use, "early")
    assert row["available"].all() and not row["selected"].any()
    # Crossing the two source-local ID namespaces would suppress the valid
    # right candidate because both sources use duplicate class 0.
    left["e"][:, 0] = -1.
    right["early_score"][:, :, 6] = 9.
    assert (m.pick(*args, use) == 6).all()


def test_clocks_ties_and_repeated_lane_eligibility():
    a, b = data(), data()
    a["full_score"][:, :, 10] = 8.
    b["full_score"][:, :, 7] = 8.
    a["full_score"][:, :, 23] = b["full_score"][:, :, 10] = 100.
    # Full depth considers all epochs for retained starts, earliest on ties.
    inputs = [m.rank_inputs(bank, "archive") for bank in (a, b)]
    first = m.patterns(4)[0]
    assert (m.pick(*inputs, first) == 7).all()
    assert (m.pick(*inputs, ~first) == 10).all()
    assert (m.pick(*(m.rank_inputs(p, "early") for p in (a, b)), first) == 0).all()
    # On a single retained trajectory, an earlier lower-energy copy wins
    # within the source even with a larger reader score on a later copy.
    a["first"][:, 10] = 2
    a["full_score"][:, :, 10] = 50.
    assert (m.pick(*inputs, first) == 7).all()
    a["e"][:, 10] = 0.
    assert (m.pick(*inputs, first) == 10).all()


def test_partition_control_detects_deduplication_artifact():
    a = data()
    a["first"][:, 4] = 1
    a["strict"][:, [1, 4]] = True
    a["e"][:, 4] = 4.
    a["early_score"][:, :, [1, 4, 7]] = [1., 20., 2.]
    original = m.joint(sealed(a), "early")
    split = m.deploy(a, a, m.patterns(4)[0], "early")
    assert np.array_equal(split["available"], original["available"])
    assert split["selected"].all() and not original["selected"].any()


def test_orientations_and_independent_stream_match_direct_counts():
    banks = {key: [data(), data()] for key in r.FAMILIES}
    c, rls = banks["continued"], banks["released"]
    c[0]["strict"][:4, 0] = True
    rls[0]["strict"][4:12, 4] = True
    rls[1]["strict"][12:16, 5] = True
    for p in c+rls:
        p["early_score"][:] = p["strict"][:, None, :8]
        sealed(p)
    rows = m.policies(banks, "early", 4)
    for name in ("C_R_same", "C_C_other", "C_R_other"):
        assert (rows[name]["selected"] == rows[name]["available"]).all()
    same = rows["C_R_same"]["available"]
    other = rows["C_R_other"]["available"]
    assert np.array_equal(same.sum((2, 3)), [[12, 0], [4, 0]])
    assert np.array_equal(other.sum((2, 3)), [[8, 0], [8, 0]])
    assert np.array_equal(rows["C_C_other"]["available"].sum((2, 3)), [[4, 0], [0, 4]])
    values = m.summarize(rows, 4)["differences"]["C_R_same-C_split"]
    assert values["available"]["gains"] == 12 and values["available"]["losses"] == 4
    assert values["selected_gains_from_new_coverage"] == 48
    assert values["selected_losses_from_lost_coverage"] == 16


def test_repeated_orientations_do_not_tighten_intervals():
    hits = np.zeros((2, 64, 4), dtype=bool)
    hits[:, :10, :] = True
    hits[0, 22, 3] = True
    delta = r.contrast(hits, np.zeros_like(hits))
    copied = np.repeat(hits[:, None], 4, axis=1)
    result = m.contrast(copied, np.zeros_like(copied))
    for k in ("change_pp", "low_pp", "high_pp"):
        assert result[k] == delta[k]
    assert result["trials"] == 4*delta["decisions"]


def test_invalid_receipt_stops_before_mix(tmp_path, monkeypatch):
    (tmp_path/"report.json").write_text("{}")
    monkeypatch.setattr(m, "policies", lambda *args: pytest.fail("unverified mixture"))
    with pytest.raises(ValueError):
        m.analyze(tmp_path)
