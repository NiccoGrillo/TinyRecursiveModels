"""C11 aggregate audit on synthetic grades. No models or evaluation data."""
import json

import numpy as np
import pytest

from . import c11_stats as c


idx = c.NAMES.index
team, half = idx("peer_team"), idx("half")


def empty():
    shape = (len(c.NAMES), 3, 3, 1000)
    return np.zeros((*shape, 8, 3), bool), np.zeros((*shape, 4), np.uint8)


def analyze(f, p):
    f[half, ..., :6, :] = f[0, ..., :6, :]
    f[half, ..., 6:, :] = f[team, ..., 6:, :]
    report = c.report(f, p, c.NAMES, c.READERS)
    json.dumps(report, allow_nan=False)
    return report


@pytest.fixture(scope="module")
def paired():
    f, p = empty()
    # Each block denotes 100 layouts repeated in every seed and draw.
    cases = (((0,), (0,)),      # protected hit abandoned
             ((1,), (1,)),      # protected miss corrected
             ((), (4,)),        # new and returned
             ((), (5,)),        # new and overlooked
             ((4,), ()),        # displaced and previously returned
             ((5,), (6,)),      # replaced in another slot, never retrieved
             ((4,), (4,)),      # sole success retained
             ((5,), (4,)),      # replaced in another slot and retrieved
             ((4, 5), (5,)),    # redundant slot lost, new reader miss
             ((0,), (0,)))      # shortest only becomes strict but not exact
    for i, (left, right) in enumerate(cases):
        for policy, slots in ((0, left), (team, right)):
            for slot in slots:
                f[policy, :, :, i*100:(i+1)*100, slot] = True
    f[0, :, :, 900:, 4, 2] = True
    f[team, :, :, 900:, 4, 1:] = True
    f[..., :4, :] = f[:1, ..., :4, :]
    p[..., 0] = 4
    p[0, :, :, :100, 0] = 0
    p[team, :, :, 100:200, 0] = 1
    return analyze(f, p)


def test_rates_and_different_reader_denominators(paired):
    q = paired["rates"]["peer_team"]["strict"]
    assert q["n"] == 9000 and q["available"] == 8100 and q["available_by_draw"] == [2700]*3
    assert q["first_four"]["misses"] == 6300 and q["first_four"]["rescued"] == 5400
    assert q["last_four"]["per_slot"] == [3600, 1800, 900, 0]
    r = q["readers"]["local"]
    assert r["returned"] == 4500 and r["returned_by_draw"] == [1500]*3
    assert r["retrieval_pct"] == 55.555556 and r["first_four_miss_returned"] == 2700
    assert paired["rates"]["original"]["strict"]["readers"]["local"]["missed_by_type"] == dict(
        other_strict=0, shortest_only=900, not_shortest=2700)
    assert paired["rates"]["peer_team"]["exact"]["readers"]["local"]["missed_by_type"]["other_strict"] == 900
    assert q["readers"]["constant"]["returned"] == 1800
    assert paired["by_seed"]["107"]["peer_team"]["strict"]["available"] == 2700
    assert paired["by_seed"]["53"]["peer_team"]["strict"]["n"] == 3000
    assert paired["rates"]["half"]["strict"]["last_four"]["per_slot"] == [2700, 2700, 900, 0]


def test_paired_harms_and_sole_successes(paired):
    main = paired["contrasts"][c.PRIMARY]["strict"]
    a = main["available"]
    assert (a["gains"], a["losses"], a["net"], a["change_pp"]) == (1800, 900, 900, 10)
    assert a["by_seed_pp"] == a["by_draw_pp"] == [10, 10, 10]
    assert a["layouts_improved"] == 200 and a["layouts_worsened"] == 100
    assert a["discordant_layouts"] == 300
    assert main["first_four"]["change_pp"] == 14.285714
    slots = main["slots"]
    assert (slots["n"], slots["gains"], slots["losses"]) == (36000, 4500, 3600)
    assert slots["lost_slots_with_surviving_answer"] == 2700
    assert slots["sole_last_four_success"] == dict(n=3600, retained=900, replaced_elsewhere=1800, lost=900)
    reader = main["readers"]["local"]
    assert reader["retrieval"]["original_pct"] == 50
    assert reader["retrieval"]["current_pct"] == 55.555556
    sw = reader["switches"]
    assert sw["newly_available"] == 1800 and sw["newly_available_returned"] == 900
    assert sw["lost_available"] == sw["lost_available_returned"] == 900
    assert sw["common_available"]["gains"] == 2700 and sw["common_available"]["losses"] == 1800
    assert sw["first_four_miss"]["net"] == 0 and sw["first_four_available"]["net"] == 900
    assert main["readers"]["constant"]["return_change_vs_local"]["change_pp"] == -10
    assert paired["positive_coverage"] and paired["positive_return"] and paired["system_passes"]


def test_predeclared_comparisons_and_direction(paired):
    assert paired["primary"] == "peer_team_vs_original" and paired["endpoint"] == "strict"
    assert set(paired["contrasts"]) == {a + "_vs_original" for a in c.NAMES[1:]} | {
        "peer_team_vs_peer", "peer_team_vs_solo_team", "peer_team_vs_swap", "peer_team_vs_repeat",
        "solo_team_vs_solo", "peer_vs_solo", "peer_team_vs_uniform"}
    for other in ("repeat", "swap", "peer", "solo_team", "uniform"):
        q = paired["contrasts"]["peer_team_vs_"+other]
        assert q["strict"]["available"]["original"] == 2700
        assert q["strict"]["available"]["current"] == 8100
        assert q["strict"]["available"]["paired_ci95_pp"][0] > 0
        assert q["exact"]["available"]["paired_ci95_pp"] is None


def test_layouts_not_draws_are_resampled():
    f, p = empty()
    f[team, :, :, :2, 4] = True
    p[team, ..., 0] = 4
    out = analyze(f, p)
    q = out["contrasts"][c.PRIMARY]["strict"]
    assert q["available"]["gains"] == 18 and q["available"]["layouts_improved"] == 2
    assert q["readers"]["local"]["returned"]["paired_ci95_pp"] == q["available"]["paired_ci95_pp"]
    counts = np.random.default_rng(c.RNG).multinomial(1000, [.998, .002], size=50000)
    np.testing.assert_allclose(q["available"]["paired_ci95_pp"],
                               np.quantile(counts[:, 1]/10., [.025, .975]))
    assert q["available"]["paired_ci95_pp"][0] == 0 and not out["positive_coverage"]
    assert q["readers"]["local"]["retrieval"]["change_pp"] is None
    assert q["readers"]["local"]["retrieval"]["paired_ci95_pp"] is None
    assert out["rates"]["original"]["strict"]["readers"]["local"]["retrieval_pct"] is None


def test_conditional_retrieval_recomputes_denominators():
    f, p = empty()
    f[..., :500, 0, :] = True
    # New opportunities exclusively in the third seed, on draw 1 only.
    f[team, 2, 0, 500:, 4] = True
    out = analyze(f, p)
    r = out["contrasts"][c.PRIMARY]["strict"]["readers"]["local"]["retrieval"]
    assert r["change_pp"] == -10 and r["by_draw_pp"] == [-25, 0, 0]
    assert r["by_seed_pp"] == [0, 0, -25]
    count = np.random.default_rng(c.RNG).multinomial(1000, [.5, .5], size=10000)[:, 0]
    effect = -100 * count / (count + 9 * (1000 - count))
    np.testing.assert_allclose(r["paired_ci95_pp"], np.quantile(effect, [.025, .975]), atol=1e-6)
    assert out["by_seed"]["17"]["peer_team"]["strict"]["available"] == 1500
    assert out["by_seed"]["107"]["peer_team"]["strict"]["available_by_draw"] == [1000, 500, 500]


def test_seed_gate_and_separate_system_claim():
    f, p = empty()
    f[team, :2, :, :200, 4] = True
    p[team, ..., 0] = 4
    out = analyze(f, p)
    q = out["contrasts"][c.PRIMARY]["strict"]["available"]
    assert q["paired_ci95_pp"][0] > 0 and q["by_seed_pp"] == [20, 20, 0]
    assert not out["positive_coverage"] and not out["positive_return"]
    f[team, 2, :, :200, 4] = True
    p[team, 2, :, :, 0] = 0
    out = analyze(f, p)
    assert out["positive_coverage"] and not out["positive_return"] and not out["system_passes"]


def test_constant_and_missing_subsets():
    f, p = empty()
    f[..., 0, :] = True
    out = analyze(f, p)
    q = out["contrasts"][c.PRIMARY]["strict"]
    assert q["available"]["paired_ci95_pp"] is None and not out["system_passes"]
    assert q["first_four"]["by_seed_pp"] == [None]*3 and q["first_four"]["n"] == 0
    assert q["slots"]["retained_pct"] is None
    assert q["readers"]["local"]["retrieval"]["paired_ci95_pp"] is None
    assert out["rates"]["original"]["strict"]["first_four"]["rescue_pct"] is None


@pytest.mark.parametrize("kind", ["names", "readers", "float", "bad_index", "signed",
                                  "fewer", "masked", "picks", "first", "half_left",
                                  "half_right", "not_nested", "transposed"])
def test_invalid_inputs(kind):
    f, p = empty()
    names, readers = c.NAMES, c.READERS
    if kind == "names":
        names = names[:-2] + names[-2:][::-1]
    elif kind == "readers":
        readers = ("local", "energy", "vote", "constant")
    elif kind == "float":
        f = f.astype(float)
    elif kind == "bad_index":
        p[0, 0, 0, 0, 0] = 8
    elif kind == "signed":
        p = p.astype(np.int8)
    elif kind == "fewer":
        p = p[:, :2]
    elif kind == "masked":
        f = np.ma.array(f)
    elif kind == "picks":
        p = np.ma.array(p)
    elif kind == "first":
        f[idx("peer"), 1, 0, 0, 3] = True
    elif kind == "half_left":
        f[half, 2, 0, 0, 5] = True
    elif kind == "half_right":
        f[team, 2, 0, 0, 7] = True
    elif kind == "not_nested":
        f[team, 1, 0, 0, 4, 0] = True
    elif kind == "transposed":
        f = f.swapaxes(1, 3)
    with pytest.raises(ValueError):
        c.report(f, p, names, readers)
