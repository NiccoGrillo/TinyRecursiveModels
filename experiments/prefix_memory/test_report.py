"""Public-format synthetic fixtures. No models, layouts, predicted grids or real outcomes."""
import json
import sys

import numpy as np
import pytest

from . import report as r


def write(path, obj):
    path.write_text(json.dumps(obj))


def arrays(n, k, arm, mode):
    shape = (3, n, k)
    energy = np.broadcast_to(np.arange(k, dtype=np.float32), shape).copy()
    first = np.broadcast_to(np.arange(k, dtype=np.int16), shape).copy()
    exact = np.zeros(shape, bool)
    exact[:, [1, 3], 0] = True
    if k > 1:
        if arm == "exchange":
            energy[:, [0, 1], 4] = -1
            if mode == "full":
                exact[:, 0, 4] = True
        else:
            energy[:, 3, 4] = -1
        first[:, 2, 1] = 0  # duplicate decoded grid with equal energy
        energy[:, 2, 1] = 0
    strict = exact.copy()
    shortest = exact.copy()
    shortest[:, 2, 0] = True
    if k > 1:
        shortest[:, 2, 1] = True
    return dict(energy=energy, winner=energy.argmin(-1).astype(np.uint8),
                first=first, strict=strict, shortest=shortest, exact=exact)


def make_prediction(root, fit, mode, job):
    folder = root / "jobs" / job
    folder.mkdir()
    with (root / "jobs.txt").open("a") as out:
        print(job, "eval1 240 evaluate", fit, mode, file=out)
    done = r.read(root / "jobs" / fit / "done.json")
    arm, seed = done["arm"], done["seed"]
    meta = dict(job=job, fit=fit, mode=mode, seed=seed, arm=arm, ema_sha=done["ema_sha"],
                schedule_sha=done["schedule_sha"], scorer=r.SCORER, test_sha="common",
                code=r.sources(root)[1], scoring=r.sha(r.HERE / "SCORING.md"))
    names = ["main"]
    if mode == "full":
        names.append("wide")
        if arm == "plain":
            names.append("serial")
        meta["standalone"] = {str(k): dict(batch=4, measurements_s=[[.003, .001]]*12, peak_bytes=20)
                              for k in (1, 2, 4, 8, 16, 32)}
    data = {}
    for name in names:
        n, k, batch, depths, offset = r.PACKS[name]
        data.update({name+"_"+key: a for key, a in arrays(n, k, arm, mode).items()})
        meta[name] = dict(rows=n, k=k, batch=batch, depths=depths, draw=r.DRAWS[seed]+offset,
                          prefix_sha={str(w): "a"*64 for w in (1, 4, 8, 32)},
                          latency_s=[[.01, .001]]*3, peak_bytes=10)
    path = folder / "outcomes.npz"
    np.savez_compressed(path, **data)
    write(folder / "environment.json", dict(gpu="Synthetic GH200", seed=9197))
    write(folder / "predict.json", dict(**meta, outcomes_sha=r.sha(path)))
    return folder


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    for name, (_, k, _, depths, offset) in r.PACKS.items():
        monkeypatch.setitem(r.PACKS, name, (4, k, 2, depths, offset))
    write(tmp_path / "validation.json", dict(test=dict(rows=4, sha256="common"),
                                            train=dict(sha256="train"), dev=dict(sha256="dev")))
    (tmp_path / "jobs.txt").write_text("1 bad 4 fit plain 17 2\n2 check 5 audit\n")
    logs = []
    prev = 0
    for s in [1, 10, *range(100, 12001, 100)]:
        bins = np.zeros((4, 4, 9), dtype=int)
        bins[3, 0] = np.array([3, 1, 2, 5, 8, 4, 1, 1, 2]) * (s-prev)
        logs.append(json.dumps(dict(step=s, layouts=3*s, strata=bins.tolist())))
        prev = s
    for i, arm in enumerate(r.ARMS):
        for j, seed in enumerate(r.SEEDS):
            fit = str(10 + 2*i+j)
            directory = tmp_path / "jobs" / fit
            directory.mkdir(parents=True)
            with (tmp_path / "jobs.txt").open("a") as out:
                print(fit, "tr 240 fit", arm, seed, 2, file=out)
            base = dict(seed=seed, arm=arm, steps=12000)
            write(directory / "done.json", dict(**base, ema_sha=fit, schedule_sha=str(seed),
                                               seconds=99, layouts=36000, descents=12096000))
            write(directory / "config.json", dict(**base, audit="2", release=r.RELEASE,
                                                 train="train", dev="dev", code=r.sources(tmp_path)[0]))
            (directory / "train.jsonl").write_text("\n".join(logs)+"\n")
            make_prediction(tmp_path, fit, "full", str(20 + 2*i+j))
    return tmp_path


def test_six_runs_without_interventions(evidence):
    v = r.report(evidence)
    assert v["interventions"]["missing"] == {"cross": [17, 53], "self": [17, 53]}
    assert not v["interventions"]["paired"]
    assert v["primary"]["change_pp"] == 25
    assert v["primary"]["gains"] == [2, 2] and v["primary"]["losses"] == [1, 1]
    assert v["primary"]["low_pp"] < 0 and not v["primary"]["positive_lower_and_both_seeds"]
    assert v["main"]["strict"]["exchange_minus_private_8_minus_4"]["selected"]["change_pp"] == 25
    a = v["main"]["strict"]["by_width"]["exchange"]["8"]
    assert a["selected"] == [2, 2] and a["available"] == [3, 3]
    assert a["selected_given_available_pct"] == pytest.approx(200/3)
    assert a["displaced"] == [1, 1] and a["added"] == [1, 1]
    assert v["main"]["shortest"]["by_width"]["exchange"]["8"]["selected"] == [3, 3]
    pooled = v["main"]["strict"]["pooled_k8"]["exchange"]
    assert pooled["n"] == 8 and pooled["lane_hits"] == 6 and pooled["all_miss"] == 2
    assert pooled["root_rescue_rate"] == .5 and pooled["distinct_given_miss"] == 7
    assert v["examples_strict"]["exchange_new_solution_only"]["first"][0]["layout"] == 0
    assert v["examples_strict"]["private_rival_displaced"]["first"][1]["layout"] == 1
    assert "32" in v["wide"]["exact"]["by_width"]["private"]
    assert set(v["plain_serial"]) == {"168", "336", "672"}
    main = v["matched_descents_strict"]["main"]["336"]["exchange_8x42"]
    assert main["memory_lane_reads"] == 48 and "vs_plain_serial" not in main
    assert "vs_plain_serial" in v["matched_descents_strict"]["wide"]["672"]["private_8x84"]
    assert v["costs"]["jobs"]["plain_17"]["standalone_batch4"]["8"]["total_ms"] == pytest.approx(1)
    w = v["training_k8"]["by_arm"]["exchange"]["windows"][-1]
    assert w["n"] == 18000 and w["other_lane_rate"] == pytest.approx(4/21)
    assert w["root_rescue_rate"] == w["last_four_rescue_rate"] == .5
    assert w["distinct_given_miss"] == 4 and w["correct_per_hit"] == 2.5
    assert r.training_counts([0]*9)["root_rescue_rate"] is None
    json.dumps(v, allow_nan=False)


def test_partial_then_complete_interventions(evidence):
    make_prediction(evidence, "10", "cross", "30")
    _, runs = r.load(evidence)
    status = r.interventions(runs)
    assert status["missing"]["cross"] == [53] and not status["paired"]
    make_prediction(evidence, "11", "cross", "31")
    make_prediction(evidence, "10", "self", "32")
    make_prediction(evidence, "11", "self", "33")
    _, runs = r.load(evidence)
    status = r.interventions(runs)
    assert status["missing"] == {"cross": [], "self": []}
    assert status["paired"]["self"]["identical_prefix"] == 1
    d = status["paired"]["cross"]["scores"]["strict"]
    assert d["full_four_misses"] == d["intervened_four_misses"] == [2, 2]
    assert d["last_four_additions"]["change_pp"] == 25  # all four layouts, not only misses


def test_cli_checks_all_ten_runs_and_budget(evidence, monkeypatch, capsys):
    for seed, fit in enumerate(("10", "11")):
        make_prediction(evidence, fit, "cross", str(30+seed))
        make_prediction(evidence, fit, "self", str(32+seed))
    (evidence / "allocation.psv").write_text("20|COMPLETED|0:0|10|a\n2|FAILED|1:0|7|b\n33|RUNNING|0:0|9|c\n")
    dest = evidence / "summary.json"
    monkeypatch.setattr(r, "EVIDENCE", evidence)
    monkeypatch.setattr(sys, "argv", ["report", "--out", str(dest)])
    r.main()
    obj = r.read(dest)
    assert obj["primary"] == json.loads(capsys.readouterr().out)["primary"]
    assert obj["interventions"]["paired"]["cross"]["identical_prefix"] == 4
    assert obj["costs"]["terminal_ledger"]["allocated_seconds"] == 17
    assert "33" in obj["costs"]["terminal_ledger"]["unrecorded_evaluations"]


def test_incomplete_primary_refused(evidence):
    (evidence / "jobs" / "25" / "predict.json").rename(evidence / "pending.json")
    with pytest.raises(ValueError, match="missing full evaluations"):
        r.load(evidence)


def test_truncated_learning_curve_refused(evidence):
    path = evidence / "jobs" / "10" / "train.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    fits, _ = r.load(evidence)
    with pytest.raises(ValueError, match="incomplete training logs"):
        r.training(evidence, fits)


@pytest.mark.parametrize("key", ["outcomes_sha", "test_sha", "code", "schedule_sha", "ema_sha", "draw", "prefix"])
def test_lineage_and_layout_guards(evidence, key):
    folder = make_prediction(evidence, "10", "cross", "30")
    path = folder / "predict.json"
    d = r.read(path)
    if key == "prefix":
        d["main"]["prefix_sha"]["4"] = "b"*64
    elif key == "draw":
        d["main"]["draw"] += 1
    else:
        d[key] = "off"
    write(path, d)
    with pytest.raises(ValueError, match="digest|changed|packing"):
        r.load(evidence)


@pytest.mark.parametrize("case", ["first minimum", "inconsistent duplicate", "score nesting",
                                  "protected prefix", "shape or dtype", "nonfinite"])
def test_rehashed_bad_arrays(evidence, case):
    folder = make_prediction(evidence, "10", "self", "30")
    path = folder / "outcomes.npz"
    with np.load(path, allow_pickle=False) as archive:
        a = dict(archive)
    if case == "first minimum":
        a["main_winner"][0, 2] = 1  # second of two tied minimum energies
    elif case == "inconsistent duplicate":
        a["main_shortest"][0, 2, 1] = False
    elif case == "score nesting":
        a["main_strict"][0, 1, 0] = False
    elif case == "protected prefix":
        a["main_energy"][0, 0, 0] += .1
    elif case == "shape or dtype":
        a["main_first"] = a["main_first"][:-1]
    else:
        a["main_energy"][0, 0, 1] = np.inf
    np.savez_compressed(path, **a)
    meta = folder / "predict.json"
    write(meta, dict(r.read(meta), outcomes_sha=r.sha(path)))
    with pytest.raises(ValueError, match=case):
        r.load(evidence)
