"""Synthetic CPU fixtures for sealed choices, matched inference and accounting."""
import json

import numpy as np
import pytest

from experiments.source_diversity import report as r


def record(n=64):
    first = np.tile(np.arange(8, dtype=np.uint8), (n, 4, 1))
    first[:, :, 1] = 0
    # The joint deployment can recognize a duplicate across the two halves.
    first[:, 3, 5] = 0
    energy = np.full((n, 4, 8), 3., np.float32)
    energy[:, :, 1] = 2.
    scores = np.zeros((n, 4, 4, 8), np.float32)
    scores[:, :, :, [0, 1, 4, 6]] = [20., 2., 3., 3.]
    # The highest score at slot 0 is masked by its lower-energy copy.
    choices = np.full((n, 4, 4), 4, np.uint8)
    flags = np.zeros_like(energy, dtype=bool)
    flags[:n-r.BATCH, 0, 4] = True
    return dict(first=first, energy=energy, scores=scores, choices=choices,
                **{k: flags.copy() for k in r.METRICS})


def test_valid_keep_and_ties():
    a = record()
    r.validate(a, 64)
    a["energy"][:, :, 1] = 3.
    a["choices"][:] = 0
    r.validate(a, 64)
    a["choices"][0, 0, 0] = 4
    with pytest.raises(ValueError, match="sealed reader choice"):
        r.validate(a, 64)


@pytest.mark.parametrize("kind", ("duplicate", "half", "labels", "anchor", "nan", "wrong", "dtype", "score"))
def test_bad_panel(kind):
    a = record()
    if kind == "duplicate":
        a["first"][0, 0, 2] = 1
    elif kind == "half":
        a["first"][0, 0, 5] = 0
    elif kind == "labels":
        a["exact"][0, 0, 6] = True
    elif kind == "anchor":
        a["energy"][0, 1, 3] = 4.
    elif kind == "nan":
        a["scores"][0, 0, 0, 0] = np.nan
    elif kind == "wrong":
        a["strict"][0, 3, 5] = True
    elif kind == "dtype":
        a["choices"] = a["choices"].astype(np.int32)
    else:
        a["scores"][0, 0, 0, 1] += .1
    with pytest.raises(ValueError):
        r.validate(a, 64)


def test_paired_bootstrap_and_conditional_secondary():
    panels = {s: record() for s in r.SEEDS}
    result = r.analyze(panels, 64)
    strict = result["metrics"]["strict"]
    primary = result["primary"]
    assert result["primary_pass"] and result["secondary_eligible"]
    assert all(result["secondary_pass"].values())
    assert primary["trials"] == 2*64*4 and primary["change_pp"] == 75
    # Three success blocks, one failure. Resampling individual decisions
    # would give a much narrower interval.
    assert (primary["low_pp"], primary["high_pp"]) == (25., 100.)
    assert primary["by_anchor_pp"] == [75., 75.] and primary["by_reader_pp"] == [75.]*4
    assert strict["contrasts"]["mixed-two"]["available"]["trials"] == 128
    assert strict["contrasts"]["mixed-split"]["selected"]["interval_pct"] == 97.5
    assert strict["contrasts"]["mixed-joint"]["selected"]["interval_pct"] == 97.5
    assert strict["contrasts"]["mixed-two"]["gains_from_new_coverage"] == 384
    assert strict["rates"]["mixed"]["second_half_only"] == 96
    # The aggregate effect stays positive, but the second anchor ties.
    for key in r.METRICS:
        panels[53][key][:, 1] = panels[53][key][:, 0]
    result = r.analyze(panels, 64)
    assert result["primary"]["low_pp"] > 0 and result["primary"]["by_anchor_pp"][1] == 0
    assert not result["primary_pass"] and not any(result["secondary_pass"].values())
    assert r.positive(result["metrics"]["strict"]["contrasts"]["mixed-split"]["selected"])
    with pytest.raises(ValueError, match="incomplete anchor"):
        r.analyze({17: panels[17]}, 64)


def test_no_variation_or_uncertain_lower_limit():
    a = np.ones((2, 32, 4), bool)
    b = ~a
    val = r.contrast(a, b)
    assert val["low_pp"] is None and not r.positive(val)
    a[:, :16] = False
    val = r.contrast(a, b)
    assert val["by_anchor_pp"] == [50., 50.] and val["low_pp"] == 0 and not r.positive(val)


def test_ranking_and_availability_accounting():
    x = dict(selected=np.zeros((2, 32, 4), bool), available=np.zeros((2, 32, 1), bool))
    y = {k: v.copy() for k, v in x.items()}
    x["available"][0, :3] = True
    y["available"][0, 1:4] = True
    x["selected"][0, :2] = True
    y["selected"][0, 2:4] = True
    z = r.compare(x, y, .95)
    assert z["gains_from_new_coverage"] == z["losses_from_lost_coverage"] == 4
    assert z["gains_when_both_available"] == z["losses_when_both_available"] == 4
    assert z["available"]["gains"] == z["available"]["losses"] == 1
    assert z["selected"]["gains"] == z["selected"]["losses"] == 8
    x["selected"][1] = True
    with pytest.raises(ValueError, match="unavailable"):
        r.compare(x, y, .95)


def times():
    return {m: dict(seconds=(np.arange(1, 17)*(i+1)*.001).tolist(),
                    peak_bytes=[700]*16, extra_bytes=[300]*16) for i, m in enumerate(r.METHODS)}


def test_paired_timing_and_memory():
    t = times()
    result = r.timing(t)
    ratio = result["speedup"]["mixed_vs_two"]
    assert ratio["low"] == ratio["high"] == ratio["speedup"] == 2.
    assert result["standalone"]["mixed"]["peak_bytes"] == 700
    t["joint"]["peak_bytes"][3] = 10
    with pytest.raises(ValueError, match="memory"):
        r.timing(t)


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


def synthetic_replay(root, monkeypatch):
    monkeypatch.setattr(r, "N", 64)
    monkeypatch.setattr(r, "MANIFEST", root/"manifest")
    r.MANIFEST.write_text("test manifest")
    monkeypatch.setattr(r, "source_digests", lambda original: {"synthetic": "test"})
    frozen = r.frozen()
    (root/"jobs.txt").write_text("111 diverse1 150 evaluate\n112 diverse1 150 evaluate\n")
    (root/"allocation.psv").write_text(
        "JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES\n"
        "111|ph-diverse|FAILED|1:0|10|150|gres/gpu=1\n"
        "112|ph-diverse|COMPLETED|0:0|300|150|gres/gpu=1\n")
    top = root/"jobs/112"
    top.mkdir(parents=True)
    (top/"code.txt").write_bytes(r.MANIFEST.read_bytes())
    write_json(top/"environment.json", {"gpu": "synthetic GH200", "seed": 461179})
    seals = {}
    for seed, other in zip(r.SEEDS, reversed(r.SEEDS), strict=True):
        folder = top/str(seed)
        folder.mkdir()
        a = record()
        np.savez(folder/"decisions.npz", **{k: a[k] for k in r.SEALED})
        np.savez(folder/"selections.npz", **a)
        stream = 171000000+1000000*seed
        engine = dict(draw=stream+100000, canonical=True, noise_calls=54, initial_lanes=[[0,1,4,5],[2,3,6,7]],
                      standalone=16, joint=True, changed_grids=0, changed_choices=0, changed_answers=0,
                      max_energy_delta=0., max_score_delta=0.)
        signatures = frozen["solvers"]
        solver_sha = dict(anchor=signatures[str(seed)], release=signatures["released17"], other=signatures[str(other)])
        info = dict(job="112", seed=seed, root=stream, readers=list(r.READERS), n=64, batch=16,
                    table=r.read(r.EVIDENCE/"fresh.json")["test"]["sha256"], fit=frozen["fit"],
                    fit_sha=frozen["fit_sha"], ema=frozen["ema"], scorer=frozen["scorer"],
                    solver_sha=solver_sha, code={"synthetic": "test"}, seconds=100, peak_bytes=700,
                    methods=list(r.METHODS), clocks=[42], decisions_sha=r.sha(folder/"decisions.npz"),
                    grids_sha="8"*64, timing=times(),
                    audit=dict(seed=stream+100000, successful=True, engine=engine))
        write_json(folder/"timing.json", info["timing"])
        write_json(folder/"sealed.json", info)
        seals[str(seed)] = r.sha(folder/"sealed.json")
        info.update(selections_sha=r.sha(folder/"selections.npz"), changed_lanes=0, changed_answers=0)
        write_json(folder/"score.json", info)
    write_json(top/"seals.json", seals)
    return top


def test_seals_and_partial_run_rejection(tmp_path, monkeypatch):
    top = synthetic_replay(tmp_path, monkeypatch)
    result = r.report(tmp_path)
    json.dumps(result, allow_nan=False)
    assert result["primary_pass"] and result["accounting"]["total_gpu_seconds"] == 310
    assert len(result["accounting"]["failed"]) == 1
    path = top/"17/score.json"
    rec = r.read(path)
    write_json(path, dict(rec, seed=53))
    with pytest.raises(ValueError, match="post-seal change"):
        r.report(tmp_path)
    write_json(path, rec)
    write_json(top/"seals.json", {})
    with pytest.raises(ValueError, match="anchor seals"):
        r.report(tmp_path)
    ledger = tmp_path/"allocation.psv"
    ledger.write_text(ledger.read_text().replace("COMPLETED", "RUNNING"))
    with pytest.raises(ValueError, match="unverified"):
        r.report(tmp_path)


def test_paired_draws_and_post_grade_immutability(tmp_path, monkeypatch):
    top = synthetic_replay(tmp_path, monkeypatch)
    path = top/"53"
    info = r.read(path/"score.json")
    audit = info["audit"]
    audit["engine"]["initial_lanes"][1] = list(audit["engine"]["initial_lanes"][0])
    with pytest.raises(ValueError, match="canonical"):
        r.preflight(audit, audit["seed"])
    a = record()
    a["scores"][0, 0, 0, 7] = .125
    np.savez(path/"selections.npz", **a)
    with pytest.raises(ValueError, match="changed selections"):
        r.arrays(path, info)
    info["selections_sha"] = r.sha(path/"selections.npz")
    with pytest.raises(ValueError, match="graded decisions differ"):
        r.arrays(path, info)


def test_inconsistent_drift():
    a = record()
    a["strict"][0, 2, 4] = True
    with pytest.raises(ValueError, match="packing drift"):
        r.check_drift(a, {"changed_lanes": 0, "changed_answers": 0})


@pytest.mark.parametrize("kind", ("solver", "reader", "root", "preflight", "clock", "schema"))
def test_wrong_registered_identity(tmp_path, monkeypatch, kind):
    top = synthetic_replay(tmp_path, monkeypatch)
    path = top/"17"
    sealed = r.read(path/"sealed.json")
    if kind == "solver":
        sealed["solver_sha"]["release"] = sealed["solver_sha"]["other"]
    elif kind == "reader":
        sealed["ema"]["17"] = sealed["ema"]["53"]
    elif kind == "root":
        sealed["root"] += 1
    elif kind == "preflight":
        sealed["audit"]["engine"]["noise_calls"] = 42
    elif kind == "clock":
        sealed["clocks"] = [42, 84]
    else:
        sealed["unexpected"] = True
    # Even a self-consistent set of new hashes cannot change the approved trial.
    write_json(path/"sealed.json", sealed)
    final = r.read(path/"score.json")
    final.update(sealed)
    write_json(path/"score.json", final)
    signatures = r.read(top/"seals.json")
    signatures["17"] = r.sha(path/"sealed.json")
    write_json(top/"seals.json", signatures)
    with pytest.raises(ValueError):
        r.report(tmp_path)


def test_controlled_secondary_decision_is_per_comparison():
    panels = {s: record() for s in r.SEEDS}
    for panel in panels.values():
        for key in r.METRICS:
            panel[key][:, 2] = panel[key][:, 0]
    result = r.analyze(panels, 64)
    assert result["primary_pass"] and result["secondary_eligible"]
    assert result["secondary_pass"] == {"mixed-split": False, "mixed-joint": True}
