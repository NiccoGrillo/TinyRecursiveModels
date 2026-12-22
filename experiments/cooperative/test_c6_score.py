"""Synthetic C6 archives, split identities and decision boundaries. No model calls."""
import json
from pathlib import Path

import numpy as np
import pytest

from . import c6_score as s
from .test_c5_score import hashed, layout, predictions, write


def setup_models(root):
    code, releases = {}, {}
    for name in ("C6_MINE.md", "C6_LOCK.md"):
        (root/name).write_text(name)
    for tag, name in (("m1", "c6_mine.py"), ("t1", "c6_train.py"), ("v1", "c6_evaluate.py")):
        code[name] = hashed(name)
        files = {**code, "C6_MINE.md": s.digest(root/"C6_MINE.md"), "generate.cpp": s.pool.SOURCE}
        if tag != "m1":
            files["C6_LOCK.md"] = s.digest(root/"C6_LOCK.md")
        releases[tag] = root/(tag+".sha256")
        releases[tag].write_text("".join(f"{h}  {k}\n" for k, h in files.items()))

    tables, shards = {}, []
    mining = s.digest(releases["m1"])
    for i in range(4):
        p = root/"jobs"/str(100+i)
        p.mkdir(parents=True)
        (p/"code.txt").write_bytes(releases["m1"].read_bytes())
        tables[f"train-{i}"] = dict(seed=s.pool.OFFSET+i, rows=s.pool.ROWS,
            excludes=s.pool.PREVIOUS + s.pool.ROWS*i, encoded_sha256=hashed(p.name),
            manifest_sha=hashed("manifest"+p.name))
        sh = dict(job=p.name, shard=i, code=mining, input_sha=hashed(p.name),
                  manifest_sha=hashed("manifest"+p.name), sha256=hashed("bank"+p.name),
                  progress_sha=hashed("progress"+p.name), rows=s.pool.ROWS,
                  original_failed=100, misses=60, covered=512, controls=512, retried=612)
        sh["done_sha"] = write(p/"done.json", dict(**sh, seed=17, seconds=100,
                                                    source=s.SOURCE, private=s.RETRY))
        shards.append(sh)
    previous = dict(layouts=s.pool.PREVIOUS, generator=s.pool.SOURCE, c5=s.pool.C5)
    train = write(root/"c6_training.json", dict(d4_disjoint=True, tables=tables, previous=previous))
    bank = dict(training_sha=train, code=mining, source=s.SOURCE, private=s.RETRY, shards=shards,
                retained=4*572, rows=4*s.pool.ROWS, misses=240, covered=2048, original_failed=400)
    fits = {}
    for i, arm in enumerate(s.TRAINED):
        p = root/"jobs"/str(200+i)
        p.mkdir()
        (p/"code.txt").write_bytes(releases["t1"].read_bytes())
        same = dict(arm=arm, seed=17, bank=[row["job"] for row in shards],
                    bank_sha=write(p/"bank.json", bank), code=s.digest(p/"code.txt"), gain=.0625)
        cfg = write(p/"config.json", dict(**same, release=s.RELEASE, steps=3600, initial=hashed("init"),
                                          training_sha=train, batch=8, peak_rate=.00035, ema=.995))
        done = write(p/"done.json", dict(**same, config=cfg, job=p.name, sha256=hashed(arm), step=3600))
        fits[arm] = dict(job=p.name, code=same["code"], step=3600, checkpoint=hashed(arm),
                         done=done, gain=same["gain"])
    return code, dict(fits=fits, source_solver=s.SOURCE, retry_solver=s.RETRY,
                      release=s.RELEASE, reader=s.READER)


def archive(split, i):
    data = predictions(i*16)
    data["methods"] = np.array(s.METHODS)
    data["draws"] = np.array([s.fresh.draws(split, 17, i)], np.int64)
    data["gate"] = np.tile(np.array([.5, 0., 1.], np.float32), (16, 1))
    return data


def seal(folder):
    return write(folder/"sealed.json", dict(frozen=s.digest(folder/"frozen.json"),
                 timing=s.digest(folder/"timing.json"), predictions=s.digest(folder/"predictions.npz"),
                 inference_only=True, protected_parity=True, replay_parity=True, closed_parity=True))


@pytest.fixture
def trial(tmp_path, monkeypatch, request):
    root = tmp_path/"cooperative"
    root.mkdir()
    (tmp_path/"robustness").mkdir()
    (tmp_path/"robustness"/"maze_verify.py").write_text("synthetic")
    split = getattr(request, "param", "confirm")
    monkeypatch.setitem(s.pool.FIXED, split, (s.pool.FIXED[split][0], 32))
    monkeypatch.setattr(s, "EVIDENCE", root)
    monkeypatch.setattr(s, "HERE", root)
    code, models = setup_models(root)
    pairs = [layout(i) for i in range(32)]
    (root/"test.csv").write_text("source,question,answer,rating\n"+"".join(
        f",{q},{a},124\n" for q, a in pairs))
    (root/"questions.bin").write_bytes("".join(q for q, _ in pairs).encode())
    excludes = s.pool.PREVIOUS+4*s.pool.ROWS+(s.pool.FIXED["dev"][1] if split=="confirm" else 0)
    meta = dict(split=split, test=dict(rows=32, seed=s.pool.FIXED[split][0], excludes=excludes,
                sha256=s.digest(root/"test.csv")), d4_disjoint=True, training_sha=s.digest(root/"c6_training.json"),
                questions_sha256=s.digest(root/"questions.bin"), draws=s.fresh.draw_manifest(split),
                tie_order="DLRU", code={"c6_fresh.py": s.digest(Path(s.fresh.__file__))})
    fresh_sha = write(root/"fresh.json", meta)
    write(root/f"c6_{split}.json", meta)
    runs = []
    for i in range(2):
        p = root/str(300+i)
        p.mkdir()
        write(p/"frozen.json", dict(job=p.name, seed=17, shard=i, shards=2, gpu="GH200", torch="synthetic",
              n=16, batch=16, start=i*16, stop=(i+1)*16, methods=list(s.METHODS), code=code, models=models,
              steps=336, depth=84, shared_steps=966, cohort=fresh_sha, questions=meta["questions_sha256"],
              test=meta["test"]["sha256"], schedule=meta["draws"], diagnostic=list(s.SENSITIVITY),
              split=split, gate_arms=list(s.TRAINED), timed_batches=1, timing=s.TIMING))
        write(p/"timing.json", {k: dict(seconds=[.16], peak_bytes=[900], extra_bytes=[300], ms=10.)
                               for k in s.METHODS})
        np.savez_compressed(p/"predictions.npz", **archive(split, i))
        runs.append([p, seal(p)])
    return root, fresh_sha, runs, root


@pytest.mark.parametrize("trial", ["dev", "confirm"], indirect=True)
def test_complete_offline_replay(trial):
    trial[2].reverse()
    result = s.score(*trial)
    assert str(trial[0]) not in json.dumps(result, allow_nan=False)
    assert result["verified"] and result["opportunity"]["hits"] == 28
    assert result["methods"]["full"]["exact"]["hits"] == 24
    assert result["methods"]["full"]["vs_seven"] == dict(gains=24, harms=0)
    assert result["methods"]["all_adapted"]["returned"]["hits"] == 30
    assert result["gates"]["full"]["release_failure"]["gains"] == 24
    assert result["gates"]["full"]["release_success"]["mean"] is None
    assert result["gates"]["private"]["opportunity"]["closed"] == 28
    assert result["gates"]["private"]["opportunity"]["closed_pct"] == 100
    assert result["decision"]["rescue_and_return_criteria_met"]
    assert result["gates"]["full"]["opportunity"]["by_opening"]["partial"]["gains"] == 24
    assert result["decision"]["development_screen_passed"] == (result["split"] == "dev")
    assert result["decision"]["confirmation_criteria_passed"] == (result["split"] == "confirm")
    assert result["decision"]["second_seed_required"]
    assert result["decision"]["gate_value_passed"] == (result["split"] == "confirm")
    assert result["timing"]["full"]["ms_per_layout"] == 10
    assert result["timing"]["ungated"]["measured_depth"] == 126
    assert result["timing"]["all_adapted"]["logical_depth"] == 42
    assert "standard" not in json.dumps(result)


@pytest.mark.parametrize("field,value,message", [
    ("gate", 0, "closed gate"), ("gate", np.nan, "invalid intervention gate"),
    ("gate", 1.01, "invalid intervention gate"), ("draws", 13, "draws"),
    ("indices", 9, "layout order"), ("score", 9, "protected scores")])
def test_bad_header_before_label_access(trial, field, value, message):
    p = trial[2][1][0]
    data = archive("confirm", 1)
    data[field].flat[0] = value
    np.savez_compressed(p/"predictions.npz", **data)
    trial[2][1][1] = seal(p)
    (trial[0]/"test.csv").unlink()
    with pytest.raises(ValueError, match=message):
        s.score(*trial)


def test_seals_and_mining_provenance(trial):
    root, sha, runs, _ = trial
    (root/"test.csv").unlink()
    with pytest.raises(ValueError, match="coverage"):
        s.score(root, sha, runs[:1], root)
    with pytest.raises(ValueError, match="shard"):
        s.score(root, sha, [runs[0], runs[0]], root)
    with pytest.raises(ValueError, match="changed seal"):
        s.score(root, sha, [runs[0], (runs[1][0], hashed("other"))], root)
    (root/"jobs"/"101"/"done.json").write_text("{}")
    with pytest.raises(ValueError, match="mining receipt"):
        s.score(*trial)


def test_decision_sequence_and_net_return():
    team = np.zeros((40, 7), bool)
    gate = np.ones((40, 3), np.float32)
    result = np.zeros((40, len(s.METHODS), 4), bool)
    def summary():
        return s.summarize(team, result, team[:, 0], gate, "confirm")
    result[:19, 0] = True
    assert not summary()["decision"]["tests"]["private"]["tested_in_sequence"]
    result[19, 0] = True
    result[:20, 2] = True
    out = summary()["decision"]
    assert out["confirmation_criteria_passed"] and not out["gate_value_passed"]
    result[:20, 0, 0] = False
    result[:20, 0, 3] = False
    assert not summary()["decision"]["confirmation_criteria_passed"]
    result[20:23, s.METHODS.index("release")] = True
    assert summary()["gates"]["full"]["release_success"]["losses"] == 3
    team[:] = True
    result[:, :, 1] = True
    no = summary()
    assert not no["decision"]["primary_passed"]
    assert no["gates"]["full"]["opportunity"]["mean"] is None
