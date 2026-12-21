"""Synthetic layouts, fake receipts and offline arrays only."""
import hashlib
import json

import numpy as np
import pytest

from . import c5_score as s
from .test_fresh import example


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))
    return s.digest(path)


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def setup_models(root):
    code = {}
    releases = {}
    for tag, name in (("h2", "c5_bank.py"), ("f3", "c5_train.py"), ("j4", "c5_evaluate.py")):
        code[name] = s.digest(s.HERE/name)
        releases[tag] = root/(tag+".sha256")
        files = {**code, "LOCK.md": s.digest(s.HERE/"C5_LOCK.md")}
        releases[tag].write_text("".join(f"{h}  {k}\n" for k, h in files.items()))
    bank = root/"jobs"/"100"
    bank.mkdir(parents=True)
    (bank/"code.txt").write_bytes(releases["h2"].read_bytes())
    write(bank/"done.json", dict(job=bank.name, seed=17, groups=[1519, 1536, 1536],
          sha256=hashed("bank"), draws=2, private_job=s.RETRY[0], code=s.digest(bank/"code.txt"),
          training_origin=dict(solver=s.SOURCE)))
    fits = {}
    for i, arm in enumerate(s.TRAINED):
        p = root/"jobs"/str(200+i)
        p.mkdir()
        (p/"code.txt").write_bytes(releases["f3"].read_bytes())
        same = dict(arm=arm, seed=17, bank="100", bank_sha=hashed("bank"),
                    code=s.digest(p/"code.txt"), gain=.0625)
        cfg = write(p/"config.json", dict(**same, release=s.RELEASE, steps=3600, initial=hashed("init"),
                                          batch=8, peak_rate=.00035, ema=.995))
        done = write(p/"done.json", dict(**same, config=cfg, job=p.name, sha256=hashed(arm), step=3600))
        fits[arm] = dict(job=p.name, code=same["code"], step=3600, checkpoint=hashed(arm),
                         done=done, gain=same["gain"])
    return code, dict(fits=fits, source_solver=s.SOURCE, retry_solver=s.RETRY,
                      release=s.RELEASE, reader=s.READER)


def layout(index):
    q, y = map(list, example(True))
    for bit in range(5):
        if index & (1 << bit):
            q[820+2*bit] = y[820+2*bit] = " "
    return "".join(q), "".join(y)


def predictions(start):
    n, m = 16, len(s.METHODS)
    indices = np.arange(start, start+n, dtype=np.int64)
    q, y = [np.frombuffer("".join(v).encode().translate(s.TOKENS), np.uint8).reshape(n, 900)
            for v in zip(*(layout(i) for i in indices))]
    grids = np.repeat(q[:, None], 24, axis=1)
    protected, slot, adapted = np.split(grids, [7, 16], axis=1)
    score = np.zeros((n, m, 8), np.float32)
    for i, k in enumerate(indices):
        if k < 4:
            protected[i, 0] = y[i]
            score[i, :-1, 0] = 1
        if 4 <= k < 28:
            slot[i, 0] = y[i]
            score[i, 0, 7] = 2
            if k < 8:  # an alternate strict shortest path
                slot[i, 0, 1], slot[i, 0, 30] = 5, 2
        if k < 30:
            adapted[i, 1] = y[i]
            score[i, -1, 1] = 3
    panel = np.concatenate((np.repeat(protected[:, None], m-1, axis=1), slot[:, :, None]), 2)
    panel = np.concatenate((panel, adapted[:, None]), 1)
    identical = (panel[:, :, :, None] == panel[:, :, None]).all(-1)
    keep = ~np.tril(identical, -1).any(-1)
    choice = np.where(keep, score, -np.inf).argmax(-1).astype(np.uint8)
    return dict(protected=protected, slot=slot, adapted=adapted, indices=indices,
                methods=np.array(s.METHODS), draws=np.array([s.fresh.draws(17, start//16)], np.int64),
                score=score, keep=keep, choice=choice)


def reseal(p):
    return write(p/"sealed.json", dict(frozen=s.digest(p/"frozen.json"), timing=s.digest(p/"timing.json"),
                 predictions=s.digest(p/"predictions.npz"), inference_only=True,
                 protected_parity=True, replay_parity=True))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path
    for module in (s, s.fresh):
        monkeypatch.setattr(module, "COUNT", 32)
    monkeypatch.setattr(s, "EVIDENCE", root)
    monkeypatch.setattr(s, "REGISTERED", root/"fresh.json")
    pairs = [layout(i) for i in range(32)]
    (root/"test.csv").write_text("source,question,answer,rating\n"+"".join(
        f",{q},{a},124\n" for q, a in pairs))
    (root/"questions.bin").write_bytes("".join(q for q, _ in pairs).encode())
    meta = dict(test=dict(rows=32, seed=s.fresh.SEED, sha256=s.digest(root/"test.csv")),
                d4_disjoint=True, questions_sha256=s.digest(root/"questions.bin"),
                draws=s.fresh.draw_manifest(), tie_order="DLRU",
                previous={s.fresh.C3: [s.fresh.c3.COUNT, s.fresh.C3_SHA]},
                code={"c5_fresh.py": s.digest(s.HERE/"c5_fresh.py")})
    fresh_sha = write(s.REGISTERED, meta)
    code, models = setup_models(root)
    runs = []
    for i in range(2):
        p = root/str(300+i)
        p.mkdir()
        write(p/"frozen.json", dict(job=p.name, seed=17, shard=i, shards=2, gpu="GH200", torch="synthetic",
              n=16, batch=16, start=i*16, stop=(i+1)*16, methods=list(s.METHODS), code=code, models=models,
              steps=336, depth=84, shared_steps=966, cohort=fresh_sha, questions=meta["questions_sha256"],
              test=meta["test"]["sha256"], schedule=meta["draws"], diagnostic=list(s.SENSITIVITY),
              timed_batches=1, timing=s.TIMING))
        write(p/"timing.json", {k: dict(seconds=[.16], peak_bytes=[900], extra_bytes=[300], ms=10.)
                               for k in s.METHODS})
        np.savez_compressed(p/"predictions.npz", **predictions(i*16))
        runs.append([p, reseal(p)])
    return root, fresh_sha, runs, root


def test_complete_offline_replay(trial):
    trial[2].reverse()
    result = s.score(*trial)
    assert str(trial[0]) not in json.dumps(result, allow_nan=False)
    assert result["verified"] and result["opportunity"]["hits"] == 28
    assert result["methods"]["full"]["exact"]["hits"] == 24
    assert result["methods"]["full"]["vs_seven"] == dict(gains=24, harms=0)
    assert result["methods"]["all_adapted"]["returned"]["hits"] == 30
    assert result["decision"]["sequence_passed"] and result["decision"]["scaling_veto"]
    assert result["timing"]["full"]["ms_per_layout"] == 10
    assert result["timing"]["all_adapted"]["measured_depth"] == 42
    assert result["timing"]["full"]["measured_depth"] == 126
    assert result["timing"]["full"]["logical_depth"] == 84


def test_verify_every_seal_before_labels(trial):
    root, sha, runs, _ = trial
    (root/"test.csv").unlink()
    with pytest.raises(ValueError, match="coverage"):
        s.score(root, sha, runs[:1], root)
    with pytest.raises(ValueError, match="shard"):
        s.score(root, sha, [runs[0], runs[0]], root)
    (runs[1][0]/"sealed.json").write_text("{}")
    with pytest.raises(ValueError, match="changed seal"):
        s.score(*trial)


@pytest.mark.parametrize("name,reason", [
    ("draws", "draws"), ("indices", "layout order"), ("keep", "duplicate retention"),
    ("choice", "reader choices"), ("slot", "answer token"), ("score", "protected scores")])
def test_corrupt_prediction_resealed(trial, name, reason):
    p = trial[2][1][0]
    data = predictions(16)
    if name == "keep":
        data[name][0, 0, 1] = True
    else:
        data[name].flat[0] = 9
    np.savez_compressed(p/"predictions.npz", **data)
    trial[2][1][1] = reseal(p)
    with pytest.raises(ValueError, match=reason):
        s.score(*trial)


def test_deployment_timing_and_training_receipts(trial):
    root, _, runs, _ = trial
    p = runs[1][0]
    t = s.read(p/"timing.json")
    t["full"]["ms"] = .01
    write(p/"timing.json", t)
    runs[1][1] = reseal(p)
    with pytest.raises(ValueError, match="timing"):
        s.score(*trial)
    (root/"jobs"/"200"/"config.json").write_text("{}")
    with pytest.raises(ValueError, match="fit receipt"):
        s.score(*trial)


def test_wrong_seed_or_changed_fit_across_shards(trial):
    p = trial[2][1][0]
    spec = s.read(p/"frozen.json")
    spec["seed"] = 53
    write(p/"frozen.json", spec)
    trial[2][1][1] = reseal(p)
    with pytest.raises(ValueError, match="protocol"):
        s.score(*trial)
    spec["seed"] = 17
    spec["models"]["fits"]["private"]["checkpoint"] = hashed("changed")
    write(p/"frozen.json", spec)
    trial[2][1][1] = reseal(p)
    with pytest.raises(ValueError, match="changed across shards"):
        s.score(*trial)


def test_private_input_digests(trial):
    cases = trial[0]
    (cases/"test.csv").write_text("wrong")
    with pytest.raises(ValueError, match="withheld table digest"):
        s.score(*trial)
    (cases/"questions.bin").write_bytes(b"#"*32*900)
    with pytest.raises(ValueError, match="question digest"):
        s.score(*trial)


def test_threshold_and_zero_opportunities():
    flags = np.zeros((32, len(s.METHODS), 4), bool)
    shared = np.zeros((32, 7), bool)
    flags[:19, 0] = True
    decision = s.summarize(shared, flags, shared[:, 0])["decision"]
    assert not decision["primary_passed"] and not decision["tests"]["standard"]["tested_in_sequence"]
    shared[:] = True
    flags[:, :, 1] = True
    result = s.summarize(shared, flags, shared[:, 0])
    assert not result["decision"]["primary_passed"]
    assert result["contrasts"]["private"]["conditional_worker"]["change_pp"] is None
