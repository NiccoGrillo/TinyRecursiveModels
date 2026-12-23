"""C11 status monitors run from the login node. All files and Slurm rows are synthetic."""
import ast
import json
from pathlib import Path

import pytest

from . import c11_snapshot as s


def write(path, data):
    path.write_text(json.dumps(data))


def seal(run, names):
    (run/"receipts.sha256").write_text("".join(
        s.sha(run/name)+"  "+name+"\n" for name in sorted(names)))


def fit(run, arm, complete):
    code = s.sha(run/"code.txt")
    init = "a"*64
    identity = dict(arm=arm, steps=8000, batch=12, init_seed=110017, shuffle=110053,
                    train=s.TRAIN, code=code, teachers=s.TEACHERS, params=105888,
                    depth=42, stop=39, grad_steps=7, cap=.2)
    teachers = [dict(job=k, seed=seed, weights=v, frozen="e"*64, raw="f"*64, code=s.FOLD_CODE)
                for (k, v), seed in zip(s.TEACHERS.items(), (701, 709, 719, 727))]
    write(run/"config.json", dict(identity=identity, initial=init, teachers=teachers, training_only=True))
    write(run/"audit.json", dict(forward_parity=True, zero_parity=True, frozen=True, rms=.03,
        shifts={"1": .001, "39": .1}, field_grad=.01, gen_grad=.2, initial=init, hidden="/secret"))
    step = 8000 if complete else 1700
    trace = []
    for t in range(100, step+1, 100):
        trace.append(dict(step=t, total=8000, updates=100, rows=1200, fit_seconds=30+.7*t,
                          stage="train", lr=.0001, eta_minutes=11., peak_bytes=23000,
                          by_fold=[[20, 12, 4, 2]]*4, distinct_missed=[18]*4, misses=80,
                          native_rescues=32, rescues=40, gains=16, losses=8, sole=15,
                          sole_lost=3, hard=48, native_hits=4200, hits=4130, changed=320,
                          rms=.03, unchanged=.001, active=3.8, peak_share=.31, between=.012,
                          ordinary=.03, effective=.07, weight=1.2, mass=.16,
                          temperature=5., grad_norm=.1, hidden="/secret"))
    write(run/"trace.json", trace)
    write(run/"progress.json", trace[-1])
    (run/"resume.pt").write_bytes(b"synthetic")
    write(run/"saved.json", dict(step=step//400*400, sha256=s.sha(run/"resume.pt")))
    if not complete:
        return
    (run/"final.pt").write_text("synthetic "+arm)
    paths = {k: s.sha(run/(k+".json")) for k in ("config", "audit", "trace")}
    done = dict(job=run.name, step=step, arm=arm, ema="b"*64, weights=s.sha(run/"final.pt"),
                schedule="c"*64, seconds=trace[-1]["fit_seconds"], elapsed=5900, prior=None, **paths)
    write(run/"done.json", done)
    seal(run, s.FIT_FILES)
    return dict(job=run.name, arm=arm, source=s.sha(run/"receipts.sha256"), weights=done["weights"],
                ema=done["ema"], initial=init, schedule=done["schedule"], config=done["config"],
                steps=step, params=105888, code=code, seconds=done["seconds"])


def score(run, fits, complete):
    write(run/"progress.json", dict(stage="predict", step=280, total=567, eta_minutes=45.))
    if not complete:
        return
    sealed = dict(job=run.name, fits=fits, code=s.sha(run/"code.txt"), private="/secret")
    write(run/"sealed.json", sealed)
    (run/"outcomes.npz").write_bytes(b"synthetic")
    (run/"bank-17-1.npz").write_bytes(b"synthetic bank")
    write(run/"aggregate.json", dict(deployment=sealed, sealed=s.sha(run/"sealed.json"),
                                    outcomes=s.sha(run/"outcomes.npz")))
    write(run/"progress.json", dict(stage="complete", step=1, total=1))
    seal(run, s.SCORE_FILES | {"bank-17-1.npz"})


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path/"c11"
    monkeypatch.setattr(s, "ROOT", root)
    for tag in ("c11fit1", "c11score1"):
        stage = root/"src"/tag
        stage.mkdir(parents=True)
        (stage/"hashes.txt").write_text(tag)
    (root/"src/c11score1/fit.txt").write_text("c11fit1")

    def make(states=("COMPLETED",)*5):
        raw, ledger, calls, fits = [], [], [], []
        for i, (arm, state) in enumerate(zip(s.ARMS+("score",), states), 1):
            final = arm == "score"
            tag = "c11score1" if final else "c11fit1"
            parent, limit = ("1:2:3:4", 300) if final else (s.PARENTS, 540)
            ledger.append(f"{i} {tag} {arm} {parent} {limit}")
            if state == "UNKNOWN":
                continue
            raw.append(f"{i}|ph-c11-{arm}|{state}|987|{limit}|09:41|10:05|0:0")
            if state == "PENDING":
                continue
            run = root/"jobs"/str(i)
            run.mkdir(parents=True)
            (run/"code.txt").write_text(tag)
            if final:
                score(run, fits, state == "COMPLETED")
            else:
                fits.append(fit(run, arm, state == "COMPLETED"))
        (root/"requests.txt").write_text("\n".join(ledger))

        def accounting(command, universal_newlines):
            calls.append(command)
            assert command[:4] == ["sacct", "-X", "-n", "-P"] and universal_newlines
            return "\n".join(raw)
        monkeypatch.setattr(s.subprocess, "check_output", accounting)
        return root/"jobs", calls
    return make


def test_standalone_python36():
    tree = ast.parse(Path(s.__file__).read_text(), feature_version=(3, 6))
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree))
    assert all(a.name not in ("torch", "numpy") for n in ast.walk(tree)
               if isinstance(n, ast.Import) for a in n.names)


def test_matches_training_identity():
    from . import c11_train
    assert s.TEACHERS == c11_train.TEACHERS
    assert (s.STEPS, s.PARAMS, s.BATCH) == (c11_train.STEPS, c11_train.PARAMS, c11_train.BATCH)
    assert s.FOLD_CODE == s.sha(Path(s.__file__).parent/"evidence/fold1.sha256")


def test_verified_results_and_redaction(study):
    root, calls = study()
    result = s.snapshot()
    assert len(calls) == 1 and "1,2,3,4,5" in calls[0]
    raw = json.dumps(result, allow_nan=False)
    assert len(raw) < 20000 and "/secret" not in raw and str(root) not in raw
    assert result["budget"] == dict(active_requests=0, elapsed_gpu_hours=round(987*5/3600, 4),
                                    requested_max_hours=41., outstanding_max_hours=0.)
    jobs = result["jobs"]
    assert [j.get("error") for j in jobs] == [None]*5
    assert all(j["verified"] and j["stage"] == "complete" and j["eta_minutes"] is None for j in jobs)
    for j in jobs[:4]:
        run = root/j["id"]
        assert j["checkpoint_step"] == j["target"] == j["step"] == j["total"] == 8000
        assert j["weights"] == s.sha(run/"final.pt") and j["initial"] == "a"*64
        assert j["config"] == s.sha(run/"config.json") and j["schedule"] == "c"*64
        assert j["field_grad"] == .01 and j["initial_shifts"] == [.001, .1]
    assert jobs[-1]["aggregate"] == s.sha(root/"5/aggregate.json")
    assert jobs[-1]["sealed"] == s.sha(root/"5/sealed.json")


def test_training_status_queue_and_accounting_lag(study):
    study(["PENDING", "RUNNING", "CANCELLED by 123", "UNKNOWN", "PENDING"])
    result = s.snapshot()
    a, b, stopped, lag, ev = result["jobs"]
    assert a["stage"] == ev["stage"] == "queued" and a["step"] == 0
    assert b["step"] == 1700 and b["checkpoint_step"] == 1600 and b["end"] is None
    assert b["grad_norm"] == .1 and b["loss"] == b["effective"] == .07 and b["changed"] == 320
    assert b["misses"] == 80 and b["rms"] == .03 and b["distinct_missed"] == [18]*4
    assert b["eta_minutes"] == pytest.approx((8000-1700)*.7/60)
    assert b["warmup_exact"] == dict(through_step=400, visits_per_fold=1200,
        teachers=list(s.TEACHERS), fields=["misses","hard","gains","losses"],
        by_fold=[[80,48,16,8]]*4)
    assert stopped["state"] == "CANCELLED" and stopped["end"] == "10:05"
    assert lag["state"] == "UNKNOWN" and not lag["verified"]
    assert result["budget"]["active_requests"] == 4


def test_scoring_progress(study):
    study(["COMPLETED"]*4 + ["RUNNING"])
    j = s.snapshot()["jobs"][-1]
    assert (j["stage"], j["total"], j["step"], j["eta_minutes"]) == ("predict", 567, 280, 45.)
    assert not j["verified"] and j["aggregate"] is None


@pytest.mark.parametrize("kind", ["source", "weight", "config", "gradient", "ema", "checkpoint",
                                  "lost", "fold", "trace", "receipt", "symlink", "path"])
def test_bad_training_never_authorizes_score(study, kind):
    root, _ = study()
    run = root/"2"
    if kind == "source":
        (run/"code.txt").write_text("other")
    elif kind == "weight":
        (run/"final.pt").write_bytes(b"changed")
    elif kind == "config":
        data = s.read(run/"config.json")
        data["teachers"][0]["weights"] = "0"*64
        write(run/"config.json", data)
    elif kind == "gradient":
        data = s.read(run/"audit.json")
        data["field_grad"] = 0
        write(run/"audit.json", data)
    elif kind == "ema":
        data = s.read(run/"done.json")
        data["ema"] = data["schedule"] = "a"*64
        write(run/"done.json", data)
    elif kind == "checkpoint":
        (run/"resume.pt").write_bytes(b"update")
    elif kind in ("lost", "fold"):
        data = s.read(run/"progress.json")
        if kind == "lost":
            data["losses"] += 1
        else:
            data["by_fold"][0][2] += 1
        write(run/"progress.json", data)
    elif kind == "trace":
        write(run/"trace.json", s.read(run/"trace.json")[1:])
    elif kind == "symlink":
        (run/"copy").symlink_to(run/"audit.json")
    if kind == "receipt":
        seal(run, s.FIT_FILES - {"saved.json"})
    elif kind == "path":
        seal(run, s.FIT_FILES | {"../1/audit.json"})
    elif kind == "symlink":
        seal(run, s.FIT_FILES | {"copy"})
    else:
        seal(run, s.FIT_FILES)
    result = s.snapshot()
    assert [j["verified"] for j in result["jobs"]] == [True, False, True, True, False]
    assert "error" in result["jobs"][1] and str(root) not in json.dumps(result)


@pytest.mark.parametrize("kind", ["bank", "missing", "outcomes", "fit", "duplicate"])
def test_score_requires_all_data_and_parent_receipts(study, kind):
    root, _ = study()
    run = root/"5"
    if kind == "bank":
        (run/"bank-17-1.npz").write_bytes(b"tampered")
    elif kind == "missing":
        seal(run, s.SCORE_FILES)
    elif kind == "outcomes":
        (run/"outcomes.npz").write_bytes(b"tampered")
        seal(run, s.SCORE_FILES | {"bank-17-1.npz"})
    elif kind == "fit":
        data = s.read(run/"sealed.json")
        data["fits"][0]["source"] = "0"*64
        score(run, data["fits"], True)
    else:
        with (run/"receipts.sha256").open("a") as out:
            out.write(s.sha(run/"code.txt")+"  code.txt\n")
    result = s.snapshot()
    assert [j["verified"] for j in result["jobs"]] == [True]*4+[False]
    assert result["jobs"][-1]["aggregate"] is None and "error" in result["jobs"][-1]


def test_bad_tag_or_duplicate_never_reaches_scheduler(study):
    root, calls = study()
    ledger = root.parent/"requests.txt"
    raw = ledger.read_text()
    for text in (raw.replace("c11fit1", "../c11fit1"), raw+"\n"+raw):
        ledger.write_text(text)
        with pytest.raises(s.Invalid):
            s.snapshot()
    assert not calls


def test_score_parent_order(study):
    root, _ = study()
    ledger = root.parent/"requests.txt"
    ledger.write_text(ledger.read_text().replace("1:2:3:4", "1:2:4:3"))
    assert s.snapshot()["jobs"][-1]["error"] == "wrong score parents"
