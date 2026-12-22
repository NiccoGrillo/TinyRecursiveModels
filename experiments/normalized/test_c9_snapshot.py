"""All inputs are synthetic, including the mocked Slurm records."""
import ast
import json
from pathlib import Path

import pytest

from . import c9_snapshot as snap


def write(folder, name, obj):
    (folder/name).write_text(json.dumps(obj))


def seal(run, names):
    (run/"receipts.sha256").write_text("".join(
        snap.sha(run/name)+"  "+name+"\n" for name in sorted(names)))


def fit(run, arm, complete):
    split = arm.startswith("split")
    extra = 524288 if split else 0
    grads = {"model.inner.level.energy.layers.%d.%s.%s" % (i,n,w): .1
             for i in range(2) for n in ("self_attn.o_proj","mlp.down_proj")
             for w in (("weight","other") if split else ("weight",))}
    seed = int(arm[5:] if split else arm[4:])
    ident = dict(arm=arm,seed=seed,other_seed=810000+seed,train=snap.TRAIN,
                 schedule="native",split=split,
                 rows=64,steps=50000,code=snap.sha(run/"code.txt"))
    info = dict(identity=ident,job=run.name,training_only=True,first_gradient_norms=grads,
                initial_a="a"*64,initial_b=("b" if split else "a")*64,
                parameters=dict(native=1773064,total=1773064+extra,extra=extra,
                                shared=1773064-extra,per_role=extra))
    write(run,"c9.json",info)
    write(run,"frozen.json",dict(identity=dict(seed=seed,train=snap.TRAIN,preset="train/maze_hard_fast"),
                                 initial_step=0,resume_sha=None,
                                 config=dict(eval_interval_steps=None,checkpoint_path="/private/hidden"),
                                 training_only=True,check_only=False))
    step = 50000 if complete else 12300
    write(run,"progress.json",dict(step=step,total_steps=50000,seed=seed,loss=.23,
                                   halted_train_exact=.8,eta_minutes=21.5,updates_per_s=5.1,
                                   peak_bytes=52000,sensitive="/private/hidden"))
    write(run,"roles.json",dict(step=step,window=100,halted=[210,203],
                                solved=[52,51],not_exported="/private/hidden"))
    (run/"solver.pth").write_bytes(b"synthetic solver")
    (run/"resume.pt").write_bytes(b"synthetic resume")
    (run/"metrics.jsonl").write_text("not parsed")
    last = 50000 if complete else 10000
    status = dict(seed=seed,total_steps=50000,step=last,completed=complete,
                  state="completed" if complete else "checkpointed",
                  checkpoints={str(last):snap.sha(run/"resume.pt")},
                  resume_sha=snap.sha(run/"resume.pt"),frozen_sha=snap.sha(run/"frozen.json"),
                  solver_sha=snap.sha(run/"solver.pth") if complete else None)
    write(run,"status.json",status)
    if complete:
        write(run,"done.json",dict(**info,step=50000,roles=dict(a="c"*64,b=("d" if split else "c")*64),
                                   status=snap.sha(run/"status.json"),solver=status["solver_sha"]))
        seal(run,snap.FIT_FILES)


@pytest.fixture
def study(tmp_path,monkeypatch):
    root = tmp_path/"c9"
    monkeypatch.setattr(snap,"ROOT",root)
    for tag in ("c9fit1","c9score1"):
        stage = root/"src"/tag
        stage.mkdir(parents=True)
        (stage/"hashes.txt").write_text(tag)
    (root/"src/c9score1/fit.txt").write_text("c9fit1")
    ledger = []
    calls = []

    def make(states):
        raw = []
        for j,(arm,state) in enumerate(zip(snap.ARMS+("score",),states),1):
            score = arm=="score"
            tag = "c9score1" if score else "c9fit1"
            limit, parent = (240,"1:2:3:4") if score else (540,str((17,53,107,17)[j-1]))
            ledger.append(f"{j} {tag} {arm} {parent} {limit}")
            if state=="UNKNOWN":
                continue
            raw.append(f"{j}|ph-c9-{arm}|{state}|325|{limit}|09:41|10:05|0:0")
            if state=="PENDING":
                continue
            run = root/"jobs"/str(j)
            run.mkdir(parents=True)
            (run/"code.txt").write_text(tag)
            if score:
                write(run,"progress.json",dict(stage="select",step=7,total=12,eta_minutes=5.2))
                if state=="COMPLETED":
                    write(run,"sealed.json",dict(private="/private/hidden"))
                    write(run,"aggregate.json",dict(score=1))
                    seal(run,snap.SCORE_FILES)
            else:
                fit(run,arm,state=="COMPLETED")
        (root/"requests.txt").write_text("\n".join(ledger))

        def accounting(command, universal_newlines):
            calls.append(command)
            assert command[:4]==["sacct","-X","-n","-P"]
            assert universal_newlines is True
            return "\n".join(raw)
        monkeypatch.setattr(snap.subprocess,"check_output",accounting)
        return root/"jobs", calls
    return make


def test_standard_library_snapshot_and_python36_syntax():
    tree = ast.parse(Path(snap.__file__).read_text(),feature_version=(3,6))
    assert not any(isinstance(n,ast.ImportFrom) and n.level for n in ast.walk(tree))


def test_all_arms_and_score(study):
    root, calls = study(["COMPLETED"]*5)
    result = snap.snapshot()
    assert len(calls)==1 and "1,2,3,4,5" in calls[0]
    assert "/private" not in json.dumps(result,allow_nan=False)
    assert all(j["verified"] and j["stage"]=="complete" for j in result["jobs"])
    for j in result["jobs"][:4]:
        assert j["step"]==j["target"]==j["checkpoint_step"]==50000
        assert j["weights"]==snap.sha(root/j["id"]/"solver.pth") and j["eta_minutes"] is None
        assert j["roles"]==dict(step=50000,window=100,halted=[210,203],solved=[52,51])
        assert j["seed"]==int(j["parent"]) and j["identity"]["schedule"]=="native"
        assert len(j["first_gradient_norms"])==(8 if j["arm"].startswith("split") else 4)
    score = result["jobs"][-1]
    assert score["aggregate"]==snap.sha(root/"5/aggregate.json")
    assert score["sealed"]==snap.sha(root/"5/sealed.json")


def test_distinct_progress_states_and_accounting_lag(study):
    study(["PENDING","RUNNING","CANCELLED by 999","UNKNOWN","PENDING"])
    pending,active,stopped,lagged,score = snap.snapshot()["jobs"]
    assert pending["stage"]==score["stage"]=="queued" and pending["step"]==0
    assert active["step"]==12300 and active["checkpoint_step"]==10000
    assert active["loss"]==.23 and active["eta_minutes"]==21.5 and active["end"] is None
    assert stopped["state"]=="CANCELLED" and stopped["end"]=="10:05" and stopped["eta_minutes"] is None
    assert lagged["state"]=="UNKNOWN" and not lagged["verified"]


def test_scoring_progress(study):
    study(["COMPLETED"]*4+["RUNNING"])
    j = snap.snapshot()["jobs"][-1]
    assert (j["stage"],j["step"],j["total"],j["eta_minutes"])==("select",7,12,5.2)
    assert not j["verified"] and j["aggregate"] is None


@pytest.mark.parametrize("kind",["wrong_arm","gradient","model","roles","source","missing"])
def test_failed_receipt_does_not_hide_other_arms(study,kind):
    root,_ = study(["COMPLETED"]*5)
    run = root/"3"
    if kind in ("wrong_arm","gradient"):
        info = snap.read(run/"c9.json")
        if kind=="wrong_arm":
            info["identity"]["arm"]="tied17"
        else:
            info["first_gradient_norms"].popitem()
        write(run,"c9.json",info)
    elif kind=="model":
        (run/"solver.pth").write_bytes(b"replaced")
        seal(run,snap.FIT_FILES)
    elif kind=="roles":
        done = snap.read(run/"done.json")
        done["roles"]["b"]=done["roles"]["a"]
        write(run,"done.json",done)
        seal(run,snap.FIT_FILES)
    elif kind=="source":
        (run/"code.txt").write_text("wrong")
    else:
        (run/"receipts.sha256").write_text(snap.sha(run/"code.txt")+"  code.txt\n")
    result = snap.snapshot()
    assert [j["verified"] for j in result["jobs"]]==[True,True,False,True,False]
    assert "error" in result["jobs"][2] and str(root) not in json.dumps(result)


@pytest.mark.parametrize("step,window", [(1,1),(100,99),(200,100)])
def test_first_training_windows(study, step, window):
    root, _ = study(["RUNNING"])
    roles = dict(step=step, window=window, halted=[0,32*window], solved=[0,window])
    write(root/"1", "roles.json", roles)
    item, = snap.snapshot()["jobs"]
    assert item["roles"] == roles and item["seed"] == 17


@pytest.mark.parametrize("patch", [
    {"window": 101}, {"step": 13001}, {"solved": [0,204]},
    {"halted": [3201,100]}, {"halted": [212]}, {"solved": [True,20]},
])
def test_bad_training_counts_are_not_exported(study,patch):
    root,_ = study(["PENDING","RUNNING"])
    path = root/"2"
    roles = snap.read(path/"roles.json")
    roles.update(patch)
    write(path, "roles.json", roles)
    _, item = snap.snapshot()["jobs"]
    assert item["seed"] == 53 and item["error"] == "invalid role diagnostics"
    assert "roles" not in item and not item["verified"]


def test_native_schedules_and_parent_order(study):
    root,_ = study(["COMPLETED"]*5)
    ledger = root.parent/"requests.txt"
    ledger.write_text(ledger.read_text().replace("split53 53","split53 17")
                      .replace("1:2:3:4","1:3:2:4"))
    info = snap.read(root/"3/c9.json")
    info["identity"]["schedule"] = "paired"
    write(root/"3","c9.json",info)
    jobs = snap.snapshot()["jobs"]
    assert [j["verified"] for j in jobs] == [True,False,False,True,False]
    assert jobs[1]["error"] == "wrong fit request"
    assert jobs[2]["error"] == "fit identity mismatch"
    assert jobs[4]["error"] == "wrong score parents"
