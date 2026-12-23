"""All inputs are synthetic, including the mocked Slurm records."""
import ast
import json
from pathlib import Path

import pytest

from . import c10_snapshot as snap


def write(folder, name, obj):
    (folder/name).write_text(json.dumps(obj))


def seal(run, names):
    (run/"receipts.sha256").write_text("".join(
        snap.sha(run/name)+"  "+name+"\n" for name in sorted(names)))


def fit(run, arm, complete):
    info = dict(identity=dict(arm=arm,seed=17,init_seed=1017017,train=snap.TRAIN,
                anchor=snap.ANCHOR,status=snap.STATUS,solver=snap.EXPORT,
                rows=64,steps=50000,interval=5000,code=snap.sha(run/"code.txt")),
                job=run.name,initial="a"*64,training_only=True,
                parameters=dict(native=1773064,total=1820040,extra=46976),
                anchors={str(k):"b"*64 for k in snap.STAGES})
    write(run,"c10.json",info)
    write(run,"gradients.json",{str(i):.1 for i in range(15)})
    step = 50000 if complete else 12300
    write(run,"progress.json",dict(step=step,total_steps=50000,seed=17,loss=.23,
          lr=.001,grad_norm=.2,window=100,fit_seconds=step*.18+50,
          halted=[215,213,218,191],solved=[52,44,55,43],codes={"between_codes":.4},
          anchor_step=50000 if complete else 15000,eta_minutes=21.5,updates_per_s=5.1,
          peak_bytes=52000,sensitive="/private/hidden"))
    (run/"metrics.jsonl").write_text(json.dumps(dict(step=step-1000,fit_seconds=(step-1000)*.18+50))+"\n")
    checks = {}
    for k in snap.STAGES:
        if k<=step:
            p = run/f"gen-{k}.pt"
            p.write_bytes(b"synthetic model")
            checks[str(k)] = dict(sha=snap.sha(p),anchor="d"*64,ema="e"*64)
    write(run,"checkpoints.json",checks)
    if complete:
        (run/"optimizer.pt").write_bytes(b"test")
        write(run,"done.json",dict(**info,step=50000,checkpoints=checks,
                                   progress=snap.sha(run/"progress.json"),
                                   gradient=snap.sha(run/"gradients.json")))
        seal(run,snap.FIT_FILES)


@pytest.fixture
def study(tmp_path,monkeypatch):
    root = tmp_path/"c10"
    monkeypatch.setattr(snap,"ROOT",root)
    for tag in ("c10fit1","c10score1"):
        stage = root/"src"/tag
        stage.mkdir(parents=True)
        (stage/"hashes.txt").write_text(tag)
    (root/"src/c10score1/fit.txt").write_text("c10fit1")
    ledger = []
    calls = []

    def make(states):
        raw = []
        for j,(arm,state) in enumerate(zip(snap.ARMS+("score",),states),1):
            score = arm=="score"
            tag = "c10score1" if score else "c10fit1"
            limit, parent = (240,"1:2:3:4") if score else (540,snap.ANCHOR)
            ledger.append(f"{j} {tag} {arm} {parent} {limit}")
            if state=="UNKNOWN":
                continue
            raw.append(f"{j}|ph-c10-{arm}|{state}|325|{limit}|09:41|10:05|0:0")
            if state=="PENDING":
                continue
            run = root/"jobs"/str(j)
            run.mkdir(parents=True)
            (run/"code.txt").write_text(tag)
            if score:
                write(run,"progress.json",dict(stage="predict",step=7,total=12,eta_minutes=5.2))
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
    assert result["budget"]==dict(active_requests=0,elapsed_gpu_hours=round(5*325/3600,4),
                                  requested_max_hours=40.,outstanding_max_hours=0.)
    assert all(j["verified"] and j["stage"]=="complete" for j in result["jobs"])
    for j in result["jobs"][:4]:
        assert j["step"]==j["target"]==j["checkpoint_step"]==50000
        assert j["weights"]==snap.sha(root/j["id"]/"gen-50000.pt") and j["eta_minutes"] is None
        assert j["seed"]==17 and j["parent"]==snap.ANCHOR
        assert j["first_gradient_range"]==[.1,.1]
        assert j["final_anchor"]=="d"*64 and j["ema"]=="e"*64
    score = result["jobs"][-1]
    assert score["aggregate"]==snap.sha(root/"5/aggregate.json")
    assert score["sealed"]==snap.sha(root/"5/sealed.json")


def test_distinct_progress_states_and_accounting_lag(study):
    study(["PENDING","RUNNING","CANCELLED by 999","UNKNOWN","PENDING"])
    pending,active,stopped,lagged,score = snap.snapshot()["jobs"]
    assert pending["stage"]==score["stage"]=="queued" and pending["step"]==0
    assert active["step"]==12300 and active["checkpoint_step"]==10000
    assert active["latest_checkpoint"]["ema"]=="e"*64
    assert active["loss"]==.23 and active["eta_minutes"]==pytest.approx(.18*(50000-12300)/60) and active["end"] is None
    assert stopped["state"]=="CANCELLED" and stopped["end"]=="10:05" and stopped["eta_minutes"] is None
    assert lagged["state"]=="UNKNOWN" and not lagged["verified"]


def test_scoring_progress(study):
    study(["COMPLETED"]*4+["RUNNING"])
    j = snap.snapshot()["jobs"][-1]
    assert (j["stage"],j["step"],j["total"],j["eta_minutes"])==("predict",7,12,5.2)
    assert not j["verified"] and j["aggregate"] is None


@pytest.mark.parametrize("kind",["wrong_arm","gradient","model","ema","source","missing"])
def test_failed_receipt_does_not_hide_other_arms(study,kind):
    root,_ = study(["COMPLETED"]*5)
    run = root/"3"
    if kind=="wrong_arm":
        info=snap.read(run/"c10.json")
        info["identity"]["arm"]="board"
        write(run,"c10.json",info)
    elif kind=="gradient":
        write(run,"gradients.json",{"wrong":0})
    elif kind=="model":
        (run/"gen-15000.pt").write_bytes(b"replaced")
        seal(run,snap.FIT_FILES)
    elif kind=="ema":
        done=snap.read(run/"done.json")
        done["checkpoints"]["50000"]["ema"]=None
        write(run,"done.json",done)
        seal(run,snap.FIT_FILES)
    elif kind=="source":
        (run/"code.txt").write_text("wrong")
    else:
        (run/"receipts.sha256").write_text(snap.sha(run/"code.txt")+"  code.txt\n")
    result = snap.snapshot()
    assert [j["verified"] for j in result["jobs"]]==[True,True,False,True,False]
    assert "error" in result["jobs"][2] and str(root) not in json.dumps(result)


def test_parent_order(study):
    root,_ = study(["COMPLETED"]*5)
    ledger = root.parent/"requests.txt"
    ledger.write_text(ledger.read_text().replace("board 9772335","board 17")
                      .replace("1:2:3:4","1:3:2:4"))
    jobs = snap.snapshot()["jobs"]
    assert jobs[1]["error"] == "wrong fit request"
    assert jobs[4]["error"] == "wrong score parents"
