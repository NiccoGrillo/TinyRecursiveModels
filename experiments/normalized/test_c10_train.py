"""C10 checkpoint, curriculum, packaging and dispatcher tests. No training or cluster calls."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest
import torch

from . import c10_train as t


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"


def test_anchor_and_curriculum_are_common_across_arms():
    receipt = json.loads((EVIDENCE/"c9_results.json").read_text())
    anchor = receipt["deployment"]["anchors"][0]["original"]
    assert anchor == dict(job=t.ANCHOR, seed=t.SEED, solver=t.EXPORT, status=t.STATUS)
    assert t.ARMS == ("static", "board", "codes", "slots")
    code = t.sha(EVIDENCE/"c10fit1.sha256")
    for arm in t.ARMS:
        assert t.identity(arm, code) == dict(
            arm=arm, seed=17, init_seed=1017017, train=t.solver.TRAIN_SHA, anchor="9772335",
            solver=anchor["solver"], status=anchor["status"], code=code,
            steps=50000, interval=5000, rows=64)
    with pytest.raises(ValueError, match="unregistered"):
        t.identity("other", code)
    assert tuple(range(t.INTERVAL,t.STEPS+1,t.INTERVAL)) == t.contrast.STEPS
    assert t.rate(1) == pytest.approx(3e-4/500)
    assert t.rate(500) == pytest.approx(3e-4)
    assert t.rate(t.STEPS) == pytest.approx(3e-5)
    assert t.rate(5000) > t.rate(5001) > t.rate(10000) > t.rate(10001)
    for step in (0,t.STEPS+1):
        with pytest.raises(ValueError):
            t.rate(step)


def test_generator_excluded_from_all_native_copies():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(t.INIT_SEED)
        gen = t.c10_model.Generator("slots")
        # A synthetic set of the correct tensor count and total size.
        head = torch.nn.Module()
        head.native = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(1773064-14))] +
            [torch.nn.Parameter(torch.zeros(1)) for _ in range(14)])
        head.generator = gen
        native = t.native_weights(head,gen)
        assert {id(p) for p in native.values()} == {id(p) for p in head.native}
        initial = t.digest(gen.state_dict())
        weights = {k:torch.full_like(v,.125) for k,v in native.items()}
        assert t.assign(native,weights) == t.digest(dict(reversed(list(weights.items()))))
        assert all(p.requires_grad and torch.equal(p,weights[k]) for k,p in native.items())
        assert t.digest(gen.state_dict()) == initial
        head.stray = torch.nn.Parameter(torch.ones(1))
        with pytest.raises(ValueError, match="structure changed"):
            t.native_weights(head,gen)


@pytest.mark.parametrize("weights", [
    {"wrong":torch.ones(2)}, {"p":torch.ones(3)}, {"p":torch.ones(2).double()},
    {"p":torch.tensor([0.,float("nan")])}, {"p":torch.tensor([float("inf"),1.])}])
def test_reject_wrong_or_nonfinite_anchor(weights):
    with pytest.raises(ValueError, match="key mismatch|anchor structure"):
        t.assign({"p":torch.zeros(2)},weights)


def test_anchor_authentication_precedes_loading_and_final_export_must_match(tmp_path,monkeypatch):
    folder = tmp_path/"checkpoints"
    folder.mkdir()
    path = folder/"step_50000.pth"
    path.write_bytes(b"synthetic checkpoint")
    params = {"p":torch.zeros(2)}
    data = dict(step=50000,ema=dict(mu=.999,shadow={"p":torch.ones(2)}))
    calls = []

    def loader(name,map_location):
        calls.append((name,map_location))
        return data

    module = ModuleType("utils.checkpoint")
    module.load_checkpoint = loader
    monkeypatch.setitem(sys.modules,"utils.checkpoint",module)
    with pytest.raises(ValueError, match="checkpoint changed"):
        t.install_anchor({50000:(path,"0"*64,None)},50000,params)
    assert not calls
    anchors = {50000:(path,t.sha(path),None)}
    export = t.save(tmp_path,"solver.pth",data)
    monkeypatch.setattr(t,"EXPORT",export)
    assert t.install_anchor(anchors,50000,params)==t.digest(data["ema"]["shadow"])
    assert calls == [(str(path),"cpu")]
    data["ema"]["shadow"]["p"][0] += 1
    with pytest.raises(ValueError,match="deployment EMA mismatch"):
        t.install_anchor(anchors,50000,params)
    data["ema"]["mu"] = .9
    with pytest.raises(ValueError,match="anchor EMA"):
        t.install_anchor(anchors,50000,params)


def test_stream_and_puzzle_vs_slot_telemetry():
    batches = t.stream([("all",1,64),("all",2,64)])
    assert [next(batches) for _ in range(4)] == [1,2,1,2]
    for bad in (("other",1,64),("all",1,32)):
        with pytest.raises(ValueError,match="wrong native sampling"):
            next(t.stream([bad]))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        x = torch.randint(0,6,(8,16))
        for arm in t.ARMS:
            gen = t.c10_model.Generator(arm, hidden=16,shape=(4,4),rank=4)
            metrics = t.variation(gen,x)
            assert metrics["rms"] == pytest.approx(1.)
            assert (metrics["between_puzzles"]>1e-5) == (arm in ("board","slots"))
            assert (metrics["between_codes"]>1e-5) == (arm in ("codes","slots"))


def test_fit_manifest_is_exactly_q1_plus_locked_sources():
    base = {name:digest for digest,name in map(str.split,(EVIDENCE/"q1.sha256").read_text().splitlines())}
    extra = ("MIX_LOCK.md","mix_roll.py","mix_eval.py","mix_eval.slurm",
             "C10_LOCK.md","c10_model.py","c10_train.py","c10_submit.sh","c10_train.slurm")
    expected = {**base, **{name:t.sha(HERE/name) for name in extra}}
    manifest = (EVIDENCE/"c10fit1.sha256").read_text().splitlines()
    assert len(manifest)==len(expected)
    assert {name:digest for digest,name in map(str.split,manifest)} == expected
    for script in ("mix_stage.sh","mix_eval.slurm","c10_stage.sh","c10_submit.sh","c10_train.slurm"):
        subprocess.run(["bash","-n",str(HERE/script)],check=True)
    script = (HERE/"c10_train.slurm").read_text()
    assert "#SBATCH --gpus=1\n" in script and "#SBATCH --time=09:00:00\n" in script
    assert '--anchor "$ROOT/solver/jobs/9772335"' in script and "evaluate/data" not in script


def test_real_staging_from_authenticated_q1(tmp_path):
    source = os.environ.get("PH_C8_EBR")
    q1 = Path(source).resolve().parents[1]/"q1" if source else None
    if not q1 or not (q1/"hashes.txt").is_file():
        pytest.skip("requires the local pinned q1 source bundle")
    dest = tmp_path/"c10fit1"
    subprocess.run(["bash",str(HERE/"c10_stage.sh"),str(q1),str(dest)],cwd=HERE.parents[1],
                   env={**os.environ,"LC_ALL":"C"},check=True)
    assert (dest/"hashes.txt").read_bytes() == (EVIDENCE/"c10fit1.sha256").read_bytes()


def test_four_distinct_fits_then_dependent_score_and_five_job_cap(tmp_path):
    # All scheduler tools are local stubs. The production scripts never run.
    for directory in ("c10/src/c10fit1","c10/src/c10score1","solver/data","selector/src","bin"):
        (tmp_path/directory).mkdir(parents=True)
    for f in ("sif","queue","solver/data/source.sha256","c10/src/c10fit1/inputs.txt",
              "c10/src/c10score1/inputs.txt","c10/src/c10fit1/hashes.txt","c10/src/c10score1/fit.txt"):
        (tmp_path/f).touch()
    for name, body in {
        "flock":"exit 0",
        "sha256sum":"exit 0",
        "squeue":'test "$*" = "--me --all -r -h -o %i" || exit 20\ncat queue',
        "sbatch":'echo "$*" >> submissions\nid=$((100 + $(wc -l < queue)))\necho "$id" >> queue\necho "$id"',
        "sacct":"exit 21",
    }.items():
        path=tmp_path/"bin"/name
        path.write_text("#!/bin/sh\n"+body+"\n")
        path.chmod(0o700)

    script = (HERE/"c10_submit.sh").read_text()
    # Bash before 4.4 raises on an empty "${flags[@]}" under nounset. Emulate
    # the cluster's zero-argument expansion only on those hosts (macOS 3.2).
    probe = subprocess.run(["/bin/bash","-uc",'flags=(); set -- "${flags[@]}"'],capture_output=True)
    if probe.returncode:
        script = script.replace('"${flags[@]}"','${flags[@]+"${flags[@]}"}')

    def dispatch(arm,status,tag="c10fit1"):
        result=subprocess.run(["/bin/bash","-s","--",tag,arm],input=script,cwd=tmp_path,
                    env={"PATH":str(tmp_path/"bin")+":/usr/bin:/bin","PH_SIF":str(tmp_path/"sif")},
                    text=True,capture_output=True,timeout=10)
        assert result.returncode==status,(result.stdout,result.stderr)

    # Bash 3.2 also exempts [[ ... ]] from errexit. Check the exact allowlist
    # on every host and test those implicit exits on modern Bash.
    assert '[[ "$2" =~ ^(static|board|codes|slots)$ ]]' in script
    assert 'arms=(static board codes slots)' in script
    if not probe.returncode:
        dispatch("unknown",1)
    for arm in t.ARMS:
        dispatch(arm,0)
        dispatch(arm,3)
    ids="100:101:102:103"
    if not probe.returncode:
        dispatch("101:100:102:103",1,"c10score1")
    dispatch(ids,0,"c10score1")
    dispatch("board",4,"c10fit1")
    ledger=(tmp_path/"c10/requests.txt").read_text().splitlines()
    expected=[f"{100+i} c10fit1 {arm} 9772335 540" for i,arm in enumerate(t.ARMS)]
    assert ledger==expected+[f"104 c10score1 score {ids} 240"]
    calls=(tmp_path/"submissions").read_text().splitlines()
    assert len(calls)==5 and all("--time=540 " in line for line in calls[:4])
    assert "--time=240 " in calls[4] and "--dependency=afterok:"+ids in calls[4]
    assert "--kill-on-invalid-dep=yes" in calls[4]
