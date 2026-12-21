"""CPU checks for data/configuration and checkpoint plumbing. No neural forward or optimizer steps."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.normalized import solver

HERE = Path(__file__).resolve().parent
STAGE = Path(os.environ.get("MAZE_SOLVER_INPUTS",HERE.parents[2]/"ph-energy/normalized/inputs"))
VENDOR = Path(os.environ.get("MAZE_SOLVER_VENDOR",STAGE.parent/"vendor"))


def invoke(tmp_path, code):
    if not (STAGE/"train.csv").is_file() or not (STAGE/"ebr/pretrain.py").is_file():
        pytest.skip("private EBR training stage unavailable")
    # Keep upstream 'dataset', 'models', 'utils' and 'pretrain' imports
    # completely separate from the modules of the same name in TRM.
    paths = os.pathsep.join(map(str,(STAGE/"ebr",VENDOR,HERE)))
    env = dict(os.environ,PYTHONPATH=paths,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    subprocess.run([sys.executable,"-B","-c",code,str(STAGE),str(tmp_path)],check=True,cwd=tmp_path,env=env)


def test_refuse_different_resume(tmp_path):
    identity = dict(seed=17,train=solver.TRAIN_SHA)
    path = tmp_path/"resume.pt"
    path.write_bytes(b"synthetic checkpoint bytes")
    frozen = tmp_path/"frozen.json"
    solver.write(frozen,dict(identity=identity))
    solver.write(tmp_path/"status.json",dict(step=5000,completed=False,frozen_sha=solver.sha(frozen),
                                            resume_sha=solver.sha(path)))
    assert solver.resume_record(path,identity)["step"]==5000
    with pytest.raises(ValueError):
        solver.resume_record(path,dict(identity,seed=53))
    path.write_bytes(b"tamper")
    with pytest.raises(ValueError):
        solver.resume_record(path,identity)


def test_data_and_samplers(tmp_path):
    invoke(tmp_path, """
import argparse, sys
from pathlib import Path
import solver
src, root = map(Path,sys.argv[1:])
for seed in solver.SEEDS:
    args = argparse.Namespace(train=src/"train.csv",out=root/str(seed),seed=seed,
                              seconds=31500,resume=None,check_only=True)
    solver.run(args)
    assert not (args.out/"checkpoints").exists()
    assert [p.name for p in (args.out/"arrays").iterdir()]==["train"]
""")
    observed = []
    for seed in solver.SEEDS:
        report = json.loads((tmp_path/str(seed)/"frozen.json").read_text())
        observed.append(report["identity"]["sampler"])
        assert report["training_only"] and report["check_only"]
        assert report["config"]["eval_interval_steps"] is None
        assert report["config"]["load_checkpoint"] is None
    assert observed == [
        "f6057d3414fac339a174a491a50957a6514161d6417d06abc68b6de33e22833c",
        "848ed1cbe65bb1c9376d65d824d037732b49cdcb007afb767f9ca5ecba6edcb6",
        "6b983307652f93c4997e0f2e24c522120da186b17c74db592144d071ebedb8e4",
    ]


def test_upstream_optimizer_ema_and_checkpoint(tmp_path):
    invoke(tmp_path, """
import random,sys
from pathlib import Path
import numpy as np
import torch
import pretrain as ebr
import solver
from utils import checkpoint
src, root = map(Path,sys.argv[1:])
data = root/"arrays"
solver.prepare(src/"train.csv",data)
cfg = solver.configuration(ebr,data,17)
cfg.checkpoint_path = str(root/"checkpoints")
train,meta = solver.loader(ebr,cfg)
ebr.seed_everything(17)
state = ebr._build_train_state(cfg,meta,torch.device("cpu"),0,1)
assert state.step==0 and state.total_steps==50000 and state.steps_per_epoch==15
assert ebr._open_eval_set(cfg) is None
assert solver.verify_optimizers(state)==dict(muon=1769472,adamw=3592)
assert all(torch.equal(p,state.ema_helper.shadow[n]) for n,p in state.model.named_parameters()
           if p.requires_grad)
# Construct a sampler boundary with synthetic carry and clipping statistics.
# No loss, gradient or optimizer operation is executed.
it = iter(train)
for i in range(15):
    _,batch,_ = next(it)
state.carry = {"slot":batch["inputs"][:,:2]}
state.grad_clip.count = 15
state.grad_clip.buf = torch.zeros(200)
state.step = 15
path = Path(ebr.save_checkpoint(cfg,state,train,run_id=None))
assert path.name=="step_15.pth"
solver.link_checkpoint(path,root)
assert solver.sha(path)==solver.sha(root/"resume.pt")
expected = next(it)[1]
future = torch.rand(6),random.random(),np.random.random()
# Do not exercise CUDA fused-attention verification in this CPU fixture.
# The production path keeps the release's attention check enabled.
checkpoint.prime_attention_self_test = lambda model: None
cfg2 = solver.configuration(ebr,data,17,root/"resume.pt")
train2,meta2 = solver.loader(ebr,cfg2)
state2 = ebr._build_train_state(cfg2,meta2,torch.device("cpu"),0,1)
resume = ebr.load_training_state(cfg2,state2,train2)
it2 = iter(train2)
ebr.restore_rng(resume["rng_fix"])
actual = next(it2)[1]
assert all(torch.equal(v,actual[k]) for k,v in expected.items())
assert torch.equal(future[0],torch.rand(6)) and future[1:]==(random.random(),np.random.random())
assert state2.step == state2.grad_clip.count == 15
assert solver.verify_optimizers(state2)==solver.verify_optimizers(state)
assert torch.equal(state2.carry["slot"],state.carry["slot"])
assert all(torch.equal(p,state2.ema_helper.shadow[n]) for n,p in state.ema_helper.shadow.items())
""")
