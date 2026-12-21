"""Synthetic CPU fixtures for Stage A2. Uses no trained weights or real puzzle rows."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments.normalized import benchmark as b

HERE = Path(__file__).resolve().parent
STAGE = Path(os.environ.get("MAZE_SOLVER_INPUTS",HERE.parents[2]/"ph-energy/normalized/inputs"))
VENDOR = Path(os.environ.get("MAZE_SOLVER_VENDOR",STAGE.parent/"vendor"))


def invoke(tmp_path, script):
    if not (STAGE/"ebr/evaluators/maze.py").is_file():
        pytest.skip("pinned EBR evaluator absent")
    paths = os.pathsep.join(map(str,(STAGE/"ebr",VENDOR,HERE)))
    env = dict(os.environ,PYTHONPATH=paths,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    subprocess.run([sys.executable,"-B","-c",script],env=env,cwd=tmp_path,check=True)


def test_pinned_rollout_label_isolation_and_timing_parity(tmp_path):
    invoke(tmp_path, """
import benchmark as b
from pathlib import Path
import numpy as np
import torch
import pretrain as ebr
from evaluators import maze
from dataset.common import PuzzleDatasetMetadata
from models import build_model
root = Path(ebr.__file__).parent
b.solver.source(root)
assert all(b.sha(root/name)==expected for name,expected in b.EVALUATOR.items())
cfg = b.solver.configuration(ebr,Path('synthetic'),17)
meta = PuzzleDatasetMetadata(pad_id=0,ignore_label_id=0,blank_identifier_id=0,vocab_size=6,seq_len=9,
                          num_puzzle_identifiers=1,total_groups=2,mean_puzzle_examples=1.,sets=['all'],total_samples=2)
dev = torch.device('cpu')
for key,v in dict(board_height=3,board_width=3,hidden_size=8,num_heads=1,num_layers=1,
                  forward_dtype="float32",energy_compile=False,descent_wrapper_compile=False,
                  attn_backend="math",attn_nograd_backend="math",rope_impl="broadcast",
                  noise_cosine=False,noise_scale=.4,halt_max_steps=16).items():
    setattr(cfg.arch,key,v)
torch.manual_seed(19)
model = build_model(cfg,meta,device=dev,inference=True).eval()
model.model.inner.eval_full_batch_reset = True
x = torch.tensor([[3,2,2,1,1,2,2,2,4],[4,2,2,2,2,2,2,2,3]],dtype=torch.int32)
y = torch.tensor([[3,5,5,1,1,5,2,2,4],[4,5,5,2,2,5,2,2,3]],dtype=torch.int32)
batch = b.deployment_data(x,5,maze.IGNORE_LABEL_ID)
assert (batch["labels"]==maze.IGNORE_LABEL_ID).all()
assert torch.equal(batch["inputs"],x.repeat_interleave(5,0))
def generate(width,diagnostic=False):
    return {k:v.numpy() for k,v in b.rollout(maze,model,x,17,width,diagnostic=diagnostic).items()}
bank,one,five = generate(5,True),generate(1),generate(5)
b.verify_deployments(bank,one,five)
flags,cells = b.grade(maze,x.numpy(),y.numpy(),bank)
# Compare every scalar readout and the answer hashes at both official clocks.
# Only this independent reference call sees the synthetic labels in the loop.
with torch.inference_mode():
    batch["labels"] = y.repeat_interleave(5,0)
    weights = maze._answer_hash_vector(9,dev)
    torch.manual_seed(17)
    ref = maze._rollout_batch(model,batch,rows=10,depth=16,grad_chunk=2500,hash_vector=weights)
    for k in ('energy','gnorm','gtan','convergence_logit'):
        assert np.array_equal(bank[k].reshape(16,-1),ref[k]),k
    for i,seg in enumerate((8,16)):
        assert cells[f'seg{seg}']==maze.protocol.maze_cells(ref,n=5,segment=seg)
        hashes = (bank['grids'][i].astype(np.int64)*weights.numpy()).sum(-1)
        assert np.array_equal(ref['ans'][seg-1],hashes.flatten())
from retain import retain
rng = torch.get_rng_state()
assert retain(model)["grad_cycles"]==2
compact = generate(5,True)
assert torch.equal(rng,torch.get_rng_state())
for key in bank:
    assert np.array_equal(bank[key],compact[key]),key
for key,v in generate(1).items():
    assert np.array_equal(v,one[key])
for key,v in generate(5).items():
    assert np.array_equal(v,five[key])
five["energy"][0,0] += 10
try:
    b.verify_deployments(bank,one,five)
except ValueError:
    pass
else:
    raise AssertionError("an altered deployment should fail parity")
# Alternative shortest path, altered off-route wall, no path, and canonical answer.
bank["grids"][:] = y[None,:,None,:].numpy()
bank["grids"][:,0,0,3] = 0
bank["grids"][:,1,0] = [4,2,2,5,2,2,5,5,3]
bank["grids"][:,:,2] = x.numpy()
flags,cells = b.grade(maze,x.numpy(),y.numpy(),bank)
assert flags['strict'][0,1,0] and not flags['exact'][0,1,0]
assert flags['shortest'][0,0,0] and not flags['strict'][0,0,0]
assert not flags['shortest'][:,:,2].any() and flags['exact'][:,:,3].all()
""")


def test_export_guard_and_ema_loading(tmp_path):
    invoke(tmp_path, """
import benchmark as b,torch,pretrain as ebr
from pathlib import Path
from evaluators import maze
from dataset.common import PuzzleDatasetMetadata
from models import build_model
cfg = b.solver.configuration(ebr,Path('synthetic'),17)
meta = PuzzleDatasetMetadata(pad_id=0,ignore_label_id=0,blank_identifier_id=0,vocab_size=6,seq_len=900,
                          num_puzzle_identifiers=1,total_groups=1,mean_puzzle_examples=1.,sets=['all'],total_samples=1)
dev = torch.device('cpu')
m = build_model(cfg,meta,device=dev)
ckpt = dict(step=50000,model=m.state_dict(),config=cfg.model_dump(),
            ema=dict(mu=.999,shadow={k:p.detach()+1 for k,p in m.named_parameters()}))
p = Path('solver.pth')
torch.save(ckpt,p)
raw = b.load_export(p,b.sha(p),17,ebr)
n,count,spec = b.build(maze,raw,dev)
assert count==15 and spec['cycles']==21 and spec['halt_max_steps']==16
for k,v in n.named_parameters():
    assert torch.equal(v,ckpt['ema']['shadow'][k]),k
for seed,step,wrong_sha in [(17,50000,True),(53,50000,False),(17,45000,False)]:
    ckpt["step"] = step
    torch.save(ckpt,p)
    try:
        b.load_export(p,'0'*64 if wrong_sha else b.sha(p),seed,ebr)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong checkpoint admitted")
""")


def test_input_offsets_and_tamper(tmp_path,monkeypatch):
    x = "S#"+" "*897+"G"
    y = "S#"+"o"*897+"G"
    table = tmp_path/"fake.csv"
    table.write_bytes(("source,question,answer,rating\n"+f",{x},{y},900\n"*b.N).encode())
    monkeypatch.setattr(b,"TEST_SHA",b.sha(table))
    assert np.all(b.field(table,"question")[:,2:-1]==2)
    assert np.all(b.field(table,"answer")[:,2:-1]==5)
    with table.open("ab") as stream:
        stream.write(b"more")
    with pytest.raises(ValueError,match="wrong held-out"):
        b.field(table,"question")


def fixture(job,seed,solved):
    job.mkdir()
    flags = {k:np.ones((2,b.N,b.WIDTH),bool) for k in b.METRICS}
    for v in flags.values():
        v[:,solved:,0] = False
    flags["energy"] = np.ones((2,b.N,b.WIDTH),np.float32)
    flags["energy"][:,:,:2] = 0  # ties choose sample 0
    flags["energy"][:,solved:,1] = -1
    cells = {}
    for seg in b.READS:
        cells[f"seg{seg}"] = {"mazes":b.N,"oracle_5_canonical":100.}
        for key in ("canonical","shortest","valid"):
            cells[f"seg{seg}"]["start1_"+key] = solved/10
            cells[f"seg{seg}"]["pass@5_"+key] = 100.
    timing = dict(five_replay_exact=True,width_one_matches_sample_0=500)
    for name,w,n in (("protocol",5,16),(b.IDS[0],1,0),(b.IDS[1],5,1)):
        timing[name] = dict(seconds=12*w,ms=12*w,batch=b.N,starts=w,depth=336,
                            total_steps=336*w,peak_bytes=3,extra_bytes=1,peak_reserved_bytes=4,measurements=n)
    rows = b.summarize(flags,timing,cells)
    info = dict(gpu="fixture GH200")
    cfg = dict(cycles=21,step_size=250,halt_max_steps=16,noise_scale=.4,noise_cosine=False,
               init_std=1,forward_dtype="bfloat16",training_noise_scale=.4)
    frozen = dict(job=job.name,seed=seed,draw_seed=seed,settings=b.SETTINGS,solver_sha=f"{seed:064d}",
                  environment=info,ema_tensors=15,config=cfg,code=b.code())
    b.write(job/"frozen.json",frozen)
    b.write(job/"environment.json",info)
    b.write(job/"timing.json",timing)
    np.savez_compressed(job/"outcomes.npz",**flags)
    seal = dict(frozen_sha=b.sha(job/"frozen.json"),timing_sha=b.sha(job/"timing.json"),private_sha="1"*64)
    b.write(job/"sealed.json",seal)
    report = dict(**frozen,**seal,sealed_sha=b.sha(job/"sealed.json"),outcomes_sha=b.sha(job/"outcomes.npz"),
                  cells=cells,rows=rows)
    b.write(job/"score.json",report)
    b.write(job/"status.json",dict(completed=True,seed=seed,score_sha=b.sha(job/"score.json")))


def test_all_fits_and_replay(tmp_path):
    jobs = [tmp_path/str(seed) for seed in b.solver.SEEDS]
    for i,(job,seed) in enumerate(zip(jobs,b.solver.SEEDS,strict=True)):
        fixture(job,seed,860+10*i)
    results = [b.verify(j) for j in jobs]
    merged = b.aggregate(results[::-1])
    assert merged["rows"][0]["sample_sd"]["strict"]==1.
    assert merged["rows"][0]["mean"]["exact"]==87.
    assert merged["rows"][1]["mean"]["shortest"]==100.
    assert merged["rows"][1]["total_steps"]==1680
    json.dumps(merged,allow_nan=False)
    with pytest.raises(ValueError,match="three distinct"):
        b.aggregate(results[:2]+results[:1])
    (jobs[1]/"outcomes.npz").write_bytes(b"tamper")
    with pytest.raises(ValueError,match="changed outcomes"):
        b.verify(jobs[1])
