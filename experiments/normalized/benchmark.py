"""Stage A2. Frozen Maze-Hard benchmark of the three original-data EBR fits.

On one GH200, with the same EBR tree and vendor paths as solver.py:
  python -u benchmark.py run --seed 17 --solver PATH/solver.pth --solver-sha SHA \
      --test PATH/test.csv --out JOB17
Use the final solver_sha from that fit's completed training receipt.
Offline, after retrieving all non-private receipts and outcomes:
  python benchmark.py aggregate --jobs JOB17 JOB53 JOB107 --out REPORT.json

Accuracy comes from a single five-start rollout. The separately timed width-one
deployment measures cost only. No path scoring happens before the seal.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

if __package__:
    from . import solver
else:
    import solver

require, sha, write = solver.require, solver.sha, solver.write
TEST_SHA = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"
EVALUATOR = {
    "evaluators/maze.py": "0be167b7871f8f1573cce621ead9e5476aefe58daed0716c6187a07b1fa165bc",
    "evaluators/common.py": "65dbd6090d720ab6713135513e644fccaac3d8a6ca900cbe44e3ad3721044835",
    "evaluators/maze_path.py": "4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585",
    "evaluators/protocol.py": "c11556d4e410e1372feaf4176503183408044e66f58f49453bea61045a20b883",
    "config/eval/maze_hard.yaml": "9b7bc09b6baaa1cc85eabccdce2aa3ba75d43102903052dbaca9a089b10659df",
}
N, WIDTH, DEPTH, CYCLES, CHUNK = 1000, 5, 16, 21, 2500
READS = (8,16)
METRICS = ("exact","shortest","strict","valid")
IDS = ("sample_0","minimum_energy_5")
SETTINGS = dict(batch=N, starts=WIDTH, segments=DEPTH, cycles=CYCLES, grad_chunk=CHUNK,
                noise=.4, step_size=250., init_std=1., reads=list(READS), test=TEST_SHA,
                step=solver.STEPS, ema=.999, revision=solver.REVISION, train=solver.TRAIN_SHA,
                training_preset=solver.PRESET, test_split_reused=True)


def field(path, key):
    """Fixed offsets. The first call can decode only the input cells."""
    require(sha(path)==TEST_SHA, "wrong held-out Maze-Hard table")
    header = b"source,question,answer,rating\n"
    offset = {"question":1,"answer":902}[key]
    cells = np.empty((N,900),np.uint8)
    with path.open("rb") as stream:
        require(stream.read(len(header))==header and stream.seek(0,2)==len(header)+1807*N, "CSV format")
        for i in range(N):
            stream.seek(len(header)+i*1807+offset)
            cells[i] = np.frombuffer(stream.read(900),np.uint8)
    table = np.zeros(256,np.int32)
    table[list(b"# SGo")] = np.arange(1,6)
    tokens = table[cells]
    require(tokens.min()==1 and tokens.max()==(4 if key=="question" else 5), "token encoding")
    if key=="question":
        require(np.all((tokens==3).sum(1)==1) and np.all((tokens==4).sum(1)==1), "endpoints")
    return tokens


def load_export(path, expected, seed, ebr):
    """The training export contains neither optimizer nor pickled carry objects."""
    require(sha(path)==expected, "solver digest must match the completed fit")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    require(set(ckpt)=={"step","model","ema","config"} and ckpt["step"]==solver.STEPS,
            "only final solver.pth is eligible")
    require(set(ckpt["ema"])=={"shadow","mu"} and ckpt["ema"]["mu"]==.999, "missing final EMA")
    for group in (ckpt["model"],ckpt["ema"]["shadow"]):
        require(group and all(torch.is_tensor(v) and torch.isfinite(v).all() for v in group.values()),
                "empty or nonfinite weights")
    spec = ckpt["config"]
    # Recompose the frozen training preset. Paths in the stored config are
    # strings for provenance only. Neither prefix nor resume files are opened.
    recipe = solver.configuration(ebr,Path(spec["dataset"]["data_path"]),seed).model_dump()
    for key in ("load_checkpoint","checkpoint_path"):
        recipe[key] = spec.get(key)
    require(spec==recipe, "checkpoint does not match registered solver seed and training recipe")
    return ckpt


def build(maze, ckpt, device):
    from dataset.common import PuzzleDatasetMetadata
    metadata = PuzzleDatasetMetadata(pad_id=0,ignore_label_id=0,blank_identifier_id=0,
                    vocab_size=6,seq_len=900,num_puzzle_identifiers=1,total_groups=N,
                    mean_puzzle_examples=1.,sets=["all"],total_samples=N)
    cfg = maze.eval_config(ckpt,device=device)
    require(cfg.arch.training_noise_scale==.4 and cfg.arch.cycles==CYCLES, "wrong noise or depth")
    cfg.global_batch_size = N
    model,count = maze.load_model(ckpt,cfg,metadata,device=device,build_device=device)
    maze.apply_arch_overrides(model,{**maze.EVAL_SETTINGS,"noise_scale":.4,
                                     "halt_max_steps":DEPTH,"noise_cosine":False})
    model.model.inner.eval_full_batch_reset = True
    c = model.model.inner.config
    require(not model.training and c.halt_max_steps==DEPTH and c.noise_scale==.4
            and not c.noise_cosine and c.init_std==1 and c.step_size==250 and c.cycles==CYCLES
            and count==len(ckpt["ema"]["shadow"])==15, "evaluation config or EMA coverage")
    return model, count, c.model_dump()


def deployment_data(x, width, ignore):
    # Match the int32 tensors, zero puzzle IDs and maze-major row order of
    # create_dataloader. All positions are ignored by the evaluation loss.
    data = dict(inputs=x, labels=torch.full_like(x,ignore),
                puzzle_identifiers=torch.zeros(len(x),dtype=torch.int32,device=x.device))
    return {k:v.repeat_interleave(width,0) for k,v in data.items()} if width>1 else data


@torch.inference_mode()
def rollout(maze, model, x, seed, width, *, diagnostic):
    """Follow maze._rollout_batch with all CPU copying and grading postponed.

    Protocol run measures every segment. Deployments use only the last
    measurement for ranking five answers. Width one needs no ranking signal.
    """
    require(width in (1,WIDTH) and (not diagnostic or width==WIDTH), "invalid execution arm")
    data = deployment_data(x,width,maze.IGNORE_LABEL_ID)
    torch.manual_seed(seed)
    carry = model.initial_carry(data)
    records = {k:[] for k in ("energy","gnorm","gtan","convergence_logit","grids")}
    for seg in range(1,DEPTH+1):
        carry,_,_,outputs,finished = model(carry=carry,batch=data,return_keys={"preds","convergence_logit"})
        require(bool(finished)==(seg==DEPTH), "changed halting behavior")
        if diagnostic or (seg==DEPTH and width>1):
            energy, gnorm, gtan = maze.measure_chunked(model.model.inner,carry,CHUNK)
            if diagnostic:
                for key,val in (("energy",energy),("gnorm",gnorm),("gtan",gtan),
                                ("convergence_logit",outputs["convergence_logit"])):
                    records[key].append(val.float().reshape(len(x),width))
        if seg==DEPTH or (diagnostic and seg in READS):
            grids = outputs["preds"].long().reshape(len(x),width,-1)
            if diagnostic:
                records["grids"].append(grids.byte())
    if diagnostic:
        return {k:torch.stack(v) for k,v in records.items()}
    if width==1:
        return dict(answer=grids[:,0])
    energy = energy.reshape(len(x),width)
    choice = energy.argmin(1)
    selected = grids[torch.arange(len(x),device=x.device),choice]
    return dict(answer=selected,grids=grids,energy=energy)


def measure(maze, model, x, seed, width, diagnostic=False):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start = time.perf_counter()
    result = rollout(maze,model,x,seed,width,diagnostic=diagnostic)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()
    cost = dict(seconds=seconds,ms=1000*seconds/len(x),batch=len(x),starts=width,
                depth=DEPTH*CYCLES,total_steps=width*DEPTH*CYCLES,peak_bytes=peak,
                extra_bytes=peak-initial,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                measurements=DEPTH if diagnostic else int(width>1))
    cpu = {k:v.cpu().numpy() for k,v in result.items()}
    require(all(np.isfinite(v).all() for v in cpu.values()), "nonfinite model output")
    return cpu,cost


def verify_deployments(bank, one, five):
    grids = bank["grids"][-1]
    require(np.array_equal(five["grids"],grids) and np.array_equal(five["energy"],bank["energy"][-1]),
            "the timed five-start deployment did not reproduce protocol candidates and energy")
    require(np.array_equal(five["answer"],grids[np.arange(len(grids)),five["energy"].argmin(1)]),
            "deployed selection mismatch")
    require(one["answer"].shape == grids[:,0].shape, "width-one deployment shape")
    # Its different RNG packing is not the accuracy source.
    return int(np.all(one["answer"]==grids[:,0],axis=1).sum())


def generate(maze, model, x, seed):
    print("official 1,000 x 5 rollout, scoring deferred",flush=True)
    bank,protocol = measure(maze,model,x,seed,WIDTH,True)
    # The full reference protocol warms width five. Width one gets its own
    # warmup at the same shapes and horizon. Neither enters reported timing.
    print("warming single start",flush=True)
    rollout(maze,model,x,seed,1,diagnostic=False)
    print("timing single start and five starts",flush=True)
    one,first = measure(maze,model,x,seed,1)
    five,last = measure(maze,model,x,seed,WIDTH)
    agree = verify_deployments(bank,one,five)
    return bank, dict(protocol=protocol,sample_0=first,minimum_energy_5=last,
                      width_one_matches_sample_0=agree, five_replay_exact=True)


def grade(maze, x, y, bank):
    """Grade every decoded grid at segments 8 and 16. Never grade a hash."""
    grids = bank["grids"]
    require(grids.shape==(len(READS),len(x),WIDTH,x.shape[1]) and grids.dtype==np.uint8
            and grids.max()<=5 and x.shape==y.shape, "wrong prediction grid")
    flags = {k:np.empty(grids.shape[:-1],bool) for k in METRICS}
    for i,(query,label) in enumerate(zip(x,y,strict=True)):
        cache = {}
        for j in range(len(READS)):
            for k,grid in enumerate(grids[j,i]):
                key = grid.tobytes()
                if key not in cache:
                    result = maze.score_maze(query,grid,label)
                    strict = ((grid==query) | ((query==2)&(grid==5))).all()
                    shortest = bool(result["shortest_path"])
                    cache[key] = np.array_equal(grid,label),shortest,shortest and strict,bool(result["valid_path"])
                for name,val in zip(METRICS,cache[key],strict=True):
                    flags[name][j,i,k] = val
    flags["energy"] = bank["energy"][np.asarray(READS)-1]
    cells = {}
    for j,seg in enumerate(READS):
        view = {k:v[j].reshape(1,-1) for k,v in flags.items()}
        result = maze.protocol.maze_cells(view,n=WIDTH,segment=1)
        cells[f"seg{seg}"] = {k:float(v) if k!="mazes" else int(v) for k,v in result.items()}
    return flags,cells


def summarize(outcomes, timing, cells):
    expected = (len(READS),N,WIDTH)
    require(set(outcomes)=={*METRICS,"energy"} and all(a.shape==expected for a in outcomes.values()),
            "incomplete sample outcomes")
    require(all(outcomes[k].dtype==np.bool_ for k in METRICS) and
            np.isfinite(outcomes["energy"]).all(), "invalid outcome values")
    for a,b in (("exact","strict"),("strict","shortest"),("shortest","valid")):
        require(not (outcomes[a] & ~outcomes[b]).any(), "inconsistent "+a+" flags")
    require(timing["five_replay_exact"] is True and 0<=timing["width_one_matches_sample_0"]<=N,
            "timing parity failure")
    for key,width,reports in (("protocol",5,16),(IDS[0],1,0),(IDS[1],5,1)):
        cost = timing[key]
        require(cost["batch"]==N and cost["depth"]==DEPTH*CYCLES and
                cost["starts"]==width and cost["total_steps"]==width*DEPTH*CYCLES and
                cost["measurements"]==reports and 0<cost["seconds"]<math.inf and
                cost["ms"]==1000*cost["seconds"]/N and
                0<=cost["extra_bytes"]<=cost["peak_bytes"]<=cost["peak_reserved_bytes"], "invalid timing")
    rows = []
    for j,seg in enumerate(READS):
        cell = cells[f"seg{seg}"]
        require(cell["mazes"]==N, "layout count")
        chosen = outcomes["energy"][j].astype(np.float64).argmin(1)
        for key,prefix,idx in ((IDS[0],"start1",np.zeros(N,int)),(IDS[1],"pass@5",chosen)):
            counts = {k:int(outcomes[k][j,np.arange(N),idx].sum()) for k in METRICS}
            rates = {k:100.*v/N for k,v in counts.items()}
            for k,upstream in (("exact","canonical"),("shortest","shortest"),("valid","valid")):
                require(abs(cell[prefix+"_"+upstream]-rates[k])<1e-10,"upstream scoring mismatch")
            if seg==DEPTH:
                rows.append(dict(id=key,counts=counts,n=N,**rates,**timing[key]))
        oracle = 100.*outcomes["exact"][j].any(-1).mean()
        require(abs(cell["oracle_5_canonical"]-oracle)<1e-10, "oracle inconsistency")
    return rows


def code():
    return dict(training_source=solver.SOURCE_SHA,solver=sha(solver.__file__),benchmark=sha(__file__),
                evaluator=EVALUATOR)


def run(args):
    started = time.monotonic()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    require(not any((out/file).exists() for file in ("frozen.json","private.npz","status.json",
                                                       "sealed.json","score.json","outcomes.npz")),
            "a fresh job directory is required")
    phase = "environment"
    info = {}
    write(out/"status.json",dict(completed=False,seed=args.seed,phase=phase))
    try:
        os.environ["EBR_FUSED_ATTN_IMPL"] = "triton"
        torch.set_float32_matmul_precision("high")
        info = solver.gpu_setup(out)
        info.update(total_memory=torch.cuda.get_device_properties(0).total_memory,
                    torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version())
        write(out/"environment.json",info)
        import pretrain as ebr
        from evaluators import maze
        root = Path(ebr.__file__).resolve().parent
        solver.source(root)
        require(Path(maze.__file__).resolve()==root/"evaluators/maze.py" and
                all(sha(root/name)==value for name,value in EVALUATOR.items()),"changed protocol sources")
        phase = "loading final EMA"
        ckpt = load_export(args.solver,args.solver_sha,args.seed,ebr)
        device = torch.device("cuda")
        model, count, config = build(maze,ckpt,device)
        del ckpt
        phase = "loading held-out questions"
        inputs = field(args.test,"question")
        x = torch.as_tensor(inputs,dtype=torch.int32,device=device)
        frozen = dict(job=out.name,seed=args.seed,draw_seed=args.seed,settings=SETTINGS,
                      solver_sha=args.solver_sha,ema_tensors=count,config=config,code=code(),
                      environment=info,accuracy="sample 0 and minimum energy of the same five",
                      timing="warmed synchronized separate calls, device tensors to selected device answer",
                      ranking="five-start deployment includes final measure_chunked and argmin",
                      label_policy="ignored placeholders until prediction seal")
        write(out/"frozen.json",frozen)
        phase = "full-batch inference and timing"
        bank, timing = generate(maze,model,x,args.seed)
        write(out/"timing.json",timing)
        np.savez_compressed(out/"private.npz",**bank)
        seal = dict(frozen_sha=sha(out/"frozen.json"),timing_sha=sha(out/"timing.json"),
                    private_sha=sha(out/"private.npz"))
        write(out/"sealed.json",seal)
        sealed_sha = sha(out/"sealed.json")
        print("predictions sealed",sealed_sha,flush=True)
        del bank, model, x
        # The first semantic access to labels. No further model calls.
        phase = "offline scoring"
        labels = field(args.test,"answer")
        require(sha(out/"private.npz")==seal["private_sha"] and sha(out/"sealed.json")==sealed_sha,
                "changed seal")
        with np.load(out/"private.npz",allow_pickle=False) as rec:
            outcomes,cells = grade(maze,inputs,labels,dict(rec))
        rows = summarize(outcomes,timing,cells)
        np.savez_compressed(out/"outcomes.npz",**outcomes)
        report = dict(**frozen, **seal, sealed_sha=sealed_sha, outcomes_sha=sha(out/"outcomes.npz"),
                      cells=cells,rows=rows,elapsed_s=time.monotonic()-started)
        write(out/"score.json",report)
        write(out/"status.json",dict(completed=True,seed=args.seed,score_sha=sha(out/"score.json")))
        print("final",json.dumps(rows),flush=True)
    except Exception as exc:
        # A failed release-shape deployment stays a failure. Never shrink a
        # batch, retry a different noise stream or fall back to another model.
        write(out/"status.json",dict(completed=False,seed=args.seed,phase=phase,settings=SETTINGS,
                    environment=info,error=type(exc).__name__,reason=str(exc),elapsed_s=time.monotonic()-started))
        raise


def verify(job):
    def read(name):
        return json.loads((job/name).read_text())
    status = read("status.json")
    require(status["completed"] and status["score_sha"]==sha(job/"score.json"), "incomplete or changed run")
    report = read("score.json")
    frozen,seal = read("frozen.json"),read("sealed.json")
    require(all(report[k]==v for k,v in {**frozen,**seal}.items()),"report differs from sealed run")
    for filename,key in (("frozen.json","frozen_sha"),("sealed.json","sealed_sha"),
                         ("timing.json","timing_sha"),("outcomes.npz","outcomes_sha")):
        require(report[key]==sha(job/filename),"changed "+filename)
    if (job/"private.npz").is_file():
        require(sha(job/"private.npz")==report["private_sha"],"changed prediction bank")
    require(report["settings"]==SETTINGS and report["code"]==code() and
            report["seed"]==report["draw_seed"]==status["seed"] and report["seed"] in solver.SEEDS and
            report["ema_tensors"]==15 and read("environment.json")==report["environment"] and
            "GH200" in report["environment"]["gpu"], "wrong fit, hardware, source or settings")
    c = report["config"]
    require(c["cycles"]==21 and c["step_size"]==250 and c["halt_max_steps"]==DEPTH
            and c["noise_scale"]==.4 and not c["noise_cosine"] and c["init_std"]==1
            and c["forward_dtype"]=="bfloat16" and c["training_noise_scale"]==.4,
            "wrong evaluation configuration")
    with np.load(job/"outcomes.npz",allow_pickle=False) as rec:
        require(summarize(dict(rec),read("timing.json"),report["cells"])==report["rows"],
                "recomputed results do not match")
    return report


def aggregate(reports):
    require(len(reports)==3 and {p["seed"] for p in reports}==set(solver.SEEDS)
            and len({p["solver_sha"] for p in reports})==3,"need all three distinct fits")
    reports = sorted(reports,key=lambda p:p["seed"])
    rows = []
    for i,method in enumerate(IDS):
        fits = [dict(seed=r["seed"],**r["rows"][i]) for r in reports]
        require(all(fit["id"]==method for fit in fits),"method order")
        values = {k:[row[k] for row in fits] for k in (*METRICS,"ms","seconds","peak_bytes")}
        rows.append(dict(id=method,n=N,starts=fits[0]["starts"],depth=DEPTH*CYCLES,
                         total_steps=fits[0]["total_steps"],by_seed=fits,
                         mean={k:statistics.mean(v) for k,v in values.items()},
                         sample_sd={k:statistics.stdev(v) for k,v in values.items()}))
    return dict(task="Maze-Hard",settings=SETTINGS,ids=list(IDS),rows=rows,seeds=list(solver.SEEDS),
                units="percent correct across 1,000 layouts per fit, milliseconds per layout in batch",
                fits=[{k:p[k] for k in ("seed","job","solver_sha","sealed_sha","environment")} for p in reports])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    single = modes.add_parser("run")
    single.add_argument("--seed",type=int,required=True,choices=solver.SEEDS)
    single.add_argument("--solver",type=Path,required=True)
    single.add_argument("--solver-sha",required=True)
    single.add_argument("--test",type=Path,required=True)
    single.add_argument("--out",type=Path,required=True)
    combined = modes.add_parser("aggregate")
    combined.add_argument("--jobs",type=Path,nargs=3,required=True)
    combined.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.action=="run":
        run(args)
    else:
        write(args.out,aggregate([verify(job) for job in args.jobs]))
