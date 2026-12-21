"""A3. Seal the 24 candidates and all five decisions for all fits before grading."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import benchmark, contrast, follow, selection, solver
    from .selector_report import METRICS, METHODS, report
else:
    import benchmark, contrast, follow, selection, solver
    from scorelib.selector_report import METRICS, METHODS, report


require, sha, write = solver.require, solver.sha, solver.write
HERE = Path(__file__).resolve().parent


def grade(maze, x, y, arrays):
    """Match A2 correctness conventions. Also record alternative-to-alternative switches."""
    g, choice = arrays["grids"], arrays["choices"]
    n = len(x)
    require(g.shape == (n,8,3,x.shape[1]) and x.shape == y.shape and g.dtype == np.uint8
            and g.max() <= 5 and choice.shape == (n,len(METHODS)) and choice.dtype == np.uint8
            and choice.max() < 24, "invalid proposal/selection record")
    flat = g.transpose(0,2,1,3).reshape(n,24,-1)
    flags = {k:np.empty((n,24),bool) for k in METRICS}
    for i,(query,label) in enumerate(zip(x,y,strict=True)):
        cache = {}
        for j,grid in enumerate(flat[i]):
            key = grid.tobytes()
            if key not in cache:
                shortest = bool(maze.score_maze(query,grid,label)["shortest_path"])
                clean = ((grid==query) | ((query==2)&(grid==5))).all()
                cache[key] = dict(exact=np.array_equal(grid,label),shortest=shortest,
                                  strict=shortest and clean)
            for k,v in cache[key].items():
                flags[k][i,j] = v
    results = {m:{k:v[np.arange(n),choice[:,i]] for k,v in flags.items()}
               for i,m in enumerate(METHODS)}
    results["available"] = {k:v.any(1) for k,v in flags.items()}
    picks = flat[np.arange(n)[:,None],choice]
    changed = (picks != picks[:,:1]).any(-1)
    switches = {}
    for i,m in enumerate(METHODS[1:],1):
        a,b = results["full"],results[m]
        both = changed[:,i] & a["strict"] & b["strict"]
        switches[m] = dict(changed=int(changed[:,i].sum()), both_strict=int(both.sum()),
                           both_alternates=int((both & ~a["exact"] & ~b["exact"]).sum()))
    return results,dict(**flags,choices=choice,changed=changed),switches


def models(folder,seed,manifest):
    loaded, hashes = {}, {}
    for kind in selection.KINDS:
        fit, = [f for f in manifest["fits"] if f["seed"]==seed and f["kind"]==kind]
        path = folder/f"{seed}-{kind}.pt"
        require(fit["code"] == manifest["code"] and fit["points"][-1]["step"]==9600
                and sha(path)==fit["weight_sha256"],"wrong fit or weights")
        checkpoint = torch.load(path,weights_only=True,map_location="cpu")
        require(checkpoint["kind"]==kind and checkpoint["seed"]==seed and
                checkpoint["code"]==manifest["code"] and checkpoint["updates"]==9600,
                "checkpoint identity")
        model = selection.Selector(kind)
        model.load_state_dict(checkpoint["ema"],strict=True)
        loaded[kind] = model.to(device="cuda",memory_format=torch.channels_last).eval().requires_grad_(False)
        hashes[kind] = fit["weight_sha256"]
    return loaded,hashes


def load_base(ckpt,common):
    from dataset.common import PuzzleDatasetMetadata
    metadata = PuzzleDatasetMetadata(pad_id=0,ignore_label_id=0,blank_identifier_id=0,
                 vocab_size=6,seq_len=900,num_puzzle_identifiers=1,total_groups=1000,
                 mean_puzzle_examples=1.,sets=["all"],total_samples=1000)
    device = torch.device("cuda")
    cfg = common.eval_config(ckpt,device=device)
    cfg.arch.energy_compile = False
    model,count = common.load_model(ckpt,cfg,metadata,device=device,build_device=device)
    common.apply_arch_overrides(model,dict(noise_cosine=False,noise_scale=.4,step_size=250.,
                                           init_std=1.,halt_max_steps=8))
    base = model.model.inner.requires_grad_(False).eval()
    c = base.config
    require(count==15 and c.cycles==21 and not c.energy_compile and c.forward_dtype=="bfloat16"
            and c.step_size==250 and c.noise_scale==.4 and c.init_std==1 and not c.noise_cosine
            and c.halt_max_steps==8,"unexpected solver")
    return base


def main(args):
    started = time.monotonic()
    out, fit = args.out,args.fit
    info = solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import adaptive
    import backbone
    import pretrain
    import selector_deploy
    from evaluators import common, maze
    root = Path(pretrain.__file__).resolve().parent
    solver.source(root)
    require(Path(maze.__file__).resolve()==root/"evaluators/maze.py" and
            all(sha(root/name)==value for name,value in benchmark.EVALUATOR.items()) and
            all(sha(HERE/name)==value for name,value in contrast.HELPERS.items()),
            "unexpected grading or inference code")
    require(sha(fit/"aggregate.json")==args.digest,"reader training receipt changed")
    manifest = json.loads((fit/"aggregate.json").read_text())
    require(str(manifest["job"])==fit.name and manifest["code"]==sha(fit/"code.txt")
            and len(manifest["fits"])==9,"unexpected training bundle")
    sources = [follow.verify(folder,seed,HERE/"solver.py")
               for folder,seed in zip(args.solvers,contrast.SEEDS,strict=True)]
    x = benchmark.field(args.test,"question")
    tokens = torch.as_tensor(x, device="cuda", dtype=torch.int32)
    seal = dict(job=out.name,train=fit.name,training_sha=args.digest,test=benchmark.TEST_SHA,
                code=sha(out/"code.txt"),environment=dict(**info,torch=str(torch.__version__),
                numpy=np.__version__),fits=[])
    for seed,source,folder in zip(contrast.SEEDS,sources,args.solvers,strict=True):
        print("starting seed",seed,flush=True)
        base = load_base(benchmark.load_export(folder/"solver.pth",source["solver"],seed,pretrain),common)
        readers,weights = models(fit,seed,manifest)
        arrays,timing = selector_deploy.run(base,tokens,seed,readers,adaptive,backbone)
        require(tuple(timing["methods"])==METHODS and timing["probe_exact"],"deployment replay")
        path = out/f"predictions-{seed}.npz"
        np.savez_compressed(path,**arrays)
        seal["fits"].append(dict(**source,readers=weights,bank=sha(path),timing=timing))
        write(out/"progress.json",seal)
        print("sealed seed",seed,sha(path),flush=True)
        del arrays,base,readers
        torch.cuda.empty_cache()
    write(out/"sealed.json",seal)
    # First access to any answer field. Keep choices, geometry and flags private.
    y = benchmark.field(args.test,"answer")
    results,extra = {},[]
    for model in json.loads((out/"sealed.json").read_text())["fits"]:
        seed = model["seed"]
        path = out/f"predictions-{seed}.npz"
        require(sha(path)==model["bank"],"changed choices")
        with np.load(path,allow_pickle=False) as arrays:
            results[seed],flags,changes = grade(maze,x,y,arrays)
        dest = out/f"outcomes-{seed}.npz"
        np.savez_compressed(dest,**flags)
        extra.append(dict(seed=seed,outcomes=sha(dest),changes=changes))
    summary = report(results)
    write(out/"aggregate.json",dict(**summary,deployment=seal,sealed=sha(out/"sealed.json"),
                                   details=extra,elapsed=time.monotonic()-started))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("test","fit","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--solvers",type=Path,nargs=3,required=True)
    p.add_argument("--digest",required=True)
    main(p.parse_args())
