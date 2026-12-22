"""C9. Fixed-budget paired deployments on Maze-Hard and frozen reader diagnostics."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch

if __package__:
    from . import (benchmark, c8_energy, c8_live, c9_live, c9_stats, c9_train, contrast, follow,
                   width_grade, selector_eval, solver, c9_diagnostic)
else:
    import benchmark, c8_energy, c8_live, c9_live, c9_stats, c9_train, contrast, follow, width_grade
    import selector_eval, solver, c9_diagnostic

ARMS, SEEDS = c9_train.ARMS, c9_stats.SEEDS
HERE = Path(__file__).parent
PINS = {
    17: ("9772335", "f65a8f014fe94b2a2946976d2b48def0767028487506ab71d3bec356556a48eb",
         "20f1f30098939d50ce428441eba85ecfaf137b0f72de84d46a723467d811aa4e"),
    53: ("9772336", "ffcfa94d5ba298c396054a58204e610dde8f3c9cf0d17dc5e4094b06a5e3af0e",
         "f9f7046ed03884c0aa39ab47a8d522d94a6b4314eae64d9eec5f6278c2db55c4"),
    107: ("9772337", "e561d9a93acdc4ee1398bda5a2db045c569b5932c939caeb1bc2ad2c6b574197",
         "d41a588e0be35f8c1fa94952520c887abf68f67eb975b0c06e17f6cc19c583dd"),
}
A3 = "ab084d1d4687de16556232b5719e874f31944c3ef1a2218c75ded3f0d175eee2"
C8 = "d8f5cea7881f82dc5e26899f5a5ce02de01b364aaa05dc0ba90e09185c68220b"
HISTORY = ("split_pair", "split_mean")
require, sha, write, read = solver.require, solver.sha, solver.write, c9_train.read


def load_reader(folder,seed):
    require(folder.name=="9787808" and sha(folder/"aggregate.json")==A3,"A3 receipt")
    info = read(folder/"aggregate.json")
    require(info["code"]==sha(folder/"code.txt")==sha(HERE/"training.txt")
            and str(info["job"])==folder.name,"A3 training source")
    models,digests = selector_eval.models(folder,seed,info)
    require(digests["local"]==PINS[seed][2] and models["local"].use_energy,"wrong reader")
    return models["local"].reader


def fold(ckpt,role):
    """Keep the original architecture, with only the assigned projections active."""
    return dict(ckpt,model=c8_energy.native(ckpt["model"],role),
                ema=dict(mu=ckpt["ema"]["mu"],shadow=c8_energy.native(ckpt["ema"]["shadow"],role)))


def share(a,b):
    """Point the second evaluation view at the same shared Parameter objects."""
    source = dict(a.named_parameters())
    private = []
    require(source.keys()==dict(b.named_parameters()).keys(),"different EBR parameter names")
    for name,p in list(b.named_parameters()):
        if name.endswith((".self_attn.o_proj.weight",".mlp.down_proj.weight")):
            require(not torch.equal(p,source[name]),"roles unexpectedly identical")
            private.append(name)
        else:
            require(torch.equal(p,source[name]),"non-projection weights differ")
            module,attr = name.rsplit(".",1)
            setattr(b.get_submodule(module),attr,source[name])
    require(len(private)==4 and all((v is source[k])==(k not in private)
                                   for k,v in b.named_parameters()),"role sharing")
    return sum(v.numel() for v in source.values()) + sum(source[k].numel() for k in private)


def restore(folder,arm,pretrain,common):
    done=read(folder/"done.json")
    status=read(folder/"status.json")
    frozen=read(folder/"frozen.json")
    info=read(folder/"c9.json")
    fit=c9_train.identity(arm,sha(HERE/"fit.txt"))
    require(arm in ARMS and done["job"]==folder.name and done["identity"]==fit
            and done["identity"]["code"]==sha(folder/"code.txt")
            and all(done[k]==v for k,v in info.items()) and done["training_only"]
            and done["status"]==sha(folder/"status.json")
            and status["completed"] and status["state"]=="completed"
            and done["step"]==status["step"]==50000 and done["solver"]==status["solver_sha"]
            and status["initial_step"]==frozen["initial_step"]==0 and frozen["training_only"]
            and frozen["identity"]["driver"]==sha(HERE/"solver.py")
            and sha(folder/"frozen.json")==status["frozen_sha"],"unverified C9 fit")
    ckpt=benchmark.load_export(folder/"solver.pth",done["solver"],fit["seed"],pretrain)
    require(ckpt["config"]["load_checkpoint"] is None,"expected from-scratch fit")
    models={}
    for role in ("a","b"):
        data=fold(ckpt,role)
        require(c9_train.digest(data["ema"]["shadow"])==done["roles"][role],"role SHA")
        models[role]=selector_eval.load_base(data,common)
    split=arm.startswith("split")
    if split:
        count=share(models["a"],models["b"])
    else:
        require(done["roles"]["a"]==done["roles"]["b"],"different tied roles")
        models["b"]=models["a"]
        count=sum(p.numel() for p in models["a"].parameters())
    require(count==done["parameters"]["total"],"wrong number of resident parameters")
    source=dict(job=folder.name,arm=arm,solver=done["solver"],training=sha(folder/"done.json"),
                roles=done["roles"],initial_a=done["initial_a"],initial_b=done["initial_b"],
                parameters=done["parameters"],fit_seconds=status["fit_seconds"])
    return models,source


def progress(out,stage,i,n,start):
    elapsed=time.monotonic()-start
    item=dict(stage=stage,step=i,total=n,seconds=elapsed,
              eta_minutes=elapsed*(n-i)/i/60 if i else None)
    print(item,flush=True)
    write(out/"progress.json",item)


def bank_path(out, previous, key, r):
    return (previous if key in HISTORY else out)/f"{key}-{r}.npz"


def read_bank(path, digest, key, r):
    require(sha(path)==digest,"bank changed")
    with np.load(path,allow_pickle=False) as archive:
        data = dict(archive)
    if key in HISTORY:
        c8_live.validate(data,r,False)
    else:
        c9_live.validate(data,int(key),r)
    return data


def predict(args, tokens, ops, roles, originals, readers):
    out, previous = args.out, args.previous
    require(previous.name=="9851709" and sha(previous/"sealed.json")==C8,"unexpected C8 source")
    old = read(previous/"sealed.json")
    require(old["test"]==benchmark.TEST_SHA and old["reader"]==PINS[17][2]
            and old["reader_source"]==A3 and old["seed"]==17,"incompatible C8 inputs")
    history = {(q["name"],q["repeat"]):q["bank"] for q in old["records"] if q["name"] in HISTORY}
    start = time.monotonic()
    total = (len(SEEDS)+len(HISTORY))*c9_stats.REPEATS
    records = []
    progress(out,"predict",0,total,start)
    for r in range(c9_stats.REPEATS):
        for seed in (*SEEDS[r:], *SEEDS[:r], *HISTORY):
            key = str(seed)
            path = bank_path(out,previous,key,r)
            if key in HISTORY:
                data = read_bank(path,history[key,r],key,r)
                reader, timing = readers[17], None
            else:
                reader = readers[seed]
                pairs = c9_live.schedule(seed,roles,originals)
                data,timing = c9_live.deploy(ops,pairs,reader,tokens,seed,r)
                c9_live.validate(data,seed,r)
                np.savez_compressed(path,**data)
            picks, replayed = c9_live.intervene(reader,tokens,data)
            diagnostic = out/f"reader-{key}-{r}.npz"
            np.savez_compressed(diagnostic,picks=picks,replayed=replayed)
            records.append(dict(name=key,repeat=r,bank=sha(path),timing=timing,
                                policies=data["policies"].tolist(),reader=sha(diagnostic),
                                replay_mismatches=int((picks[:,:,0]!=replayed).sum())))
            progress(out,"predict",len(records),total,start)
            del data
    return records


def grade(args, seal, questions, answers, maze):
    out, n = args.out, len(questions)
    start = time.monotonic()
    rows = {}
    for rec in seal["records"]:
        key, r = rec["name"],rec["repeat"]
        require((key,r) not in rows,"duplicate deployment")
        path = bank_path(out,args.previous,key,r)
        data = read_bank(path,rec["bank"],key,r)
        grids, choices = data["grids"],data["choices"]
        diagnostic = out/f"reader-{key}-{r}.npz"
        require(sha(diagnostic)==rec["reader"] and rec["policies"]==data["policies"].tolist(),
                "reader seal changed")
        with np.load(diagnostic,allow_pickle=False) as d:
            picks, replayed = d["picks"],d["replayed"]
        require(picks.shape==choices.shape and np.array_equal(picks[:,:,0],choices[:,:,0])
                and (picks[:,:,0]!=replayed).sum()==rec["replay_mismatches"],"reader replay mismatch")
        for p, policy in enumerate(rec["policies"]):
            if policy not in c9_live.MIXED:
                require(np.array_equal(picks[:,p,0],picks[:,p,2]),"changed homogeneous panel")
        require(grids.shape[::3]==questions.shape,"wrong layout count or length")
        flags = width_grade.grade(questions,answers,grids.reshape(n,-1,grids.shape[-1]),maze)
        flags = flags.reshape(*grids.shape[:3],3)
        decisions = np.stack([width_grade.outcomes(flags[:,p],choices[:,p])
                              for p in range(grids.shape[1])])
        rows[key,r] = (decisions,flags.swapaxes(0,1),picks.swapaxes(0,1))
        np.savez_compressed(out/f"grade-{key}-{r}.npz",flags=flags,choices=choices,picks=picks)
        progress(out,"grade",len(rows),len(seal["records"]),start)
    return rows


def analyze(rows):
    """Assemble [fit, policy, repeat, layout, ...] without treating repeats as new layouts."""
    keys = [*map(str,SEEDS), *HISTORY]
    require(set(rows)=={(k,r) for k in keys for r in range(c9_stats.REPEATS)},"missing deployment")
    stacked = {k:tuple(np.stack([rows[k,r][i] for r in range(c9_stats.REPEATS)],axis=1)
                       for i in range(3)) for k in keys}
    combined = tuple(np.stack([stacked[str(seed)][i][:7] for seed in SEEDS]) for i in range(3))
    splits = combined[0]
    tied = tuple(x[None,7:8] for x in stacked["17"])
    outcomes = dict(split=splits[:,:4],originals=splits[:,4],
                    tied=tied[0][0,0],ensemble=splits[:,5:7])
    result = c9_stats.report(**outcomes)
    diagnostics = {}

    def add(source, prefix, seeds, indices):
        _, flags, picks = source
        for label, region in indices.items():
            name = prefix+label
            diagnostics[name] = c9_diagnostic.report(flags[:,region],picks[:,region],name,seeds)

    roles = dict(aa=slice(0,1),mix=slice(1,3),bb=slice(3,4))
    add(combined,"",SEEDS,dict(**roles,original=slice(4,5),ensemble=slice(5,7)))
    add(tied,"",(17,),dict(tied=slice(None)))
    for k in HISTORY:
        add(tuple(x[None] for x in stacked[k]),"c8_"+k+"_", (17,), roles)
    for name in ("aa","mix","bb","original","ensemble","tied"):
        counts = diagnostics[name]["rates"]["raw"]["correct"]
        require([counts[m] for m in c9_stats.METRICS]==result["rates"][name]["correct"]["local"],
                "inconsistent raw selections")
    counts = outcomes["originals"][:,0,:,0,0].sum(axis=1).tolist()
    result.update(diagnostic=diagnostics,first_draw_local=counts,matches_mix1_counts=counts==[884,870,913])
    return result,outcomes


def main(args):
    out=args.out
    start=time.monotonic()
    require(len(set(args.parents))==len(ARMS)==4 and not (out/"sealed.json").exists()
            and not any(out.glob("*.npz")) and sha(args.test)==benchmark.TEST_SHA
            and SEEDS==c9_live.mix.SEEDS and c9_stats.SELECTORS==width_grade.SELECTORS
            and c9_stats.METRICS==width_grade.METRICS, "bad comparison inputs")
    info=solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import backbone,pretrain
    from evaluators import common,maze
    lib=Path(pretrain.__file__).resolve().parent
    solver.source(lib)
    require(Path(maze.__file__).resolve()==lib/"evaluators/maze.py"
            and all(sha(lib/name)==v for name,v in benchmark.EVALUATOR.items())
            and all(sha(HERE/name)==v for name,v in contrast.HELPERS.items()),"upstream changed")
    readers, originals, roles = {}, {}, {}
    sources, fits = [], []
    for seed, folder in zip(SEEDS,args.originals,strict=True):
        job, digest, local = PINS[seed]
        readers[seed]=load_reader(args.reader,seed)
        orig=follow.verify(folder,seed,HERE/"solver.py")
        require(orig["job"]==job and orig["solver"]==digest,"wrong original EBR")
        base=benchmark.load_export(folder/"solver.pth",digest,seed,pretrain)
        originals[seed]=selector_eval.load_base(base,common)
        sources.append(dict(seed=seed,reader=local,original=orig))
    for arm,folder in zip(ARMS,args.parents,strict=True):
        roles[arm],fit=restore(folder,arm,pretrain,common)
        fits.append(fit)
    require(fits[0]["initial_a"]==fits[-1]["initial_a"] and len({f["initial_a"] for f in fits})==3
            and len({f["solver"] for f in fits})==4,"inconsistent run identities")
    x=benchmark.field(args.test,"question")
    require(x.shape==(1000,900),"test grid dimensions")
    tokens=torch.as_tensor(x,device="cuda",dtype=torch.int32)
    with torch.autocast("cuda",enabled=False):
        records=predict(args,tokens,backbone,roles,originals,readers)
    seal=dict(job=out.name,code=sha(out/"code.txt"),fit_code=sha(HERE/"fit.txt"),
              anchors=sources,reader_job=args.reader.name,reader_source=A3,fits=fits,
              previous=C8,test=benchmark.TEST_SHA,records=records,steps=336,
              depth=42,serial_depth=84,environment=dict(**info,torch=str(torch.__version__),numpy=np.__version__))
    write(out/"sealed.json",seal)
    digest=sha(out/"sealed.json")
    print("C9 predictions sealed",digest,flush=True)
    seal=read(out/"sealed.json")
    answers=benchmark.field(args.test,"answer")
    rows=grade(args,seal,x,answers,maze)
    require(sha(out/"sealed.json")==digest,"seal changed")
    result,outcomes=analyze(rows)
    np.savez_compressed(out/"outcomes.npz",**outcomes)
    result.update(deployment=seal,elapsed=time.monotonic()-start,
                  diagnostic_raw_reproduced=all(q["replay_mismatches"]==0 for q in records),
                  sealed=digest,outcomes=sha(out/"outcomes.npz"))
    write(out/"aggregate.json",result)
    progress(out,"complete",1,1,start)
    print("C9 score",result["gate"],result["matches_mix1_counts"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("test","out","previous","reader"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--parents",type=Path,nargs=4,required=True)
    cli.add_argument("--originals",type=Path,nargs=3,required=True)
    main(cli.parse_args())
