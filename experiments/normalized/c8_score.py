"""C8. Verify final shared weights, hold the reader fixed and seal all assignments."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

if __package__:
    from . import (benchmark, c8_energy, c8_live, c8_stats, c8_train, contrast, follow,
                   width_grade, selector_eval, solver)
else:
    import benchmark, c8_energy, c8_live, c8_stats, c8_train, contrast, follow, width_grade
    import selector_eval, solver

ARMS, POLICIES = c8_stats.ARMS, c8_stats.POLICIES
SEED = c8_train.SEED
HERE = Path(__file__).parent
A1 = "f65a8f014fe94b2a2946976d2b48def0767028487506ab71d3bec356556a48eb"
A3 = "ab084d1d4687de16556232b5719e874f31944c3ef1a2218c75ded3f0d175eee2"
LOCAL = "20f1f30098939d50ce428441eba85ecfaf137b0f72de84d46a723467d811aa4e"
require, sha, write, read = solver.require, solver.sha, solver.write, c8_train.read


def load_reader(folder):
    require(folder.name=="9787808" and sha(folder/"aggregate.json")==A3,"A3 receipt")
    info = read(folder/"aggregate.json")
    require(info["code"]==sha(folder/"code.txt")==sha(HERE/"training.txt")
            and str(info["job"])==folder.name,"A3 training source")
    models,digests = selector_eval.models(folder,SEED,info)
    require(digests["local"]==LOCAL and models["local"].use_energy,"wrong reader")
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
    info=read(folder/"c8.json")
    require(arm in ARMS and done["job"]==folder.name and done["identity"]==dict(
                arm=arm,seed=SEED,other_seed=c8_train.OTHER_SEED,train=solver.TRAIN_SHA,
                paired_layouts=32,rows=64,steps=50000,code=sha(HERE/"fit.txt"))
            and done["identity"]["code"]==sha(folder/"code.txt")
            and all(done[k]==v for k,v in info.items()) and done["training_only"]
            and done["status"]==sha(folder/"status.json")
            and status["completed"] and status["state"]=="completed"
            and done["step"]==status["step"]==50000 and done["solver"]==status["solver_sha"]
            and status["initial_step"]==frozen["initial_step"]==0 and frozen["training_only"]
            and frozen["identity"]["driver"]==sha(HERE/"solver.py")
            and sha(folder/"frozen.json")==status["frozen_sha"],"unverified C8 fit")
    ckpt=benchmark.load_export(folder/"solver.pth",done["solver"],SEED,pretrain)
    require(ckpt["config"]["load_checkpoint"] is None,"expected from-scratch fit")
    models={}
    for role in ("a","b"):
        data=fold(ckpt,role)
        require(c8_train.digest(data["ema"]["shadow"])==done["roles"][role],"role SHA")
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


def run_predictions(out,tokens,ops,models,reader):
    records=[]
    n=len(models)*c8_stats.REPEATS
    start=time.monotonic()
    progress(out,"predict",0,n,start)
    # Rotate job order between draws. Within each job rotate roles by batch.
    arms=list(models)
    for r in range(c8_stats.REPEATS):
        for name in arms[r:]+arms[:r]:
            tied,baseline=name.startswith("tied") or name=="original",name=="original"
            print("C8 live",name,r,flush=True)
            data,timing=c8_live.deploy(ops,models[name],reader,tokens,r,tied,baseline)
            c8_live.validate(data,r,tied,baseline)
            path=out/f"{name}-{r}.npz"
            np.savez_compressed(path,**data)
            records.append(dict(name=name,repeat=r,bank=sha(path),timing=timing))
            progress(out,"predict",len(records),n,start)
            del data
    return records

def replay(out,seal,questions,answers,maze):
    """Grade all raw slots after selection, checking the same-noise role changes."""
    n=len(questions)
    shape=(c8_stats.REPEATS,n,len(c8_stats.SELECTORS),len(c8_stats.METRICS))
    answers_by_policy=np.zeros((len(ARMS),len(POLICIES),*shape),bool)
    original=np.zeros((1,*shape),bool)
    changes={k:[] for k in ARMS}
    seen=set()
    start=time.monotonic()
    for rec in seal["records"]:
        key,r=rec["name"],rec["repeat"]
        baseline=key=="original"
        require(key in (*ARMS,"original") and r in range(c8_stats.REPEATS)
                and (key,r) not in seen,"unexpected deployment")
        path=out/f"{key}-{r}.npz"
        require(sha(path)==rec["bank"],"changed candidates")
        with np.load(path,allow_pickle=False) as data:
            grids,choices=c8_live.validate(data,r,key.startswith("tied") or baseline,baseline)
        require(len(grids)==n and grids.shape[-1]==questions.shape[-1],"inconsistent held-out records")
        # One call per unique maze-grid pair, across all combinations of both roles.
        flags=width_grade.grade(questions,answers,grids.reshape(n,-1,grids.shape[-1]),maze)
        flags=flags.reshape(*grids.shape[:3],3)
        dest=original if baseline else answers_by_policy[ARMS.index(key)]
        require(len(dest)==grids.shape[1],"policy axis")
        for p in range(len(dest)):
            dest[p,r]=width_grade.outcomes(flags[:,p],choices[:,p])
        if not baseline:
            changed=(grids[:,0]!=grids[:,3]).any(-1)
            changes[key].append(dict(repeat=r,slots=int(changed.size),slots_changed=int(changed.sum()),
                                     layouts_changed=int(changed.any(1).sum())))
        np.savez_compressed(out/f"grade-{key}-{r}.npz",flags=flags,choices=choices)
        seen.add((key,r))
        progress(out,"grade",len(seen),len(seal["records"]),start)
    require(len(seen)==(len(ARMS)+1)*c8_stats.REPEATS,"incomplete comparison")
    return answers_by_policy,original,changes


def compare(values,original):
    result=c8_stats.report(values)
    result["original"]=c8_stats._rate(original)
    result["first_draw_original"]=c8_stats._rate(original[:,:1])
    for arm,x in zip(ARMS,values,strict=True):
        result["contrasts"][arm+"_mix_vs_original"]=c8_stats._contrast(c8_stats._diff(x[1:3],original))
    return result


def main(args):
    out=args.out
    start=time.monotonic()
    require(len(set(args.parents))==len(ARMS)==4 and not (out/"sealed.json").exists()
            and not any(out.glob("*.npz")) and sha(args.test)==benchmark.TEST_SHA
            and ARMS==c8_train.ARMS and c8_stats.SELECTORS==width_grade.SELECTORS
            and c8_stats.METRICS==width_grade.METRICS, "bad comparison inputs")
    info=solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import backbone,pretrain
    from evaluators import common,maze
    lib=Path(pretrain.__file__).resolve().parent
    solver.source(lib)
    require(Path(maze.__file__).resolve()==lib/"evaluators/maze.py"
            and all(sha(lib/name)==v for name,v in benchmark.EVALUATOR.items())
            and all(sha(HERE/name)==v for name,v in contrast.HELPERS.items()),"upstream changed")
    reader=load_reader(args.reader)
    orig=follow.verify(args.original,SEED,HERE/"solver.py")
    require(orig["job"]=="9772335" and orig["solver"]==A1,"wrong original EBR")
    base=benchmark.load_export(args.original/"solver.pth",A1,SEED,pretrain)
    original=selector_eval.load_base(base,common)
    models={"original":{"a":original,"b":original}}
    fits=[]
    for arm,folder in zip(ARMS,args.parents,strict=True):
        models[arm],fit=restore(folder,arm,pretrain,common)
        fits.append(fit)
    require(len(set(v["initial_a"] for v in fits))==1 and fits[2]["initial_b"]==fits[3]["initial_b"]
            and len(set(v["solver"] for v in fits))==4,"inconsistent run identities")
    x=benchmark.field(args.test,"question")
    tokens=torch.as_tensor(x,device="cuda",dtype=torch.int32)
    with torch.autocast("cuda",enabled=False):
        records=run_predictions(out,tokens,backbone,models,reader)
    require(x.shape==(1000,900),"test grid dimensions")
    seal=dict(job=out.name,seed=SEED,code=sha(out/"code.txt"),fit_code=sha(HERE/"fit.txt"),
              original=orig,reader=LOCAL,reader_job=args.reader.name,reader_source=A3,fits=fits,
              policies=list(POLICIES),test=benchmark.TEST_SHA,records=records,steps=336,
              depth=42,serial_depth=84,environment=dict(**info,torch=str(torch.__version__),numpy=np.__version__))
    write(out/"sealed.json",seal)
    digest=sha(out/"sealed.json")
    print("C8 predictions sealed",digest,flush=True)
    seal=read(out/"sealed.json")
    answers=benchmark.field(args.test,"answer")
    v,orig,changes=replay(out,seal,x,answers,maze)
    require(sha(out/"sealed.json")==digest,"seal changed")
    np.savez_compressed(out/"outcomes.npz",roles=v,original=orig)
    result=compare(v,orig)
    replayed=result["first_draw_original"]["correct"]
    result.update(deployment=seal,role_changes=changes,elapsed=time.monotonic()-start,
                  matches_mix1_counts=replayed["local"][:2]==[884,946] and replayed["available"][0]==924,
                  sealed=digest,outcomes=sha(out/"outcomes.npz"))
    write(out/"aggregate.json",result)
    progress(out,"complete",1,1,start)
    print("C8 score",result["gate"],result["matches_mix1_counts"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("test","out","original","reader"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--parents",type=Path,nargs=4,required=True)
    main(cli.parse_args())
