"""Prediction-only W1 collection. Build the nested bank once per solver and draw."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch

if __package__:
    from . import benchmark, contrast, follow, selector_eval, solver, width_roll
else:
    import benchmark, contrast, follow, selector_eval, solver, width_roll

HERE = Path(__file__).parent
DEPTHS = (21,42,84,168)
WIDTHS = (32,32,16,8)
SEEDS, BATCH, ROWS = contrast.SEEDS, contrast.BATCH, contrast.ROWS
REPEATS = 3
require, sha, write = solver.require, solver.sha, solver.write


def draw(r,b):
    if not (0 <= r < REPEATS and 0 <= b < (ROWS+BATCH-1)//BATCH):
        raise ValueError("unregistered draw")
    return 176000000+100000*r+100*b


def batches(x):
    for b,t in enumerate(x.split(BATCH)):
        n=len(t)
        if n<BATCH:
            t=torch.cat((t,t[:1].expand(BATCH-n,-1)),0)
        yield b,t,n


@torch.no_grad()
def panels(ops,base,tokens,seed):
    """Eight to 168, eight more to 84 and another sixteen to 42."""
    parts=[[] for _ in DEPTHS]
    for depth,k,offset in ((168,8,0),(84,8,10),(42,16,20)):
        bank=width_roll.bank(ops,(base,),tokens,seed+offset,depth,(0,)*(k//4))
        for index,(g,e) in enumerate(zip(bank.y.split(k,1),bank.e.split(k,1),strict=True)):
            parts[index].append((g,e))
    return {f"{name}{t}":torch.cat([pair[i] for pair in units],1)
            for t,units in zip(DEPTHS,parts,strict=True) for i,name in enumerate(("y","e"))}


def validate(arrays,r,n=ROWS,cells=900):
    require(set(arrays)=={f"{v}{t}" for v in ("y","e") for t in DEPTHS}|{"draws"}
            and arrays["draws"].tolist()==[draw(r,i) for i in range((n+BATCH-1)//BATCH)],
            "wrong panels or draws")
    for t,k in zip(DEPTHS,WIDTHS,strict=True):
        g,e=arrays[f"y{t}"],arrays[f"e{t}"]
        require(g.shape==(n,k,cells) and g.dtype==np.uint8 and g.max()<=5
                and e.shape==(n,k) and e.dtype==np.float32 and np.isfinite(e).all(),
                "invalid predictions")


def setup(out):
    info=solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import backbone,pretrain
    from evaluators import common
    lib=Path(pretrain.__file__).resolve().parent
    solver.source(lib)
    require(all(sha(lib/name)==v for name,v in benchmark.EVALUATOR.items())
            and all(sha(HERE/name)==v for name,v in contrast.HELPERS.items()),
            "unexpected upstream helpers")
    return backbone,pretrain,common,dict(**info,torch=str(torch.__version__),numpy=np.__version__)


def load(folder,seed,pretrain,common):
    source=follow.verify(folder,seed,HERE/"solver.py")
    data=benchmark.load_export(folder/"solver.pth",source["solver"],seed,pretrain)
    return selector_eval.load_base(data,common),source


@torch.no_grad()
def collect(fit,seed,test,out):
    require(seed in SEEDS and not any(out.glob("*.npz")) and not (out/"sealed.json").exists(),
            "need fresh output folder")
    ops,pretrain,common,env=setup(out)
    base,source=load(fit,seed,pretrain,common)
    require(sha(test)==benchmark.TEST_SHA,"wrong test data")
    tokens=torch.as_tensor(benchmark.field(test,"question"),device="cuda",dtype=torch.int32)
    require(tokens.shape==(ROWS,900),"test layout order")
    total=REPEATS*((ROWS+BATCH-1)//BATCH)
    print("bank probe",seed,flush=True)
    audit=width_roll.probe(ops,(base,),tokens[:BATCH],draw(0,0))
    manifest=dict(job=out.parent.name,source=source,env=env,probe=audit,test=sha(test),
                  code=sha(out.parent/"code.txt"),batch=BATCH,rows=ROWS,depths=DEPTHS,
                  widths=WIDTHS,executed_per_repeat=(ROWS+(-ROWS)%BATCH)*2688,panels=[])
    start=time.monotonic()
    count=0
    for r in range(REPEATS):
        rows=[]
        for b,t,n in batches(tokens):
            result=panels(ops,base,t,draw(r,b))
            rows.append({k:v[:n].cpu().numpy() for k,v in result.items()})
            if b==0 and r==0:
                again=panels(ops,base,t,draw(r,b))
                require(all(torch.equal(v,again[k]) for k,v in result.items()),"warm-up replay")
                del again
            count+=1
            if count in (1,5) or count%8==0 or count==total:
                elapsed=time.monotonic()-start
                rec=dict(stage="bank",step=count,total=total,seconds=elapsed,
                         eta_minutes=elapsed*(total-count)/count/60,
                         peak_bytes=torch.cuda.max_memory_allocated())
                write(out/"progress.json",rec)
                print("bank",seed,rec,flush=True)
        data={k:np.concatenate([v[k] for v in rows]) for k in rows[0]}
        data["draws"]=np.array([draw(r,b) for b in range(len(rows))])
        validate(data,r)
        path=out/f"panel-{r}.npz"
        np.savez_compressed(path,**data)
        manifest["panels"].append(dict(repeat=r,sha256=sha(path)))
        del data,rows
    manifest["seconds"]=time.monotonic()-start
    write(out/"sealed.json",manifest)
    print("bank sealed",sha(out/"sealed.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,required=True)
    for key in ("test","out","fit"):
        cli.add_argument("--"+key,type=Path,required=True)
    collect(**vars(cli.parse_args()))
