"""W1. Read all policies on sealed banks, time live replays, then grade once."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

if __package__:
    from . import selection, width_bank as wb, width_grade as grade, width_stats as stats, width_time
    from ..answer_archive import budget
else:
    import selection, width_bank as wb, width_grade as grade, width_stats as stats, width_time
    import budget

require, sha, write = wb.require, wb.sha, wb.write
SEEDS, BATCH, REPEATS = wb.SEEDS, wb.BATCH, wb.REPEATS
BLOCK = sum(wb.WIDTHS)
READS = {"save_w8d42": (21,42), "save_w4d84": (21,42,84),
         "save_w8d84": (42,84), "save_w16d84": (42,84)}


def read(path):
    return json.loads(path.read_text())


def columns(key, anchor, direction=1):
    """Flat columns are ordered by solver, then depth, then original slot."""
    require(key in stats.POLICIES and anchor in range(3) and direction in (1,2)
            and (key in stats.MIXED or direction == 1), "unknown policy")
    k, t = map(int,re.fullmatch(r"(?:mix_|save_)?w(\d+)d(\d+)",key).groups())
    cols = []
    for depth in READS.get(key,(t,)):
        j = wb.DEPTHS.index(depth)
        require(k <= wb.WIDTHS[j], "unobserved slot")
        offset = sum(wb.WIDTHS[:j])
        for slot in range(k):
            donor = key in stats.MIXED and slot >= k//2
            model = (anchor+direction*donor) % 3
            cols.append(model*BLOCK + offset + slot)
    return cols


def plans(anchor):
    for key in stats.POLICIES:
        mixed = key in stats.MIXED
        for direction in ((1,2) if mixed else (1,)):
            pos = 2*anchor+direction-1 if mixed else anchor
            label = key if direction==1 else key+"_reverse"
            yield key, pos, label, columns(key,anchor,direction)


def validate(grids, energy, scores, keep, picks):
    """Reconstruct stable duplicate winners, raw multiplicities and all three choices."""
    n,k = energy.shape
    require(grids.shape[:2]==(n,k) and scores.shape==keep.shape==(n,k)
            and picks.shape==(n,3) and picks.dtype==np.uint8 and keep.dtype==bool
            and scores.dtype==energy.dtype==np.float32 and np.isfinite(scores).all()
            and np.isfinite(energy).all(), "invalid archive")
    expected = np.zeros_like(keep)
    vote = np.zeros_like(keep)
    for i,(y,e) in enumerate(zip(grids,energy,strict=True)):
        groups = {}
        for j,g in enumerate(y):
            groups.setdefault(g.tobytes(),[]).append(j)
        best = max(map(len,groups.values()))
        for group in groups.values():
            winner = min(group,key=e.__getitem__)
            expected[i,winner] = True
            vote[i,winner] = len(group)==best
    require(np.array_equal(keep,expected), "wrong duplicate representative")
    selected = np.stack((np.where(expected,scores,-np.inf).argmax(1),
                         np.where(vote,energy,np.inf).argmin(1),
                         np.where(expected,energy,np.inf).argmin(1)),1)
    require(np.array_equal(picks,selected), "choices did not replay")


@torch.no_grad()
def decide(reader,tokens,grids,energy):
    require(not reader.training and not reader.clock.any(), "reader must be frozen and clock blind")
    chunks = []
    for b,x,n in wb.batches(tokens):
        def batch(v):
            a = torch.as_tensor(v[b*BATCH:b*BATCH+n],device=x.device)
            return a if n==BATCH else torch.cat((a,a[:1].expand(BATCH-n,*a.shape[1:])))
        y,e = batch(grids),batch(energy)
        d = budget.visible(reader,x,y,e,y.size(1),42)
        votes = (y[:,:,None] == y[:,None,:]).all(-1).sum(-1)
        allowed = d.keep & (votes == votes.amax(1,keepdim=True))
        picks = torch.stack((d.choose(),e.masked_fill(~allowed,torch.inf).argmin(1),
                             e.masked_fill(~d.keep,torch.inf).argmin(1)),1)
        chunks.append((d.score[:n], d.keep[:n], picks[:n].byte()))
    data = tuple(torch.cat(v).cpu().numpy() for v in zip(*chunks,strict=True))
    validate(grids,energy,*data)
    return data


def reader_from(parent,source,fit_hash,device):
    done = read(parent/"done.json")
    bank = read(parent/"bank/sealed.json")
    seed = source["seed"]
    require(done["job"]==bank["job"]==parent.name and done["seed"]==seed
            and done["solver_job"]==source["job"] and done["status"]==source["status"]
            and done["training_only"] and done["reader_job"]=="9774300"
            and done["replayed_42_batches"]==10 and done["clock"]=="blind"
            and done["step"]==9600 and done["sha256"]==sha(parent/"final.pt")
            and bank["test"]==wb.benchmark.TEST_SHA and bank["source"]==source
            and done["code"]==bank["code"]==fit_hash==sha(parent/"code.txt")
            and bank["rows"]==wb.ROWS and bank["batch"]==BATCH
            and tuple(bank["depths"])==wb.DEPTHS and tuple(bank["widths"])==wb.WIDTHS
            and len(bank["panels"])==REPEATS
            and all(bank["probe"][k] for k in ("matched_initial","matched_noise",
                "mix1_replay","canonical_endpoint_replay","packed_native_replay")), "wrong parent")
    ckpt = torch.load(parent/"final.pt",map_location="cpu",weights_only=True)
    require(all(ckpt[k]==done[k] for k in ("seed","step","clock","code")), "weight identity")
    reader = selection.LocalReader()
    reader.load_state_dict(ckpt["reader"],strict=True)
    reader.clock.zero_()
    reader = reader.to(device=device,memory_format=torch.channels_last).eval().requires_grad_(False)
    receipt = dict(job=parent.name,seed=seed,source=source,reader=done["sha256"],
                   fit=sha(parent/"done.json"),bank=sha(parent/"bank/sealed.json"),
                   panels=bank["panels"],probe=bank["probe"],train_seconds=done["train_seconds"],
                   parameters=done["parameters"],reserved=done["reserved"])
    return reader,receipt

def panel(parents,receipts,r):
    inputs = []
    for path,info in zip(parents,receipts,strict=True):
        f = path/"bank"/f"panel-{r}.npz"
        require(info["job"]==path.name and info["panels"][r]==dict(repeat=r,sha256=sha(f)),
                "wrong panel identity")
        with np.load(f,allow_pickle=False) as data:
            arrays = dict(data)
        wb.validate(arrays,r)
        inputs.append(arrays)
    return tuple(np.concatenate([bank[f"{kind}{t}"] for bank in inputs for t in wb.DEPTHS],1)
                 for kind in ("y","e"))


def progress(out,stage,step,total,start):
    elapsed = time.monotonic()-start
    eta = elapsed*(total-step)/step/60 if step else None
    record = dict(stage=stage,step=step,total=total,seconds=elapsed,eta_minutes=eta)
    write(out/"progress.json",record)
    print(record,flush=True)


def narrow(y,e,cols):
    return y.take(cols,axis=1),e.take(cols,axis=1)


def choices(out,parents,receipts,readers,tokens):
    start = time.monotonic()
    files = []
    progress(out,"select",0,9,start)
    for r in range(REPEATS):
        y,e = panel(parents,receipts,r)
        for anchor,reader in enumerate(readers):
            data = {}
            for _,_,name,cols in plans(anchor):
                values = decide(reader,tokens,*narrow(y,e,cols))
                for field,v in zip(("score","keep","picks"),values,strict=True):
                    data[name+"_"+field] = v
            path = out/f"decisions-{r}-{SEEDS[anchor]}.npz"
            np.savez_compressed(path,**data)
            files.append(dict(name=path.name,sha256=sha(path)))
            progress(out,"select",len(files),9,start)
        del y,e
    return files


def reopen(out,seal,r,i):
    item = seal["decisions"][r*3+i]
    path = out/f"decisions-{r}-{SEEDS[i]}.npz"
    require(item==dict(name=path.name,sha256=sha(path)), "decisions changed")
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def times(out,parents,seal,ops,bases,readers,tokens):
    start = time.monotonic()
    timing = {}
    progress(out,"time",0,3,start)
    y,e = panel(parents,seal["fits"],0)
    for i,reader in enumerate(readers):
        records = reopen(out,seal,0,i)
        def getbank(key,b):
            s = slice(b*BATCH,(b+1)*BATCH)
            return (*narrow(y[s],e[s],columns(key,i)),records[key+"_picks"][s,0])
        models = tuple(bases[(i+j)%3] for j in range(3))
        timing[str(SEEDS[i])] = width_time.measure(
            ops,models,reader,tokens,lambda b: wb.draw(0,b),getbank)
        progress(out,"time",i+1,3,start)
        write(out/"timing.json",timing)
    return timing


def replay(out,parents,seal,questions,answers,maze):
    start = time.monotonic()
    outcomes = {key:np.zeros((6 if key in stats.MIXED else 3,REPEATS,len(questions),4,3),bool)
                for key in stats.POLICIES}
    progress(out,"grade",0,REPEATS,start)
    for r in range(REPEATS):
        y,e = panel(parents,seal["fits"],r)
        flags = grade.grade(questions,answers,y,maze)
        np.savez_compressed(out/f"grade-{r}.npz",flags=flags)
        for i in range(3):
            records = reopen(out,seal,r,i)
            for key,pos,name,cols in plans(i):
                values = [records.pop(name+"_"+v) for v in ("score","keep","picks")]
                validate(*narrow(y,e,cols),*values)
                outcomes[key][pos,r] = grade.outcomes(flags[:,cols],values[-1])
            require(not records,"unexpected decisions")
        del y,e
        progress(out,"grade",r+1,REPEATS,start)
    np.savez_compressed(out/"outcomes.npz",**outcomes)
    return stats.report(outcomes)

def main(out,test,parents,solvers):
    start = time.monotonic()
    require(len(set(parents))==len(set(solvers))==3 and not (out/"sealed.json").exists()
            and not any(out.glob("*.npz")) and sha(test)==wb.benchmark.TEST_SHA
            and tuple(SEEDS)==stats.SEEDS and grade.METRICS==stats.METRICS
            and grade.SELECTORS==stats.SELECTORS and wb.ROWS==stats.N
            and REPEATS==stats.REPEATS, "invalid experiment")
    ops,pretrain,common,env = wb.setup(out)
    from evaluators import maze
    require(Path(maze.__file__).resolve()==Path(pretrain.__file__).resolve().parent/"evaluators/maze.py",
            "wrong evaluator")
    fit_hash = sha(wb.HERE/"fit.txt")
    bases,readers,fits = [],[],[]
    for seed,solver,parent in zip(SEEDS,solvers,parents,strict=True):
        base,source = wb.load(solver,seed,pretrain,common)
        reader,receipt = reader_from(parent,source,fit_hash,"cuda")
        bases.append(base)
        readers.append(reader)
        fits.append(receipt)
    require(len({v["source"]["solver"] for v in fits})==3,"duplicate solver")
    questions = wb.benchmark.field(test,"question")
    tokens = torch.as_tensor(questions,device="cuda",dtype=torch.int32)
    seal = dict(job=out.name,test=sha(test),code=sha(out/"code.txt"),fit_code=fit_hash,
                environment=env,fits=fits,policies=list(stats.POLICIES),
                metrics=list(stats.METRICS),selectors=list(stats.SELECTORS),
                draws=[[wb.draw(r,b) for b in range((wb.ROWS+BATCH-1)//BATCH)] for r in range(REPEATS)],
                decisions=choices(out,parents,fits,readers,tokens))
    write(out/"sealed.json",seal)
    digest = sha(out/"sealed.json")
    print("sealed choices",digest,flush=True)
    timing = times(out,parents,seal,ops,bases,readers,tokens)
    require(digest==sha(out/"sealed.json"), "seal changed during live replay")
    seal = read(out/"sealed.json")
    answers = wb.benchmark.field(test,"answer")
    result = replay(out,parents,seal,questions,answers,maze)
    result.update(sealed=digest,deployment=seal,timing=timing,timing_sha=sha(out/"timing.json"),
                  outcomes=sha(out/"outcomes.npz"),elapsed=time.monotonic()-start)
    write(out/"aggregate.json",result)
    progress(out,"complete",1,1,start)
    print("W1",result["passes"],result["contrasts"][stats.PRIMARY]["local_exact"],flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("test","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    for key in ("solvers","parents"):
        cli.add_argument("--"+key,type=Path,nargs=3,required=True)
    main(**vars(cli.parse_args()))
