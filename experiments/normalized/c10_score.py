"""C10 matched one-seed Maze-Hard study. Seal all predictions before loading answers."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import (benchmark, contrast, follow, selector_eval, solver, width_grade, c10_model,
                   c10_stats, c10_live as live, c10_train as train, c10_diagnostic as diagnostic)
else:
    import benchmark, contrast, follow, selector_eval, solver, width_grade, c10_model, c10_stats
    import c10_live as live, c10_train as train, c10_diagnostic as diagnostic

ARMS, SEEDS = train.ARMS, contrast.SEEDS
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
require, sha, write, read = solver.require, solver.sha, solver.write, train.read


def load_reader(folder,seed):
    require(folder.name=="9787808" and sha(folder/"aggregate.json")==A3,"A3 receipt")
    info = read(folder/"aggregate.json")
    require(info["code"]==sha(folder/"code.txt")==sha(HERE/"training.txt")
            and str(info["job"])==folder.name,"A3 training source")
    models,digests = selector_eval.models(folder,seed,info)
    require(digests["local"]==PINS[seed][2] and models["local"].use_energy,"wrong reader")
    return models["local"].reader


def share(base, other):
    """Reuse the actual frozen EBR parameters in the auxiliary model view."""
    original = dict(base.named_parameters())
    require(original.keys()==dict(other.named_parameters()).keys(),"different EBR structure")
    for name,p in list(other.named_parameters()):
        require(torch.equal(p,original[name]) and not p.requires_grad,"different EBR weights")
        module,_,attr = name.rpartition(".")
        setattr(other.get_submodule(module),attr,original[name])
    require(all(p is original[k] for k,p in other.named_parameters()),"sharing failed")


def restore(folder,arm,expected_anchor,base,export,common):
    done = read(folder/"done.json")
    identity = train.identity(arm,sha(HERE/"fit.txt"))
    checks = read(folder/"checkpoints.json")
    first = read(folder/"c10.json")
    require(all(done[k]==v for k,v in first.items()) and done["job"]==folder.name
            and done["step"]==train.STEPS and done["training_only"] is True
            and done["identity"]==identity and sha(folder/"code.txt")==identity["code"]
            and done["progress"]==sha(folder/"progress.json")
            and done["gradient"]==sha(folder/"gradients.json")
            and done["checkpoints"]==checks and set(checks)==set(done["anchors"])==
                {str(k) for k in range(train.INTERVAL,train.STEPS+1,train.INTERVAL)},
            "unverified generator training")
    path = folder/f"gen-{train.STEPS}.pt"
    record = checks[str(train.STEPS)]
    require(sha(path)==record["sha"] and record["anchor"]==expected_anchor,"generator receipt")
    payload = torch.load(path,weights_only=True,map_location="cpu")
    require(payload["identity"]==identity and payload["job"]==folder.name
            and payload["step"]==train.STEPS and payload["anchor"]==expected_anchor
            and train.digest(payload["ema"])==record["ema"]!=done["initial"]
            and all(torch.isfinite(p).all() for p in payload["ema"].values()),"invalid EMA")
    gen = c10_model.Generator(arm)
    gen.load_state_dict(payload["ema"],strict=True)
    require(sum(v.numel() for v in gen.parameters())==done["parameters"]["extra"]==46976,
            "wrong generator size")
    alt = selector_eval.load_base(export,common)
    share(base,alt)
    gen = gen.to(device="cuda")
    alt = c10_model.install(alt,gen).eval().requires_grad_(False)
    require(train.digest(dict(gen.named_parameters()))==record["ema"],"loaded generator changed")
    fit = dict(job=folder.name,arm=arm,source=sha(folder/"receipts.sha256"),weights=record["sha"],
               ema=record["ema"],anchor=expected_anchor,anchors=done["anchors"],parameters=done["parameters"],
               initial=done["initial"],steps=train.STEPS,seconds=read(folder/"progress.json")["fit_seconds"])
    return (alt,gen),fit


@torch.no_grad()
def code_summary(gen,tokens):
    """Check that the maze affects the coefficients even at solver precision."""
    groups = []
    for batch in tokens.split(live.BATCH):
        n = len(batch)
        x = live.pad(batch)
        ids = live.roll._packed(torch.arange(4,device=x.device).expand(live.BATCH,4))
        v = gen(x.repeat(4,1),ids)
        groups.append(v.reshape(4,live.BATCH,4,-1)[[0,2,1,3],:n].transpose(0,1))
    codes = torch.cat(groups)
    require(torch.isfinite(codes).all(),"nonfinite fitted gates")
    actual = codes.bfloat16()
    shifted = torch.cat([c.roll(1,0) for c in actual.split(live.BATCH)])
    return dict(puzzles=len(tokens),rms=float(codes.square().mean().sqrt()),
                between_puzzles=float(codes.std(0,unbiased=False).mean()),
                between_queries=float(codes.std(1,unbiased=False).mean()),
                changed_coefficients_fraction=float((actual!=shifted).float().mean()),
                changed_attempts=int((actual!=shifted).flatten(2).any(2).sum()))


def progress(out,stage,i,n,start):
    elapsed=time.monotonic()-start
    item=dict(stage=stage,step=i,total=n,seconds=elapsed,
              eta_minutes=elapsed*(n-i)/i/60 if i else None)
    print(item,flush=True)
    write(out/"progress.json",item)


def predict(out,tokens,ops,models,originals,reader):
    records = []
    start = time.monotonic()
    size = (len(tokens)+live.BATCH-1)//live.BATCH
    total = size*c10_stats.REPEATS
    progress(out,"predict",0,total,start)
    for r in range(c10_stats.REPEATS):
        def log(b):
            if b==1 or b%4==0 or b==size:
                progress(out,"predict",r*size+b,total,start)
        data, timing = live.deploy(ops,originals,models,reader,tokens,r,log)
        live.validate(data,r,*tokens.shape)
        path = out/f"bank-{r}.npz"
        np.savez_compressed(path,**data)
        records.append(dict(repeat=r,bank=sha(path),timing=timing))
        del data
    return records


def grade(out,seal,questions,answers,maze):
    start = time.monotonic()
    n,length = questions.shape
    rows = []
    require(len(seal["records"])==c10_stats.REPEATS and seal["policies"]==list(live.NAMES)
            and seal["readers"]==list(live.READERS),"wrong archive size or labels")
    for r,rec in enumerate(seal["records"]):
        path = out/f"bank-{r}.npz"
        require(r==rec["repeat"] and sha(path)==rec["bank"],"changed prediction bank")
        with np.load(path,allow_pickle=False) as archive:
            data = dict(archive)
        live.validate(data,r,n,length)
        grids = data["grids"]
        early = data["early"]
        merged = np.concatenate((grids.reshape(n,-1,length),early.reshape(n,-1,length)),axis=1)
        full = width_grade.grade(questions,answers,merged,maze)
        flags = full[:,:-8].reshape(*grids.shape[:-1],3)
        seen = full[:,-8:].reshape(*early.shape[:-1],3)
        rows.append((flags.swapaxes(0,1),data["choices"].swapaxes(0,1),seen,data["masks"]))
        progress(out,"grade",r+1,c10_stats.REPEATS,start)
        del data,merged,grids,early
    return {k:np.stack([v[i] for v in rows],axis=int(i<2))
            for i,k in enumerate(("flags","picks","early","masks"))}


def analyze(flags,picks,early,masks):
    result = c10_stats.report(flags,picks,live.NAMES,live.READERS)
    extra = diagnostic.report(flags,picks,early,masks,live.NAMES,live.READERS)
    primary = result["contrasts"]["slots_vs_original"]["strict"]
    found = primary["available"]["paired_ci95_pp"]
    solved = primary["readers"]["local"]["returned"]["paired_ci95_pp"]
    # Reproduce the earlier native reference. A mismatch suspends claims, retaining all data.
    expected = {"original":([2769,2867,2867],[2643,2824,2824]),
                "ensemble":([5710,5856,5856],[5379,5745,5745])}
    def raw(group):
        metrics = [[result["rates"][k][m] for k in group] for m in c10_stats.METRICS]
        return ([sum(r["available"] for r in rows) for rows in metrics],
                [sum(r["readers"]["local"]["returned"] for r in rows) for rows in metrics])
    controls = dict(original=raw(("original",)),ensemble=raw(("next","previous")))
    reproduced = controls==expected
    result.update(diagnostic=extra, replay=dict(expected=expected,observed=controls,matches=reproduced),
                  primary="slots_vs_original",endpoint="strict",
                  positive_coverage=bool(reproduced and found and found[0]>0),
                  positive_return=bool(reproduced and solved and solved[0]>0))
    return result


def main(args):
    out=args.out
    start=time.monotonic()
    require(len(set(args.parents))==len(ARMS)==4 and not (out/"sealed.json").exists()
            and not any(out.glob("*.npz")) and sha(args.test)==benchmark.TEST_SHA
            and SEEDS==live.mix.SEEDS and live.READERS==diagnostic.READERS
            and live.NAMES==diagnostic.NAMES and c10_stats.METRICS==width_grade.METRICS,
            "bad comparison inputs")
    info=solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    import backbone,pretrain
    from evaluators import common,maze
    lib=Path(pretrain.__file__).resolve().parent
    solver.source(lib)
    require(Path(maze.__file__).resolve()==lib/"evaluators/maze.py"
            and all(sha(lib/name)==v for name,v in benchmark.EVALUATOR.items())
            and all(sha(HERE/name)==v for name,v in contrast.HELPERS.items()),"upstream changed")
    originals,models = {},{}
    sources,fits = [],[]
    reader = load_reader(args.reader,live.SEED)
    for seed,folder in zip(SEEDS,args.originals,strict=True):
        job,digest,_ = PINS[seed]
        orig = follow.verify(folder,seed,HERE/"solver.py")
        require(orig["job"]==job and orig["solver"]==digest,"wrong original EBR")
        ckpt = benchmark.load_export(folder/"solver.pth",digest,seed,pretrain)
        if seed==live.SEED:
            export = ckpt
            require(orig["status"]==train.STATUS and digest==train.EXPORT,"wrong anchor")
        originals[seed] = selector_eval.load_base(ckpt,common)
        sources.append(orig)
    anchor = train.digest(export["ema"]["shadow"])
    for arm,folder in zip(ARMS,args.parents,strict=True):
        models[arm],fit = restore(folder,arm,anchor,originals[live.SEED],export,common)
        fits.append(fit)
    require(len({f["initial"] for f in fits})==1 and len({f["ema"] for f in fits})==4
            and all(f["anchors"]==fits[0]["anchors"] for f in fits),"unmatched source or initialization")
    x = benchmark.field(args.test,"question")
    require(x.shape==(1000,900),"test grid dimensions")
    tokens = torch.as_tensor(x,device="cuda",dtype=torch.int32)
    with torch.autocast("cuda",enabled=False):
        codes = {k:code_summary(g,tokens) for k,(_,g) in models.items()}
        records = predict(out,tokens,backbone,models,originals,reader)
    seal = dict(job=out.name,code=sha(out/"code.txt"),fit_code=sha(HERE/"fit.txt"),anchors=sources,
                reader_job=args.reader.name,reader_source=A3,reader=PINS[live.SEED][2],fits=fits,
                test=benchmark.TEST_SHA,records=records,steps=336,depth=42,serial_depth=84,
                seed=live.SEED,policies=list(live.NAMES),readers=list(live.READERS),codes=codes,
                environment=dict(**info,torch=str(torch.__version__),numpy=np.__version__))
    write(out/"sealed.json",seal)
    digest = sha(out/"sealed.json")
    print("C10 predictions sealed",digest,flush=True)
    seal = read(out/"sealed.json")
    answers = benchmark.field(args.test,"answer")
    rows = grade(out,seal,x,answers,maze)
    require(sha(out/"sealed.json")==digest,"seal changed")
    np.savez_compressed(out/"outcomes.npz",**rows)
    result = analyze(**rows)
    result.update(deployment=seal,elapsed=time.monotonic()-start,
                  sealed=digest,outcomes=sha(out/"outcomes.npz"))
    write(out/"aggregate.json",result)
    progress(out,"complete",1,1,start)
    for k in live.NAMES:
        entry = result["rates"][k]["strict"]
        local = entry["readers"]["local"]
        print("C10 strict",k,entry["n"],entry["available"],entry["available_pct"],
              local["returned"],local["returned_pct"],local["retrieval_pct"],flush=True)
    print("C10 native controls reproduced",result["replay"]["matches"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("test","out","reader"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--parents",type=Path,nargs=4,required=True)
    cli.add_argument("--originals",type=Path,nargs=3,required=True)
    main(cli.parse_args())
