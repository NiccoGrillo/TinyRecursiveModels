"""C11. Seal every prediction across all solvers and draws before grading."""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
import torch

if __package__:
    from . import (benchmark, contrast, follow, selector_eval, solver, width_grade,
                   c11_model as model, c11_stats as stats, c11_live as live, c11_train as train)
else:
    import benchmark, contrast, follow, selector_eval, solver, width_grade
    import c11_model as model, c11_stats as stats, c11_live as live, c11_train as train

ARMS, SEEDS = model.ARMS, contrast.SEEDS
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


# Original and pooled independent partner counts on the exact same streams.
# Each pair contains available and returned, in exact / strict / shortest order.
EXPECTED = {
    "17": dict(original=[[2769,2867,2867],[2643,2824,2824]],
               ensemble=[[5710,5856,5856],[5379,5745,5745]]),
    "53": dict(original=[[2775,2872,2872],[2604,2813,2813]],
               ensemble=[[5695,5850,5850],[5320,5694,5694]]),
    "107": dict(original=[[2796,2901,2901],[2726,2900,2900]],
                ensemble=[[5712,5870,5871],[5474,5865,5868]]),
}


def restore(folder, arm, device="cuda"):
    done = read(folder/"done.json")
    config = read(folder/"config.json")
    audit = read(folder/"audit.json")
    trace = read(folder/"trace.json")
    code = sha(HERE/"fit.txt")
    expected = train.identity(arm, code)
    require(folder.name.isdecimal() and folder.name==done["job"] and done["arm"]==arm
            and done["step"]==trace[-1]["step"]==train.STEPS==sum(t["updates"] for t in trace)
            and config["identity"]==expected and config["training_only"] is True
            and sha(folder/"code.txt")==code and audit["initial"]==config["initial"]!=done["ema"]
            and done["seconds"]==trace[-1]["fit_seconds"]>0
            and all(audit[k] is True for k in ("zero_parity","forward_parity","frozen"))
            and audit["gen_grad"]>0 and audit["field_grad"]>0
            and all(sha(folder/(k+".json"))==done[k] for k in ("trace","audit","config"))
            and sha(folder/"final.pt")==done["weights"], "generator training receipt")
    require({t["job"]:t["weights"] for t in config["teachers"]}==train.TEACHERS
            and len(config["teachers"])==4, "wrong held-out teachers")
    payload = torch.load(folder/"final.pt",map_location="cpu",weights_only=True)
    require(payload["identity"]==expected and payload["step"]==train.STEPS
            and all(torch.isfinite(v).all() for v in payload["ema"].values()), "generator export")
    gen = model.Generator(arm)
    gen.load_state_dict(payload["ema"],strict=True)
    require(train.folds.digest(gen)==done["ema"]
            and sum(v.numel() for v in gen.parameters())==train.PARAMS, "generator state")
    fields = ("job","arm","config","audit","trace","ema","weights","seconds","schedule")
    receipt = dict({k:done[k] for k in fields}, source=sha(folder/"receipts.sha256"),
                   initial=config["initial"],steps=train.STEPS,params=train.PARAMS,code=code)
    return gen.to(device).eval().requires_grad_(False), receipt


def progress(out,stage,i,n,start):
    elapsed=time.monotonic()-start
    item=dict(stage=stage,step=i,total=n,seconds=elapsed,
              eta_minutes=elapsed*(n-i)/i/60 if i else None)
    print(item,flush=True)
    write(out/"progress.json",item)


def predict(out, tokens, ops, models, originals, readers):
    start = time.monotonic()
    size = (len(tokens)+live.BATCH-1)//live.BATCH
    total = size * stats.REPEATS * len(SEEDS)
    progress(out,"predict",0,total,start)
    records = []
    for seed in SEEDS:
        for r in range(stats.REPEATS):
            def log(b):
                if b==1 or b%4==0 or b==size:
                    progress(out,"predict",len(records)*size+b,total,start)
            data,timing = live.deploy(ops, originals, models, readers[seed], tokens, seed, r, log)
            live.validate(data,seed,r,*tokens.shape)
            path = out/f"bank-{seed}-{r}.npz"
            np.savez_compressed(path,**data)
            records.append(dict(seed=seed,repeat=r,bank=sha(path),timing=timing))
            del data
        live.verify_swaps([v["timing"] for v in records if v["seed"]==seed])
    return records


def grade(out,seal,questions,answers,maze):
    start = time.monotonic()
    n,length = questions.shape
    rows = []
    records = seal["records"]
    pairs = [(s,r) for s in SEEDS for r in range(stats.REPEATS)]
    require(seal["policies"]==list(live.NAMES) and seal["readers"]==list(live.READERS)
            and [(r["seed"],r["repeat"]) for r in records]==pairs,"wrong archive or order")
    for seed in SEEDS:
        live.verify_swaps([v["timing"] for v in records if v["seed"]==seed])
    for i,rec in enumerate(records):
        seed,r = pairs[i]
        path = out/f"bank-{seed}-{r}.npz"
        require(sha(path)==rec["bank"],"changed prediction bank")
        with np.load(path,allow_pickle=False) as archive:
            data = dict(archive)
        live.validate(data,seed,r,n,length)
        grids = data["grids"]
        swap = rec["timing"]["swap"]
        for array,key in ((grids[:,0,:4],"protected_sha256"),(data["swap_donors"],"swap_donors_sha256")):
            require(hashlib.sha256(array.tobytes(order="C")).hexdigest()==swap[key], "donor replay")
        full = width_grade.grade(questions,answers,grids.reshape(n,-1,length),maze)
        flags = full.reshape(*grids.shape[:-1],3)
        rows.append((flags.swapaxes(0,1),data["choices"].swapaxes(0,1)))
        progress(out,"grade",i+1,len(records),start)
        del data,grids
    def stack(arrays):
        merged = np.stack(arrays,axis=1)
        return merged.reshape(len(live.NAMES),len(SEEDS),stats.REPEATS,*merged.shape[2:])
    return {key:stack([row[i] for row in rows]) for i,key in enumerate(("flags","picks"))}


def analyze(flags,picks):
    result = stats.report(flags,picks,live.NAMES,live.READERS)
    observed = {}
    for seed in map(str, SEEDS):
        per = result["by_seed"][seed]
        def reference(keys):
            return [[sum(get(per[k][m]) for k in keys) for m in stats.METRICS]
                    for get in (lambda a:a["available"],lambda a:a["readers"]["local"]["returned"])]
        observed[seed] = dict(original=reference(("original",)),ensemble=reference(("next","previous")))
    result["replay"] = dict(expected=EXPECTED,observed=observed,matches=observed==EXPECTED)
    if observed!=EXPECTED:
        result.update(positive_coverage=False,positive_return=False,system_passes=False)
    return result


def main(args):
    out=args.out
    start=time.monotonic()
    require(len(set(args.parents))==len(ARMS)==4 and not (out/"sealed.json").exists()
            and not any(out.glob("*.npz")) and sha(args.test)==benchmark.TEST_SHA
            and SEEDS==live.SEEDS==stats.SEEDS and live.READERS==stats.READERS
            and live.NAMES==stats.NAMES and ARMS==live.ARMS
            and stats.METRICS==width_grade.METRICS, "bad comparison inputs")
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
    readers = {seed:load_reader(args.reader,seed) for seed in SEEDS}
    for seed,folder in zip(SEEDS,args.originals,strict=True):
        job,digest,_ = PINS[seed]
        orig = follow.verify(folder,seed,HERE/"solver.py")
        require(orig["job"]==job and orig["solver"]==digest,"wrong original EBR")
        ckpt = benchmark.load_export(folder/"solver.pth",digest,seed,pretrain)
        originals[seed] = selector_eval.load_base(ckpt,common)
        sources.append(orig)
    for arm,folder in zip(ARMS,args.parents,strict=True):
        models[arm],receipt = restore(folder,arm)
        fits.append(receipt)
    require(len({f["initial"] for f in fits})==len({f["schedule"] for f in fits})==1
            and len({f["ema"] for f in fits})==len(fits), "unmatched fits or duplicate parameters")
    x = benchmark.field(args.test,"question")
    require(x.shape==(1000,900),"test grid dimensions")
    tokens = torch.as_tensor(x,device="cuda",dtype=torch.int32)
    with torch.autocast("cuda",enabled=False):
        records = predict(out,tokens,backbone,models,originals,readers)
    seal = dict(job=out.name,code=sha(out/"code.txt"),fit_code=sha(HERE/"fit.txt"),anchors=sources,
                reader_job=args.reader.name,reader_source=A3,reader={str(s):PINS[s][2] for s in SEEDS},
                fits=fits,test=benchmark.TEST_SHA,records=records,steps=336,depth=42,serial_depth=84,
                seeds=list(SEEDS),policies=list(live.NAMES),readers=list(live.READERS),
                environment=dict(**info,torch=str(torch.__version__),numpy=np.__version__))
    write(out/"sealed.json",seal)
    digest = sha(out/"sealed.json")
    print("C11 predictions sealed",digest,flush=True)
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
        print("C11 strict",k,entry["n"],entry["available"],entry["available_pct"],
              local["returned"],local["returned_pct"],local["retrieval_pct"],flush=True)
    print("C11 native controls reproduced",result["replay"]["matches"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("test","out","reader"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--parents",type=Path,nargs=4,required=True)
    cli.add_argument("--originals",type=Path,nargs=3,required=True)
    main(cli.parse_args())
