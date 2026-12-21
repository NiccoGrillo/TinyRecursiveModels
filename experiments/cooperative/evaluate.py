"""C3 paired inference only. Do not mount a test CSV in CASES.

python -u evaluate.py DATA READERS CASES RUN SEED --fresh-sha HASH \
    --fit private EMA_FILE HASH --fit single EMA_FILE HASH --fit linked EMA_FILE HASH \
    [--shard I --shards K]

CASES contains fresh.json and questions.bin. RUN is the numeric Slurm job
directory. All seven policies run separately, including their first waves.
Predictions and timing data stay private. No correctness labels enter this script.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from .controller import Controller, K
    from . import rollout
else:
    from controller import Controller, K
    import rollout


HERE = Path(__file__).resolve().parent
TRAINED = ("private","single","linked")
SENSITIVITY = ("off","swap","marginal")
METHODS = ("native",*TRAINED,*SENSITIVITY)
COUNT, BATCH, LENGTH = 32768,16,900
SEEDS = (17,53)
STEPS = 6000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def bounds(shard, shards):
    batches = COUNT//BATCH
    require(COUNT % BATCH == 0 and 0 <= shard < shards <= batches, "invalid batch partition")
    return batches*shard//shards, batches*(shard+1)//shards


def draws(seed, batch):
    require(seed in SEEDS and 0 <= batch < COUNT//BATCH, "unregistered evaluation draw")
    source = 231000000+1000000*seed+100*batch
    return source,source+20


def inputs(root, expected, first, stop):
    """Authenticate input-only bytes against the registered full schedule."""
    metadata = root/"fresh.json"
    require(digest(metadata) == expected, "changed cohort manifest")
    manifest = json.loads(metadata.read_text())
    require(manifest["d4_disjoint"] is True and manifest["test"]["rows"] == COUNT
            and manifest["test"]["seed"] == 62092117, "unexpected fresh cohort")
    batches = COUNT//BATCH
    plan = [[fit,b,*draws(fit,b)] for fit in SEEDS for b in range(batches)]
    raw = json.dumps(plan,separators=(",",":")).encode("ascii")
    schedule = manifest["draws"]
    require(schedule["schedule_sha256"] == hashlib.sha256(raw).hexdigest()
            and schedule["batch"] == BATCH and schedule["batches_per_fit"] == batches
            and schedule["fits"] == list(SEEDS) and schedule["recipient_noise_offsets"] == [7,8]
            and 0 <= first < stop <= batches, "incorrect inference schedule")
    data = (root/"questions.bin").read_bytes()
    require(len(data) == COUNT*LENGTH and hashlib.sha256(data).hexdigest()
            == manifest["questions_sha256"], "wrong questions file")
    raw = data[first*BATCH*LENGTH:stop*BATCH*LENGTH]
    require(not raw.strip(b"# SG"), "unexpected question token")
    ids = raw.translate(bytes.maketrans(b"# SG",bytes([1,2,3,4])))
    return np.frombuffer(ids,dtype=np.uint8).reshape(-1,LENGTH).copy(), manifest


def checkpoint(path, sha, seed, arm, sources):
    require(digest(path) == sha, "wrong final EMA digest")
    state = torch.load(path,weights_only=True,map_location="cpu")
    require(set(state) == {"config","step","level","controller"}, "expected final EMA export")
    cfg = state["config"]
    require(state["step"] == STEPS and cfg["seed"] == seed and cfg["arm"] == arm,
            "wrong checkpoint arm, seed or step")
    code = cfg["code"]
    require(all(f in code and f in sources for f in ("controller.py","rollout.py","c3train.py"))
            and all(sources.get(name) == h for name,h in code.items() if name.endswith(".py")),
            "training dependencies changed")
    for section in ("level","controller"):
        require(state[section] and all(torch.isfinite(t).all() for t in state[section].values()),
                "empty or nonfinite EMA weights")
    return state


@dataclass
class Systems:
    base: object
    reader: object
    fits: dict
    source_bank: object


def restore(args, code):
    from branches import load_base, prime, SEEDS as BASES
    from c3train import frozen
    from pg_cache import source_bank

    require(len(args.fit) == 3 and {item[0] for item in args.fit} == set(TRAINED),
            "require exactly one final fit per arm")
    def solver():
        base = load_base(args.data,args.seed).requires_grad_(False)
        with torch.enable_grad():
            prime(base)
        return base.eval()

    base = solver()
    reader = frozen(args.readers,args.seed)
    require(reader.kind == "no_energy" and not reader.training, "need frozen energy-free reader")
    cfg = base.config
    require((cfg.board_height,cfg.board_width,cfg.vocab_size,cfg.hidden_size) == (30,30,6,256)
            and rollout.DEPTH == 42 and K == 4, "unexpected solver architecture")
    fits, history = {}, {}
    reader_sha = digest(args.readers/f"{args.seed}_no_energy_9600.pt")
    shared = None
    for arm,file,sha in args.fit:
        path = Path(file)
        state = checkpoint(path,sha,args.seed,arm,code)
        cfg_fit = {k:v for k,v in state["config"].items() if k != "arm"}
        if shared is None:
            shared = cfg_fit
        require(shared == cfg_fit and cfg_fit["steps"] == STEPS and cfg_fit["reader"] == reader_sha
                and list(BASES[args.seed]) == cfg_fit["origin"]["solver"],
                "mismatched fit, reader or solver")
        adapted = solver()
        adapted.level.load_state_dict(state["level"],strict=True)
        guide = Controller(cfg.hidden_size,cfg.vocab_size,(cfg.board_height,cfg.board_width))
        guide.load_state_dict(state["controller"],strict=True)
        fits[arm] = adapted,guide.cuda().eval().requires_grad_(False)
        history[arm] = dict(checkpoint=sha,job=path.parent.name,step=state["step"])
    provenance = dict(fits=history,source_solver=list(BASES[args.seed]),reader=reader_sha,
                      source_cache=shared["cache"])
    return Systems(base,reader,fits,source_bank),provenance


@torch.no_grad()
def execute(systems, x, draw, method):
    """Resident inputs to one selected grid. Replay checks and diagnostics follow timing."""
    require(method in METHODS, "unknown method")
    donors = systems.source_bank(systems.base,x,draw[0])
    if method == "native":
        base,net,arm = systems.base,None,"off"
    else:
        base,net = systems.fits["linked" if method in SENSITIVITY else method]
        arm = method
    recipient = rollout.deploy(base,net,x,donors["p"],draw[1],arm)
    grids = torch.cat((donors["grid"],recipient.grid),1)
    zeros = torch.zeros(grids.shape[:2],device=x.device)
    with torch.autocast(x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
        decision = systems.reader(x,grids,zeros,clocks=1)
    choice = decision.choose()
    answer = grids[torch.arange(len(x),device=x.device),choice]
    return grids,decision,choice,answer,recipient


def diagnostics(result, method):
    """Post-cast writes and reader internals only. No validity or quality tests."""
    grids,decision,choice,answer,recipient = result
    require(grids.dtype == torch.uint8 and grids.shape == (len(choice),2*K,LENGTH)
            and grids.max() <= 5 and torch.isfinite(decision.score).all()
            and torch.isfinite(recipient.logp).all(), "invalid outputs")
    require(torch.equal(answer,grids[torch.arange(len(choice),device=choice.device),choice]),
            "choice outside candidate bank")
    original = rollout.unpack(recipient.x)
    moved = torch.stack([(original.float()+field).to(original.dtype).float()-original.float()
                         for field in recipient.fields],1)
    support = (moved != 0).any(-1).sum(-1)
    rms = moved.square().mean((-1,-2)).sqrt()
    require(support.shape == (len(grids),2,K) and torch.isfinite(rms).all()
            and support.max() <= math.ceil(.08*LENGTH), "invalid cast guidance")
    if method in ("native","off"):
        require(not support.any(), "unexpected writes in control")
    return {key:v.detach().cpu().numpy() for key,v in dict(
        grid=grids,score=decision.score.float(),keep=decision.keep,choice=choice.byte(),
        support=support.byte(),rms=rms.float()).items()}


def validate(records):
    """The first four candidates and individual scores must match in every deployment."""
    source = records["native"]
    for row in records.values():
        for key in ("grid","score","keep"):
            require(np.array_equal(source[key][:,:K],row[key][:,:K]), "protected donor changed")
        masked = np.where(row["keep"],row["score"],-np.inf)
        require(row["keep"].any(1).all() and np.array_equal(masked.argmax(1),row["choice"]),
                "reader decision mismatch")


def measure(systems,x,draw,method):
    if x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
    begin = time.perf_counter()
    result = execute(systems,x,draw,method)
    if x.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin
    peak = torch.cuda.max_memory_allocated()-allocated if x.is_cuda else 0
    return diagnostics(result,method), elapsed, peak


def collect(systems,x,seed,first,stop):
    """Rotate call order for each matched batch. No trajectory cache across methods."""
    require(x.shape == ((stop-first)*BATCH,LENGTH), "partial input")
    warm = {m:measure(systems,x[:BATCH],draws(seed,first),m)[0] for m in METHODS}
    validate(warm)
    sample = warm["native"]
    arrays = {name:np.empty((len(x),len(METHODS),*a.shape[1:]),dtype=a.dtype)
              for name,a in sample.items()}
    times = {m:dict(seconds=[],extra_bytes=[]) for m in METHODS}
    start = time.perf_counter()
    for i,b in enumerate(range(first,stop)):
        sl = slice(i*BATCH,(i+1)*BATCH)
        offset = b % len(METHODS)
        records = {}
        for m in METHODS[offset:]+METHODS[:offset]:
            row,elapsed,peak = measure(systems,x[sl],draws(seed,b),m)
            if not i:
                require(all(np.array_equal(v,warm[m][k]) for k,v in row.items()),
                        "inference replay diverged: "+m)
            times[m]["seconds"].append(elapsed)
            times[m]["extra_bytes"].append(peak)
            records[m] = row
            for key,values in row.items():
                arrays[key][sl,METHODS.index(m)] = values
        validate(records)
        if not i or (i+1)%64 == 0 or b+1 == stop:
            spent = time.perf_counter()-start
            print("batches",i+1,"of",stop-first,"elapsed",round(spent,1),
                  "ETA minutes",round(spent*(stop-b-1)/(i+1)/60,1),flush=True)
    arrays.update(methods=np.array(METHODS),indices=np.arange(first*BATCH,stop*BATCH),
                  draws=np.array([draws(seed,b) for b in range(first,stop)],dtype=np.int64))
    arrays["recipient_selected"] = arrays["choice"] >= K
    arrays["recipient_changed"] = (arrays["grid"][:,:,K:] != arrays["grid"][:,:1,K:]).any(-1)
    for record in times.values():
        record["ms"] = 1000*sum(record["seconds"])/len(x)
    return arrays,times


def seal(run, frozen, arrays, times):
    from io_utils import save_json
    require(digest(run/"frozen.json") == frozen, "changed inference recipe")
    save_json(run/"timing.json",times)
    tmp = run/"saving.npz"
    np.savez_compressed(tmp,**arrays)
    tmp.replace(run/"predictions.npz")
    save_json(run/"sealed.json",dict(frozen=frozen,predictions=digest(run/"predictions.npz"),
              timing=digest(run/"timing.json"),inference_only=True,protected_parity=True,
              replay_parity=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data","readers","cases","run"):
        parser.add_argument(key,type=Path)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--fit",action="append",nargs=3,metavar=("ARM","PATH","SHA"),required=True)
    parser.add_argument("--fresh-sha",required=True)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    from io_utils import save_json,start

    run = args.run
    require(not any((run/p).exists() for p in ("frozen.json","predictions.npz","timing.json",
                                                "sealed.json","saving.npz")), "use a fresh run")
    start(run,args.seed)
    first,stop = bounds(args.shard,args.shards)
    x,manifest = inputs(args.cases,args.fresh_sha,first,stop)
    code = {p.name:digest(p) for p in sorted(HERE.glob("*.py"))}
    systems,history = restore(args,code)
    frozen = dict(job=run.name,seed=args.seed,shard=args.shard,shards=args.shards,batch=BATCH,
                  start=first*BATCH,stop=stop*BATCH,n=len(x),methods=list(METHODS),
                  diagnostic=list(SENSITIVITY),steps=8*42,depth=84,source_steps=42,
                  recipient_steps=42,observations=rollout.OBSERVE,release=rollout.RELEASE,
                  code=code,models=history,cohort=args.fresh_sha,
                  questions=manifest["questions_sha256"],test=manifest["test"]["sha256"],
                  schedule=manifest["draws"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  timing="Standalone synchronized launches from resident tokens through whole-grid choice. "
                         "All arms collect identical donor histories. One warmup batch per arm excluded.")
    save_json(run/"frozen.json",frozen)
    token = digest(run/"frozen.json")
    print("sealed protocol",token,first,stop,flush=True)
    arrays,times = collect(systems,torch.as_tensor(x,device="cuda",dtype=torch.long),args.seed,first,stop)
    seal(run,token,arrays,times)
    print("sealed",run.name,digest(run/"sealed.json"),flush=True)


if __name__ == "__main__":
    main()
