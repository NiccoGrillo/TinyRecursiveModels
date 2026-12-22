"""C6 deployment and paired predictions. Keep test.csv off the inference host.

python -Bu c6_evaluate.py DATA READERS PARENTS CASES RUN FULL PRIVATE UNGATED \
    --fresh-sha HASH --split dev|confirm [--shard I --shards K]

Shard boundaries are whole global batches. A failed shard can be regenerated
from its original global batch range in a new job. Only a final sealed.json
authorizes grading. Keep predictions.npz private. For n rows, it contains

    indices    int64    [n]             global row numbers
    draws      int64    [n/16,4]        seeds per batch (c6_fresh.draws order)
    methods    unicode  [10]            method order below
    protected  uint8    [n,7,900]       four continued, three C3 private
    gate       float32  [n,3]           full, private, ungated (ones)
    slot       uint8    [n,9,900]       eighth answers, METHODS[:-1]
    adapted    uint8    [n,8,900]       independent all_adapted panel
    score      float32  [n,10,8]        raw reader scores
    keep       bool     [n,10,8]        first occurrence of each grid
    choice     uint8    [n,10]          panel index 0..7, prior to grading
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import c5_evaluate as earlier
else:
    import c5_evaluate as earlier


HERE = Path(__file__).resolve().parent
SEED, BATCH, LENGTH = 17, 16, 900
COUNT = {"dev": 65536, "confirm": 262144}
PUZZLE_SEED = {"dev": 62230117, "confirm": 62230217}
ORIGIN = {"dev": 540000000, "confirm": 550000000}
Systems, roll = earlier.Systems, earlier.roll
require, digest = earlier.require, earlier.digest
_seven, _read = earlier._seven, earlier._read
STEPS, TIMED = 3600, 16
TRAINED = ("full", "private", "ungated")
SENSITIVITY = ("single","endpoint","first4","hide")
METHODS = (*TRAINED,"release","retry",*SENSITIVITY,"all_adapted")
SHARED_STEPS = 7*42 + 2*6 + 9*36 + 8*42


def bounds(split, shard, shards):
    require(split in COUNT, "unknown C6 split")
    batches = COUNT[split] // BATCH
    require(COUNT[split] % BATCH == 0 and 0 <= shard < shards <= batches,
            "invalid batch partition")
    return batches * shard // shards, batches * (shard + 1) // shards


def draws(split, seed, batch):
    require(split in COUNT and seed == SEED and type(batch) is int
            and 0 <= batch < COUNT[split] // BATCH, "unregistered C6 draw")
    donor = ORIGIN[split] + 100 * batch
    return donor, donor + 20, donor + 40, donor + 60


def inputs(root, expected, split, first, stop):
    require(not any(root.glob("*.csv")), "do not stage test labels for inference")
    raw = (root / "fresh.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "changed cohort manifest")
    info = json.loads(raw)
    require(split in COUNT and info["split"] == split and info["d4_disjoint"] is True
            and info["test"]["rows"] == COUNT[split]
            and info["test"]["seed"] == PUZZLE_SEED[split], "unexpected C6 cohort")
    n = COUNT[split] // BATCH
    schedule = info["draws"]
    plan = [[SEED, b, *draws(split, SEED, b)] for b in range(n)]
    sha = hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode("ascii")).hexdigest()
    require(schedule == dict(batch=BATCH, fits=[SEED], batches_per_fit=n,
                             donor_start={str(SEED): ORIGIN[split]}, stride=100,
                             retry_offset=20, specialist_offset=40, adapted_eight_offset=60,
                             specialist_noise_offsets=[7, 8], schedule_sha256=sha)
            and 0 <= first < stop <= n, "changed C6 draw schedule")
    data = (root / "questions.bin").read_bytes()
    require(len(data) == COUNT[split] * LENGTH
            and hashlib.sha256(data).hexdigest() == info["questions_sha256"],
            "wrong questions file")
    rows = data[first * BATCH * LENGTH:stop * BATCH * LENGTH]
    require(not rows.strip(b"# SG"), "unexpected question token")
    mapped = rows.translate(bytes.maketrans(b"# SG", bytes([1, 2, 3, 4])))
    return np.frombuffer(mapped, dtype=np.uint8).reshape(-1, LENGTH).copy(), info


def fit_receipt(folder, arm, code):
    done = json.loads((folder/"done.json").read_text())
    manifest = folder/"code.txt"
    require(str(done["job"])==folder.name and folder.name.isdecimal() and done["seed"]==SEED
            and done["arm"]==arm and done["step"]==STEPS and done["sha256"]==digest(folder/"final.pt")
            and done["code"]==digest(manifest) and math.isfinite(done["gain"]) and done["gain"]>0,
            "training identity or checkpoint mismatch")
    records = [line.split() for line in manifest.read_text().splitlines()]
    trained = {name:sha for sha,name in records if name.endswith(".py")}
    require(len(records)==len({name for _,name in records})
            and trained=={k:v for k,v in code.items() if k!="c6_evaluate.py"}
            and any(name=="C6_LOCK.md" and sha==digest(HERE/name) for sha,name in records),
            "trained code or protocol differs from deployment")
    return dict(job=folder.name,checkpoint=done["sha256"],code=done["code"],step=STEPS,
                done=digest(folder/"done.json"),gain=done["gain"])


def restore_systems(args, code):
    import backbone
    import c3train
    import c4_train
    import c6_train
    from pg_cache import source_bank
    fits, history = {},{}
    for arm in TRAINED:
        folder = getattr(args,arm)
        history[arm] = fit_receipt(folder,arm,code)
        base,writer = c6_train.restore(args.data,folder,arm)
        head = base.level.energy.energy_head
        require(head.gain==history[arm]["gain"] and head.coeff is None
                and not base.training and not writer.training
                and all(not p.requires_grad for p in base.parameters())
                and all(not p.requires_grad for p in writer.parameters()),"unfrozen specialist")
        fits[arm] = base,writer
    require(len({v["job"] for v in history.values()})==3 and
            len({v["gain"] for v in history.values()})==1,"unmatched C6 fits")
    source = c3train.load_base(args.data,SEED).cuda().eval()
    retry,_ = c4_train.frozen(args.data,args.parents,"private")
    release = backbone.released(args.data).cuda().requires_grad_(False).eval()
    reader = c3train.frozen(args.readers,SEED)
    require(reader.kind=="no_energy" and not reader.training,"expected frozen energy-free C3 reader")
    c3train.prime(source)
    c3train.prime(release)
    # Share a single unmodified prefix across all released workers. The three
    # trained models may differ only in the added projection and writer.
    native = release.state_dict()
    for base,_ in fits.values():
        original = {name.replace("energy_head.native.","energy_head."):v
                    for name,v in base.state_dict().items() if "energy_head.projection." not in name}
        require(original.keys()==native.keys() and all(torch.equal(v,native[k]) for k,v in original.items()),
                "changed released solver parameters")
    models = dict(fits=history,reader=c3train.READERS[SEED],source_solver=list(c3train.SEEDS[SEED]),
                  retry_solver=list(c4_train.PARENTS["private"]),release=backbone.WEIGHTS)
    return Systems(source,retry,release,reader,fits,source_bank),models


def _eighth(systems, state, histories, method):
    if method in ("release", "retry"):
        base = systems.release if method == "release" else systems.retry
        return roll.suffix(base, state, None), None
    base, writer = systems.fits[method if method in TRAINED else "full"]
    action = writer.decide(*state.args, histories, method)
    return roll.suffix(base, state, action.coeff), action.gate


@torch.no_grad()
def execute(systems, tokens, seeds, method):
    """One standalone invocation, from device inputs to the selected device grid."""
    require(method in METHODS, "unknown deployment")
    gate = None
    if method == "all_adapted":
        panel = systems.source_bank(systems.retry, tokens, seeds[3], 8)["grid"]
    else:
        protected, histories = _seven(systems, tokens, seeds)
        if method in TRAINED:
            base = systems.fits[method][0]
        else:
            base = systems.retry if method == "retry" else systems.release
        state = roll.prefix(base, tokens, seeds[2])
        result, gate = _eighth(systems, state, histories, method)
        panel = torch.cat((protected, result.grid[:, None]), 1)
    return panel, *_read(systems.reader, tokens, panel), gate


def verify_gates(slots, gates):
    """Test exact closure in mixed batches, including unreported sensitivity arms."""
    origin = slots[METHODS.index("release")]
    require(set(gates) == set(TRAINED + SENSITIVITY), "missing gate")
    checks = []
    for arm, value in gates.items():
        require(value.shape == (len(origin),) and value.dtype == torch.float32,
                "invalid gate shape or precision")
        checks.append(((value >= 0) & (value <= 1)).all())
        same = (slots[METHODS.index(arm)] == origin).all(-1)
        checks.append(((value != 0) | same).all())
    checks.append((gates["ungated"] == 1).all())
    require(torch.stack(checks).all(), "gate range or closed-release parity violation")
    return torch.stack([gates[arm] for arm in TRAINED], 1)


@torch.no_grad()
def shared(systems, tokens, seeds):
    """Share the seven and all native EBR prefixes, retaining each action's final grid."""
    protected, histories = _seven(systems, tokens, seeds)
    state = roll.prefix(systems.release, tokens, seeds[2])
    retry = roll.prefix(systems.retry, tokens, seeds[2])
    slots, decisions, checks = [], [], [torch.isfinite(histories).all()]
    gates = {}
    for method in METHODS[:-1]:
        out, gate = _eighth(systems, retry if method == "retry" else state, histories, method)
        if gate is not None:
            gates[method] = gate
        slots.append(out.grid)
        checks.append(torch.isfinite(out.logp).all() & torch.isfinite(out.intermediate).all())
        panel = torch.cat((protected, out.grid[:, None]), 1)
        decisions.append(_read(systems.reader, tokens, panel))
    applied = verify_gates(slots, gates)
    adapted = systems.source_bank(systems.retry, tokens, seeds[3], 8)["grid"]
    decisions.append(_read(systems.reader, tokens, adapted))
    score, keep, choice, _ = (torch.stack(v, 1) for v in zip(*decisions, strict=True))
    require(torch.stack(checks).all() and torch.isfinite(score).all(), "nonfinite C6 predictions")
    require(torch.equal(score[:, :-1, :7], score[:, :1, :7].expand(-1, len(slots), -1))
            and torch.equal(keep[:, :-1, :7], keep[:, :1, :7].expand(-1, len(slots), -1)),
            "protected score or duplicate mask changed")
    record = dict(protected=protected, slot=torch.stack(slots, 1), adapted=adapted,
                  score=score, keep=keep, choice=choice, gate=applied)
    require(all(record[k].dtype == torch.uint8 and record[k].max() <= 5
                for k in ("protected", "slot", "adapted")), "invalid candidate tokens")
    return record


def check_live(record, method, result):
    i = METHODS.index(method)
    if method == "all_adapted":
        grids = record["adapted"]
    else:
        grids = torch.cat((record["protected"], record["slot"][:, i:i+1]), 1)
    choice = record["choice"][:, i]
    answer = grids[torch.arange(len(grids), device=grids.device), choice.long()]
    for wanted, actual in zip((grids, record["score"][:, i], record["keep"][:, i], choice, answer),
                              result[:-1], strict=True):
        require(torch.equal(wanted, actual), "standalone replay mismatch for " + method)
    if method in TRAINED:
        require(torch.equal(record["gate"][:, i], result[-1]), "standalone gate replay mismatch")


def measure(systems,tokens,seeds,method):
    if tokens.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    result = execute(systems,tokens,seeds,method)
    if tokens.is_cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated() if tokens.is_cuda else 0
    return result,seconds,peak,peak-allocated if tokens.is_cuda else 0


def collect(systems,x,split,first,stop,progress):
    """Rotate standalone timing order. Use global draws even when sharded."""
    n = (stop-first)*BATCH
    require(x.shape==(n,LENGTH),"incomplete batch range")
    timed = min(TIMED,stop-first)
    costs = {k:dict(seconds=[],extra_bytes=[],peak_bytes=[]) for k in METHODS}
    arrays = {}
    start = time.monotonic()
    for i,b in enumerate(range(first,stop)):
        sl = slice(i*BATCH,(i+1)*BATCH)
        tokens,seeds = x[sl],draws(split,SEED,b)
        record = shared(systems,tokens,seeds)
        if not i:
            # Warm every complete policy, including all solver paths and the reader.
            for m in METHODS:
                check_live(record,m,execute(systems,tokens,seeds,m))
        if i < timed:
            off = b % len(METHODS)
            for m in METHODS[off:]+METHODS[:off]:
                result,seconds,peak,extra = measure(systems,tokens,seeds,m)
                check_live(record,m,result)
                del result
                costs[m]["seconds"].append(seconds)
                costs[m]["peak_bytes"].append(peak)
                costs[m]["extra_bytes"].append(extra)
        for k,v in record.items():
            a = v.cpu().numpy()
            if not i:
                arrays[k] = np.empty((n,*a.shape[1:]),dtype=a.dtype)
            arrays[k][sl] = a
        del record
        if i+1==timed:
            after_timing = time.monotonic()
        if i==0 or i+1==timed or (i+1)%32==0 or b+1==stop:
            now = time.monotonic()
            rate = (now-after_timing)/(i+1-timed) if i+1>timed else None
            progress(dict(batches=i+1,total_batches=stop-first,next_global_batch=b+1,
                          seconds=now-start,eta_seconds=(stop-b-1)*rate if rate is not None else None))
    for method in METHODS:
        costs[method]["ms"] = 1000*sum(costs[method]["seconds"])/(timed*BATCH)
    arrays.update(methods=np.array(METHODS),indices=np.arange(first*BATCH,stop*BATCH,dtype=np.int64),
                  draws=np.array([draws(split,SEED,b) for b in range(first,stop)],dtype=np.int64))
    return arrays,costs


def seal(run,frozen_sha,arrays,costs):
    from io_utils import save_json
    require(digest(run/"frozen.json")==frozen_sha,"changed frozen receipt")
    gate = arrays["gate"]
    require(gate.shape == (len(arrays["slot"]), len(TRAINED)) and gate.dtype == np.float32
            and ((gate >= 0) & (gate <= 1)).all() and (gate[:, 2] == 1).all(),
            "changed gate record")
    release = arrays["slot"][:, METHODS.index("release")]
    for i in range(len(TRAINED)):
        closed = gate[:, i] == 0
        require(np.array_equal(arrays["slot"][closed, i], release[closed]),
                "changed closed-release grid")
    save_json(run/"timing.json",costs)
    temp = run/"saving.npz"
    np.savez_compressed(temp,**arrays)
    temp.replace(run/"predictions.npz")
    save_json(run/"sealed.json",dict(frozen=frozen_sha,predictions=digest(run/"predictions.npz"),
              timing=digest(run/"timing.json"),inference_only=True,protected_parity=True,replay_parity=True,
              closed_parity=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data","readers","parents","cases","run",*TRAINED):
        parser.add_argument(key,type=Path)
    parser.add_argument("--fresh-sha",required=True)
    parser.add_argument("--split",required=True,choices=COUNT)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    from io_utils import start,save_json
    run = args.run
    require(not any((run/f).exists() for f in ("frozen.json","progress.json","timing.json",
                "sealed.json","predictions.npz","saving.npz")),"use a fresh job directory")
    start(run,SEED)
    first,stop = bounds(args.split,args.shard,args.shards)
    inputs_np,manifest = inputs(args.cases,args.fresh_sha,args.split,first,stop)
    code = {p.name:digest(p) for p in sorted(HERE.glob("*.py"))}
    systems,models = restore_systems(args,code)
    spec = dict(job=run.name,seed=SEED,shard=args.shard,shards=args.shards,batch=BATCH,
        start=first*BATCH,stop=stop*BATCH,n=len(inputs_np),methods=list(METHODS),
        split=args.split,gate_arms=list(TRAINED),diagnostic=list(SENSITIVITY),steps=8*42,depth=84,shared_steps=SHARED_STEPS,
        code=code,models=models,cohort=args.fresh_sha,questions=manifest["questions_sha256"],
        test=manifest["test"]["sha256"],schedule=manifest["draws"],gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),timed_batches=min(TIMED,stop-first),
        timing="One complete warmup per policy. Then synchronized device questions to selected device "
               "grid on the first timed_batches global batches of this shard, rotating method order. "
               "All readouts, including unused source energies, charged. Peak includes all resident "
               "weights. all_adapted uses one wave of eight, depth 42. The other methods run two logical waves in three serial batches, depth 126.")
    save_json(run/"frozen.json",spec)
    token = digest(run/"frozen.json")
    print("sealed protocol",token,first,stop,flush=True)
    def update(point):
        save_json(run/"progress.json",dict(job=run.name,frozen=token,**point))
        print("progress",json.dumps(point),flush=True)
    x = torch.as_tensor(inputs_np,device="cuda",dtype=torch.long)
    arrays,costs = collect(systems,x,args.split,first,stop,update)
    seal(run,token,arrays,costs)
    print("sealed",run.name,digest(run/"sealed.json"),flush=True)


if __name__=="__main__":
    main()
