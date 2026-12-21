"""Frozen 8+4 revision evaluation. Requires the standalone Isambard package.

python -u revision_eval.py DATA RUN READERS SEED PAIRED_ID PRIVATE_ID

Only the old development questions enter calibration. Complete and hash the
decisions for the entire test set before reading its reference column.
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from backbone import ALPHABET, fresh, step
from branches import load_base, prime
from feedback import verify
from io_utils import digest, save_json, sources, start, table
from metrics import score
from models.losses import log_stablemax
from pg_cache import BATCH, DEPTH, READS, RANGES, embeddings, signature, source_bank
from revise import CACHES, READERS, check, frozen
from revision import ARMS, K, STEPS, Revision, gather
import rivals


HERE = Path(__file__).resolve().parent
REPLAYS = ("own", "displace", "unlinked")
SITES = ("site_paired", "site_private", "site_all_peers")
WIDTHS = {f"width{k}": k for k in range(8, 13)}
WIDER = {name:k for name,k in WIDTHS.items() if k > 8}
DRAFTS = ARMS + REPLAYS + SITES
METHODS = (*DRAFTS, *WIDTHS)
TIMED = (*ARMS, *SITES, *WIDTHS)
PRIMARY_SLOTS = 12 + K*len(DRAFTS)
N = 16384
TRIALS = 12
EXPECTED = "0e501df21bbd5ca3113343dafd101ce1041cf26bd775f5bfff8fb8851f900246"
CACHE_SHA = {17: "068dceacc997f94e6cf1d55ed49d5080b561d1d9302188e33accfb9d5068211c",
             53: "1d4fd9345dc7505390902bfcc8a87d92fc0cb354f11af073d929a0bcda8d9de6"}


def read(path):
    return json.loads(path.read_text())


def code():
    return {**sources(), **{f: digest(HERE/f) for f in ("evaluate.slurm", "fresh.json", "EVALUATION.md")}}


def restore(run, seed, jobs):
    """Verify both final EMAs against the frozen fit procedure and cache hashes."""
    check(len(set(jobs)) == len(jobs) == len(ARMS), "need two distinct job IDs")
    training = sources()
    for fn in ("revision_eval.py", "metrics.py"):
        training.pop(fn)
    identity = dict(seed=seed, code=training, reader=READERS[seed],
                    cache={str(s): dict(job=j, sha=CACHE_SHA[s], source=signature(s))
                           for s, j in CACHES.items()})
    common = None
    nets, fits = {}, {}
    for arm, job in zip(ARMS, jobs, strict=True):
        check(job.isdecimal() and job != run.name, "expected numeric training job")
        root = run.parent/job
        cfg, done = read(root/"config.json"), read(root/"done.json")
        check(cfg["identity"] == identity and done["config"] == cfg and
              cfg["arm"] == done["arm"] == arm and cfg["seed"] == done["seed"] == seed and
              cfg["steps"] == done["steps"] == STEPS, "wrong fit or dependencies")
        shared = ({k:v for k,v in cfg.items() if k != "arm"}, done["schedule_sha"], done["unique"])
        check(common is None or common == shared, "mismatched training schedule or audit")
        common = shared
        path = root/f"ema_{STEPS}.pt"
        check(digest(path) == done["ema_sha"], "wrong final EMA")
        state = torch.load(path, weights_only=True, map_location="cpu")
        check(state["config"] == cfg and state["arm"] == arm and state["seed"] == seed and
              state["step"] == STEPS and state["schedule_sha"] == done["schedule_sha"],
              "mismatched checkpoint receipt")
        net = Revision()
        net.load_state_dict(state["ema"], strict=True)
        check(sum(p.numel() for p in net.parameters()) == cfg["parameters"], "wrong parameter count")
        nets[arm] = net.cuda().eval().requires_grad_(False)
        fits[arm] = dict(job=job, config=digest(root/"config.json"), checkpoint=done["ema_sha"],
                         schedule=done["schedule_sha"])
    return nets, fits


def column(path, field):
    codes = bytes(ALPHABET.find(chr(i))+1 for i in range(256))
    with path.open(newline="") as src:
        rows = [r[field].encode("ascii") for r in csv.DictReader(src)]
    check(len(rows) == N and all(len(r) == 900 for r in rows), "wrong test layout count or size")
    values = np.frombuffer(b"".join(rows).translate(codes), np.uint8).reshape(N, 900)
    check(values.min() >= 1, "unknown symbol")
    return values.copy()


def additional_starts(base, x, draw, count):
    """The same keyed extra lanes for both split and simultaneous execution."""
    starts, generators = [], []
    for j in range(count):
        torch.cuda.manual_seed(draw+1+j)
        starts.append(fresh(base, x))
        generators.append(torch.Generator(device=x.device).manual_seed(draw+16+j))
    return starts, generators


def additional_noise(like, generators):
    return [torch.randn(like.shape, dtype=like.dtype, device=like.device, generator=r)
            for r in generators]


@torch.no_grad()
def extra_four(base, tokens, draw):
    """Solve the four additional starts together, isolated from the protected eight."""
    n = len(tokens)
    x = embeddings(base, tokens, 4)
    starts, generators = additional_starts(base, x[:n], draw, 4)
    z = torch.cat(starts)
    del starts
    for _ in range(DEPTH):
        z = step(base, z, x, .4*torch.cat(additional_noise(z[:n], generators)))
    return base.decode(z).argmax(-1).byte().unflatten(0, (4, n)).transpose(0, 1).contiguous()


@torch.no_grad()
def trajectories(base, tokens, draw, width, collect, native=False):
    """Fully packed solver. Only width eight supplies the main scored prefix.

    The native iid mode is a standalone speed control only. Changing a single
    packed random tensor's shape can change all later draws, even at lane 0.
    Explicit shared draws preserve the random stream, but can change the
    learned states through finite-precision arithmetic at different widths.
    """
    check(width in WIDTHS.values(), "unknown width")
    n = len(tokens)
    x = embeddings(base, tokens, width)
    extra, generators = additional_starts(base, x[:n], draw, 0 if native else width-8)
    torch.cuda.manual_seed(draw)
    if extra:
        z = torch.cat((fresh(base, x[:8*n]), *extra))
        del extra
    else:
        z = fresh(base, x)
    history = []
    for t in range(1, DEPTH+1):
        if generators:
            eps = [torch.randn_like(z[:8*n])]
            eps.extend(additional_noise(z[:n], generators))
            z = step(base, z, x, .4*torch.cat(eps))
            del eps
        else:
            z = step(base, z, x)
        if collect and t in READS:
            # Use the same decoder and probability kernel shapes as source_bank.
            logits = base.decode(z)
            history.append(log_stablemax(logits.double(), -1).exp().half()[:K*n])
    def unpack(a, k):
        return a.unflatten(0, (k, n)).transpose(0, 1).contiguous()
    grids = unpack(base.decode(z).argmax(-1).byte(), width)
    return grids, unpack(torch.stack(history, -2), K) if collect else None


def assignment(tokens, draw):
    torch.cuda.manual_seed(draw+60)
    return torch.rand(len(tokens), K, device=tokens.device).argsort(1)


def drafts(nets, reader, tokens, ordinary, p, order, name):
    check(name in DRAFTS, "unknown proposal method")
    grid = ordinary[:, :K]
    if name in SITES:
        return rivals.drafts(reader, tokens, grid, p, order, name.removeprefix("site_"))
    arm, mode = ("paired", name) if name in REPLAYS else (name, "policy")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):
        return nets[arm](tokens, grid, p, order, arm, mode=mode).grid


def rank(reader, tokens, panel):
    zeros = panel.new_zeros(panel.shape[:2], dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):
        out = reader(tokens, panel, zeros, clocks=1)
    return out.choose(), out.score


@torch.no_grad()
def execute(base, reader, nets, tokens, draw, name, native=False, split=False):
    """Standalone execution. Split is a parity reference only, never timed."""
    check(name in TIMED and (not native or name in WIDTHS), "unknown timed arm")
    check(not split or (name in WIDER and not native), "invalid split parity call")
    k = WIDTHS.get(name, 8)
    panel, p = trajectories(base, tokens, draw, 8 if split else k, name in DRAFTS, native)
    if split:
        panel = torch.cat((panel, extra_four(base, tokens, draw)[:, :k-8]), 1)
    if name in SITES:
        choice, panel, scores = rivals.deploy(reader, tokens, panel, p, assignment(tokens, draw),
                                              name.removeprefix("site_"))
    else:
        if name in ARMS:
            new = drafts(nets, reader, tokens, panel, p, assignment(tokens, draw), name)
            panel = torch.cat((panel, new), 1)
        choice, scores = rank(reader, tokens, panel)
    return panel[torch.arange(len(tokens), device=tokens.device), choice], panel, choice, scores


def timing_summary(timed, native):
    """Choose one complete implementation per width, retaining its paired blocks."""
    check(set(timed) == set(TIMED) and set(native) == set(WIDTHS)-{"width8"}, "timing coverage")
    native = {"width8": timed["width8"], **native}
    nested = {name: timed[name] for name in WIDTHS}
    def mean(record):
        return float(np.mean(record["seconds"]))
    best = dict(timed)
    for name in WIDTHS:
        best[name] = min((nested[name], native[name]), key=mean)
    latency = mean(best["paired"])
    matched = max((k for name,k in WIDTHS.items() if mean(best[name]) <= latency), default=8)
    eligible = [k for name,k in WIDTHS.items() if mean(best[name]) <= 1.05*latency]
    return dict(timing=best, ordinary_timing=dict(native=native, nested=nested),
                matched_width=matched, eligible_widths=eligible)


@torch.no_grad()
def timing(base, reader, nets, dev, seed):
    check(len(dev) == 256 and len(dev) >= BATCH*(TRIALS+2), "wrong calibration rows")
    def empty():
        return dict(seconds=[], extra_bytes=[])
    nested = {name: empty() for name in TIMED}
    native = {name: empty() for name in WIDTHS if name != "width8"}
    methods = [(name, False) for name in nested] + [(name, True) for name in native]
    for j in range(1, TRIALS+2):
        x = dev[j*BATCH:(j+1)*BATCH]
        draw = 111000000 + 1000000*seed + 100*j
        shift = j-1
        for name, iid in methods[shift:]+methods[:shift]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            t = time.monotonic()
            returned = execute(base, reader, nets, x, draw, name, native=iid)[0]
            torch.cuda.synchronize()
            seconds = time.monotonic()-t
            peak = torch.cuda.max_memory_allocated()-used
            del returned
            if j > 1:
                record = (native if iid else nested)[name]
                record["seconds"].append(seconds)
                record["extra_bytes"].append(peak)
    return timing_summary(nested, native)


def indices():
    """Map policy slots into the private grid store. Padding maps to slot zero."""
    ids = np.zeros((len(METHODS), 12), dtype=np.int16)
    ids[:, :8] = np.arange(8)
    for i, name in enumerate(METHODS):
        if name in WIDTHS:
            k = WIDTHS[name]
            ids[i, :k] = np.arange(k)
        else:
            ids[i, 8:] = 12 + K*i + np.arange(K)
    return ids


def attribution(ordinary, order, new):
    """Count changed cells supplied by the actual next peer or absent from all four."""
    endpoints = ordinary[:, :K]
    anchor = gather(endpoints, order)
    edited = new != anchor
    borrowed = edited & (new == anchor.roll(-1, 1))
    absent = (new[:, :, None] != endpoints[:, None]).all(2)
    return tuple(v.sum(-1, dtype=torch.int16) for v in (edited, borrowed, absent))


@torch.no_grad()
def parity_check(base, reader, nets, tokens, draw, grids, p, decisions):
    """Reject drift in the scored implementation. Compare wider packing separately."""
    bank = source_bank(base, tokens, draw, k=8)
    check(torch.equal(bank["grid"], grids[:, :8]) and torch.equal(bank["p"][:, :K], p),
          "shared source grid/history differs from the native cache routine")
    ids = indices()
    for name in TIMED:
        i = METHODS.index(name)
        returned, panel, choice, scores = execute(base, reader, nets, tokens, draw, name,
                                                 split=name in WIDER)
        k = WIDTHS.get(name, 12)
        expected = grids[:, torch.as_tensor(ids[i, :k], device=tokens.device, dtype=torch.long)]
        check(torch.equal(panel, expected) and torch.equal(decisions["choice"][:, i], choice) and
              torch.equal(decisions["scores"][:, i, :k], scores) and
              torch.equal(returned, expected[torch.arange(len(tokens), device=tokens.device), choice]),
              f"standalone/shared mismatch for {name}")


@torch.no_grad()
def shared(base, reader, nets, tokens, draw, parity=False):
    """One literal native eight for all policies. Extras never enter a revision."""
    original, p = trajectories(base, tokens, draw, 8, True)
    order = assignment(tokens, draw)
    grid = torch.cat((original, extra_four(base, tokens, draw)), 1)
    edits, borrowed, absent = [], [], []
    choices, scores, new = [], [], []
    for name in METHODS:
        if name in WIDTHS:
            panel = grid[:, :WIDTHS[name]].contiguous()
        else:
            proposal = drafts(nets, reader, tokens, original, p, order, name)
            new.append(proposal)
            panel = torch.cat((original, proposal), 1)
            for dest, values in zip((edits, borrowed, absent), attribution(original, order, proposal), strict=True):
                dest.append(values)
        choice, score_values = rank(reader, tokens, panel)
        choices.append(choice)
        scores.append(torch.nn.functional.pad(score_values, (0, 12-panel.shape[1])))
    packed = dict(order=order.byte(), choice=torch.stack(choices, 1).byte(),
                  scores=torch.stack(scores, 1).float(), edits=torch.stack(edits, 1),
                  borrowed=torch.stack(borrowed, 1), absent=torch.stack(absent, 1))
    grids = torch.cat((grid, *new), 1)
    check(torch.isfinite(p).all() and torch.isfinite(packed["scores"]).all(), "nonfinite observation")
    if parity:
        parity_check(base, reader, nets, tokens, draw, grids, p, packed)
    return grids, packed


@torch.no_grad()
def packed_widths(base, reader, nets, tokens, draw):
    """Run each simultaneous comparator at its own width under common random draws."""
    grids, scores, choices = [], [], []
    for name,k in WIDER.items():
        _, panel, choice, values = execute(base, reader, nets, tokens, draw, name)
        grids.append(panel)
        scores.append(torch.nn.functional.pad(values, (0, 12-k)))
        choices.append(choice)
    scores = torch.stack(scores, 1).float()
    check(torch.isfinite(scores).all(), "nonfinite packing diagnostic")
    return dict(packed_grids=torch.cat(grids, 1), packed_scores=scores,
                packed_choice=torch.stack(choices, 1).byte())


def local_flags(flags, ids):
    """Relabel first occurrences within each arm after removing other arms' slots."""
    result = {k:v[0][:, ids] for k,v in flags.items()}
    item = result["first"]
    result["first"] = (item[..., :, None] == item[..., None, :]).argmax(-1).astype(np.int16)
    result["layout"] = np.arange(len(item), dtype=np.int32)
    return result


def archive(run, grids, packed, simultaneous):
    ids = indices()
    check(grids.shape == (N,PRIMARY_SLOTS,900) and grids.dtype == np.uint8,
          "wrong number of primary grids")
    check(simultaneous["packed_grids"].shape == (N,sum(WIDER.values()),900)
          and simultaneous["packed_grids"].dtype == np.uint8 and
          simultaneous["packed_scores"].shape == (N,len(WIDER),12) and
          simultaneous["packed_choice"].shape == (N,len(WIDER)), "wrong simultaneous grids")
    np.savez_compressed(run/"private.npz", grids=grids, indices=ids, **simultaneous)
    np.savez_compressed(run/"decisions.npz", **packed)
    hashes = dict(private_sha=digest(run/"private.npz"), choice_sha=digest(run/"decisions.npz"))
    save_json(run/"sealed.json", hashes)
    return hashes


def drift(flags, grids, choices, scores, picks):
    """Separate packing effects from changes to the underlying random draws."""
    n = len(grids)
    ids = np.empty((len(WIDER),12), dtype=np.int16)
    changed = np.zeros((n,len(WIDER),12), dtype=bool)
    answers = np.empty((n,len(WIDER)), dtype=bool)
    offset = PRIMARY_SLOTS
    rows = np.arange(n)
    for j,(name,k) in enumerate(WIDER.items()):
        ids[j] = offset
        ids[j, :k] = np.arange(offset,offset+k)
        check(np.all(picks[:, j] < k), "invalid packed winner")
        changed[:, j, :k] = np.any(grids[:, :k] != grids[:, offset:offset+k], axis=2)
        a = grids[rows, choices[:, METHODS.index(name)]]
        b = grids[rows, offset+picks[:, j].astype(np.int64)]
        answers[:, j] = np.any(a != b, axis=1)
        offset += k
    check(offset == grids.shape[1], "wrong diagnostic grid offsets")
    packed = local_flags(flags, ids)
    packed.pop("layout")
    winner = np.where(packed["first"] == np.arange(12), scores, -np.inf).argmax(-1)
    check(np.array_equal(winner, picks), "inconsistent simultaneous choice")
    return dict(widths=np.asarray(list(WIDER.values()),dtype=np.uint8), changed=changed,
                answer_changed=answers, scores=scores, choice=picks, **packed)


def score_sealed(run, hashes, path, questions, scorer):
    check(read(run/"sealed.json") == hashes and digest(run/"decisions.npz") == hashes["choice_sha"]
          and digest(run/"private.npz") == hashes["private_sha"], "changed decisions")
    check(digest(path) == EXPECTED, "test table changed after deployment")
    with np.load(run/"private.npz", allow_pickle=False) as raw:
        grids = np.concatenate((raw["grids"], raw["packed_grids"]), axis=1)
        ids, scores, picks = raw["indices"], raw["packed_scores"], raw["packed_choice"]
    check(np.array_equal(ids, indices()), "changed private grid indexing")
    flags = score(grids[None], questions, column(path, "answer"), scorer)
    local = local_flags(flags, ids)
    # Verify the actual saved choices using only scores and duplicate identities.
    with np.load(run/"decisions.npz", allow_pickle=False) as raw:
        eligible = local["first"] == np.arange(12)
        winner = np.where(eligible, raw["scores"], -np.inf).argmax(-1)
        check(np.array_equal(winner, raw["choice"]), "inconsistent archived choice")
        diagnostics = drift(flags, grids, raw["choice"], scores, picks)
    np.savez_compressed(run/"drift.npz", **diagnostics)
    np.savez_compressed(run/"groups.npz", **local)
    return digest(run/"groups.npz"), digest(run/"drift.npz")


@torch.no_grad()
def main(data, run, readers, seed, jobs):
    check(seed in CACHES and run.parent.name == str(seed), "expected jobs/SEED/JID")
    start(run, seed)
    begin = time.monotonic()
    verify()
    from evaluators import maze_path
    source = read(HERE/"fresh.json")["test"]
    path = data/"test.csv"
    check((source["seed"], source["excludes"], source["rows"], source["sha256"]) ==
          (8057631, 250904, N, EXPECTED) and digest(path) == EXPECTED, "wrong test population")
    check((BATCH, DEPTH, READS, K, RANGES["dev"]) == (16,42,(18,30,42),4,(768,1024)),
          "unexpected trajectory configuration")
    nets, fits = restore(run, seed, jobs)
    base = load_base(data, seed).cuda().eval()
    with torch.enable_grad():
        prime(base)
    reader = frozen(readers, seed)
    dev = table(data, "dev", "question")[768:1024]
    shared(base, reader, nets, dev[:BATCH], 111000000+1000000*seed, parity=True)
    clocks = timing(base, reader, nets, dev, seed)
    save_json(run/"timing.json", clocks)
    print("verified development parity, calibrated", clocks["matched_width"], clocks["eligible_widths"])
    questions = column(path, "question")
    x = torch.as_tensor(questions, dtype=torch.long, device="cuda")
    grids = np.empty((N, PRIMARY_SLOTS, 900), dtype=np.uint8)
    simultaneous = dict(packed_grids=np.empty((N,sum(WIDER.values()),900),dtype=np.uint8),
                        packed_scores=np.empty((N,len(WIDER),12),dtype=np.float32),
                        packed_choice=np.empty((N,len(WIDER)),dtype=np.uint8))
    records = []
    for i in range(0, N, BATCH):
        draw = 121000000 + 1000000*seed + 100*(i//BATCH)
        batch, packed = shared(base, reader, nets, x[i:i+BATCH], draw, parity=(i == 0))
        grids[i:i+BATCH] = batch.cpu().numpy()
        records.append({k:v.cpu().numpy() for k,v in packed.items()})
        for key, tensor in packed_widths(base, reader, nets, x[i:i+BATCH], draw).items():
            simultaneous[key][i:i+BATCH] = tensor.cpu().numpy()
        if i == 0 or (i+BATCH)%1024 == 0:
            print("committed to memory", i+BATCH, round(time.monotonic()-begin, 2))
    hashes = archive(run, grids, {k:np.concatenate([r[k] for r in records]) for k in records[0]},
                     simultaneous)
    del grids, simultaneous
    print("sealed", hashes)
    groups_sha, drift_sha = score_sealed(run, hashes, path, questions, maze_path)
    save_json(run/"evaluation.json", dict(seed=seed, n=N, batch=BATCH, methods=METHODS,
              source=source, fits=fits, code=code(), seconds=time.monotonic()-begin,
              groups_sha=groups_sha, drift_sha=drift_sha, **hashes, **clocks))
    print("completed", seed, groups_sha)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:4]), int(sys.argv[4]), sys.argv[5:])
