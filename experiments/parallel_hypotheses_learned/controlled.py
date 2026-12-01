"""Train the restricted-channel lookup experiment on one CPU thread."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import LearnedExchange

HERE = Path(__file__).resolve().parent
N, D, T = 8, 24, 2
SEEDS = (17, 43, 107)
ARMS = ("peer", "self", "serial", "local")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def orbit_split():
    representatives = np.array([(0, *p) for p in itertools.permutations(range(1, N))])
    order = np.random.default_rng(4609).permutation(len(representatives))
    train, dev = np.split(representatives[order], [4 * len(order) // 5])
    assert not set(map(tuple, train)).intersection(map(tuple, dev))
    return train, dev


def sample_tables(rng, representatives, count):
    bases = representatives[rng.integers(len(representatives), size=(count, 2))]
    return (bases + rng.integers(N, size=(count, 2, 1))) % N


def development(representatives, count, seed):
    rng = np.random.default_rng(seed)
    seen = set()
    pairs = []
    while len(pairs) < count:
        for pair in sample_tables(rng, representatives, count - len(pairs)):
            key = tuple(pair.ravel())
            if key not in seen:
                seen.add(key)
                pairs.append(pair)
    tables = np.repeat(np.array(pairs), N, axis=0)
    return tensorize(tables, np.tile(np.arange(N), count))


def tensorize(tables, q):
    tables = torch.tensor(tables, dtype=torch.long)
    q = torch.tensor(q, dtype=torch.long)
    f, g = tables.unbind(1)
    rows = torch.arange(len(q))
    mid = f[rows, q]
    return f, g, q, mid, g[rows, mid]


class LearnedRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.address_logits = nn.Parameter(2 * torch.eye(N) + torch.randn(N, N) * .1)

    def forward(self, table, q):
        address = self.address_logits[q].softmax(-1)
        return torch.zeros_like(address).scatter(1, table, address)


class Executor(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.reader = LearnedRead()
        if arm == "local":
            self.a = nn.Sequential(nn.Linear(N*N+N, 32), nn.Tanh(), nn.Linear(32, N))
            self.b = nn.Sequential(nn.Linear(N*N, 32), nn.Tanh(), nn.Linear(32, N))
        if arm in ("peer", "self"):
            self.encode = nn.Linear(N, 2*T*D)
            self.role = nn.Parameter(.1 * torch.randn(2, 2, T, D))
            self.exchange = LearnedExchange(D, width=16, slots=2)
            self.row_scores = nn.Linear(T*D, N)

    def forward(self, f, g, q, mode=None, donor=None):
        # F and q are never used by B's private-state function.
        if self.arm == "local":
            fa = F.one_hot(f, N).flatten(1).float()
            fq = F.one_hot(q, N).float()
            gb = F.one_hot(g, N).flatten(1).float()
            return self.a(torch.cat((fa, fq), dim=1)), self.b(gb)
        source = self.reader(f, q)
        if self.arm == "serial":
            address_scores = source.clamp_min(1e-12).log()
        else:
            recipient = self.reader(g, torch.zeros_like(q))
            states = self.encode(torch.stack((source, recipient), 1)).reshape(-1, 2, 2, T, D)
            high, low = torch.tanh(states + self.role).unbind(2)
            writes = self.exchange(high, low, mode=mode or self.arm, donor_index=donor)
            address_scores = self.row_scores((low[:, 1] + writes[:, 1]).flatten(1))
        # Apply the recipient's private permutation after the write.
        return torch.zeros_like(address_scores).scatter(1, g, address_scores)


def accuracy(model, fold):
    f, g, q, _, y = fold
    pred = model(f, g, q)
    if isinstance(pred, tuple):
        return float(torch.stack([a.argmax(1).eq(y) for a in pred]).float().mean())
    return float(pred.argmax(1).eq(y).float().mean())


def patches(fold):
    f, g, q, middle, y = (a.numpy() for a in fold)
    donors, placebo, recomputed = [], [], []
    for i in range(len(q)):
        # Offsets by a whole group preserve the query index.
        others = (i + N*np.arange(1, len(q)//N)) % len(q)
        mixed = g[i, middle[others]]
        ok = (mixed != y[i]) & (mixed != y[others]) & (y[others] != y[i])
        stable = (middle[others] == middle[i]) & (g[others] != g[i]).any(1)
        assert ok.any() and stable.any()
        j = int(others[ok][0])
        donors.append(j)
        placebo.append(int(others[stable][0]))
        recomputed.append(int(g[i, middle[j]]))
    return tuple(torch.tensor(a) for a in (donors, placebo, recomputed))


def latency(model, fold):
    f, g, q, _, _ = fold
    times = {}
    for batch in (1, 64):
        args = f[:batch], g[:batch], q[:batch]
        for _ in range(5):
            model(*args)
        samples = []
        for _ in range(7):
            start = time.perf_counter_ns()
            for _ in range(25):
                model(*args)
            samples.append((time.perf_counter_ns() - start) / 25000)
        times[str(batch)] = float(np.median(samples))
    return times


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train_reps, dev_reps = orbit_split()
    dev = development(dev_reps, 256, 4610)
    diagnostic = development(train_reps, 128, 4611)
    models, optimizers, curves, seconds = {}, {}, {}, {}
    for seed, arm in itertools.product(SEEDS, ARMS):
        torch.manual_seed(seed)
        model = Executor(arm)
        models[seed, arm] = model
        optimizers[seed, arm] = torch.optim.AdamW(model.parameters(), lr=.003)
        curves[seed, arm] = []
        seconds[seed, arm] = 0.
    streams = {s: np.random.default_rng(s + 4609) for s in SEEDS}
    def stage(first, end):
        for step in range(first, end+1):
            for seed in SEEDS:
                rng = streams[seed]
                f, g, q, _, y = tensorize(sample_tables(rng, train_reps, 64), rng.integers(N, size=64))
                for arm in ARMS:
                    key = seed, arm
                    tick = time.perf_counter()
                    model = models[key]
                    logits = model(f, g, q)
                    if arm == "local":
                        loss = sum(F.cross_entropy(v, y) for v in logits)/2
                    else:
                        loss = F.cross_entropy(logits, y)
                    optimizers[key].zero_grad()
                    loss.backward()
                    if step == 1 and arm == "peer":
                        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                                   for p in model.exchange.parameters())
                    optimizers[key].step()
                    seconds[key] += time.perf_counter()-tick
                    if step % 200 == 0:
                        with torch.no_grad():
                            curves[key].append([step, accuracy(model, diagnostic), float(loss.detach())])
    stage(1, 800)
    extended = any(c[-1][1]-c[-2][1]>=.02 for (s,a),c in curves.items() if a in ("peer","serial"))
    if extended:
        stage(801, 1600)
    f, g, q, mid, y = dev
    donor, same, recomputed = patches(dev)
    ledger = []
    summary = {"seeds":SEEDS, "extended": extended, "train_orbits":len(train_reps),
               "dev_orbits":len(dev_reps), "parents":256, "queries":len(q),
               "torch":torch.__version__, "numpy":np.__version__, "platform":platform.platform(),
               "cpu_threads":1, "source_sha256":digest(Path(__file__)),
               "module_sha256":digest(HERE/"model.py"), "protocol_sha256":digest(HERE/"controlled.md"),
               "dev_sha256":hashlib.sha256(torch.cat((f,g,q[:,None]),1).numpy().tobytes()).hexdigest(),
               "runs":[], "patches":[]}
    diffs = []
    with torch.inference_mode():
        for seed in SEEDS:
            predictions = {}
            for arm in ARMS:
                key = seed,arm
                model = models[key]
                logits = model(f,g,q)
                if arm == "local":
                    predictions["local_A"], predictions["local_B"] = (x.argmax(1) for x in logits)
                else:
                    predictions[arm] = logits.argmax(1)
                summary["runs"].append(dict(seed=seed, arm=arm, exact=accuracy(model,dev), curve=curves[key],
                    seconds=seconds[key], parameters=sum(p.numel() for p in model.parameters()),
                    latency_us=latency(model,dev)))
            model = models[seed,"peer"]
            indices = torch.arange(len(q))
            def transplant(assign):
                # Keep A's receiver at its own sample; replace only what B receives from A.
                return model(f,g,q,donor=torch.stack([indices,assign],dim=1)).argmax(1)
            assert torch.equal(transplant(indices),predictions["peer"])
            predictions["active"],predictions["placebo"] = transplant(donor),transplant(same)
            predictions["zero"] = model(f,g,q,mode="zero").argmax(1)
            a,b = predictions["local_A"],predictions["local_B"]
            oracle = a.eq(y)|b.eq(y)
            pred = predictions["peer"].eq(y)
            self_correct = predictions["self"].eq(y)
            diffs.append((pred.float()-self_correct.float()).reshape(-1,N).mean(1).numpy())
            counts = dict(seed=seed, exact_remote=int(pred.sum()), exact_self=int(self_correct.sum()),
                exact_zero=int(predictions["zero"].eq(y).sum()), localA=int(a.eq(y).sum()), localB=int(b.eq(y).sum()),
                local_oracle=int(oracle.sum()), remote_correct_neither_candidate=int((pred&~oracle).sum()),
                patched_reexecution=int(predictions["active"].eq(recomputed).sum()),
                patched_original=int(predictions["active"].eq(y).sum()),
                patched_copy_donor=int(predictions["active"].eq(y[donor]).sum()),
                placebo_exact=int(predictions["placebo"].eq(y).sum()))
            summary["patches"].append(counts)
            names=list(predictions)
            columns=torch.stack([predictions[k] for k in names],1).tolist()
            for i in range(len(q)):
                ledger.append([seed,i//N,int(q[i]),int(mid[i]),int(y[i]),int(donor[i])//N,int(same[i])//N,
                               int(recomputed[i]),int(y[donor[i]]),*columns[i]])
    d=np.mean(diffs,axis=0)
    boot=np.random.default_rng(4612).choice(d,(5000,len(d))).mean(1)
    summary["peer_minus_self"]=dict(mean=float(d.mean()),conditional_95=np.quantile(boot,[.025,.975]).tolist())
    with gzip.open(out/"predictions.csv.gz","wt") as stream:
        writer=csv.writer(stream)
        writer.writerow(["seed","group","q","F_q","target","donor_group","placebo_group",
                         "recipient_G_donor_F_q","donor_target",*names])
        writer.writerows(ledger)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["patches"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
