"""An exchange-antisymmetric forecast of a two-action intervention contrast."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments.decision_stability.model import sha256
from .trajectories import HERE

SEEDS = (17, 43, 107)
WIDTH = 48
STEPS = 512


def eligible(x, pivot):
    sites = x == 1
    sites[torch.arange(len(x)), pivot] = False
    return sites


def read_effects(cache, split):
    record = json.loads((cache / f"{split}-effects.json").read_text())
    path = cache / f"{split}-effects.npz"
    if record["archive"] != sha256(path):
        raise ValueError(f"{split} archive mismatch")
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]) for k in data.files if k != "ids"}


def fields(batch, probes=True):
    """Features available before the parent or either shadow computes step two."""
    p, old = batch["p4"], batch["p3"]
    a, b = (batch["pair"] - 2).unbind(1)
    first, other = batch["first"].unbind(1) if probes else (p, p)
    n, size, classes = p.shape
    rows = torch.arange(n)
    pivot = batch["pivot"]
    coord = torch.arange(size)[None, :]
    index = torch.arange(classes)[None, None, :]

    def at(v, digit):
        return v.gather(2, digit[:, None, None].expand(n, size, 1))

    def gather_digit(v):
        return at(v, a) - at(v, b)

    def entropy(v):
        return -(v * v.clamp_min(1.e-7).log()).sum(-1, keepdim=True)

    def pivot_value(v):
        return v[rows, pivot, None, :]

    def pack(*vs):
        return torch.stack([v.expand_as(p) for v in vs], -1)

    delta = first - other
    mean = .5 * (first + other)
    flag = (index == a[:, None, None]).float() - (index == b[:, None, None]).float()
    # Every signed channel changes sign under the joint action swap. The
    # position features are raw addresses, without adjacency or rule masks.
    signed = pack(delta, flag, gather_digit(p), gather_digit(old),
                  entropy(first) - entropy(other),
                  at(first, a) - at(other, b), at(first, b) - at(other, a),
                  pivot_value(delta), pivot_value(gather_digit(p)))
    context = pack(p, old, p - old, mean, mean - p, entropy(p), entropy(mean),
                   p.amax(-1, keepdim=True), mean.amax(-1, keepdim=True),
                   delta.abs().sum(-1, keepdim=True), at(p, a) + at(p, b),
                   at(first, a) + at(other, b), pivot_value(p), pivot_value(mean),
                   (coord.float() / size)[:, :, None], (pivot.float() / size)[:, None, None])
    return torch.cat((context, signed.abs()), -1), signed


class ConditionalForecast(nn.Module):
    """Shared nonlinear coefficients multiplying signed response channels."""
    def __init__(self, context, signed):
        super().__init__()
        scale = signed.square().mean((0, 1, 2)).sqrt().clamp_min(.025)
        self.register_buffer("scale", scale)
        self.register_buffer("center", context.mean((0, 1, 2)))
        self.register_buffer("spread", context.std((0, 1, 2)).clamp_min(.025))
        self.mix = nn.Sequential(nn.Linear(context.shape[-1], WIDTH), nn.SiLU(),
                                 nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                 nn.Linear(WIDTH, signed.shape[-1]))

    def forward(self, context, signed):
        condition = ((context - self.center) / self.spread).clamp(-8, 8)
        return (.075 * self.mix(condition) * (signed / self.scale)).sum(-1)


def potential_fields(batch):
    """No other candidate or its probe appears in a single action's features."""
    p, prev = batch["p4"], batch["p3"]
    n, size, classes = p.shape
    rows = torch.arange(n)
    pivot = batch["pivot"]
    coord = torch.arange(size)[None, :, None] / size
    digit = torch.arange(classes)[None, None, :]

    def for_one(candidate, response):
        index = (candidate-2)[:, None, None].expand(n, size, 1)
        local = response - p
        at_site = response.gather(-1, index)
        channels = (p, prev, p-prev, response, local, local.abs(),
                    response.amax(-1,keepdim=True), p.amax(-1,keepdim=True),
                    local.abs().sum(-1,keepdim=True), p.gather(-1,index),
                    at_site, (digit == index).float(), p[rows,pivot,None,:],
                    response[rows,pivot,None,:], coord, pivot[:,None,None]/size)
        return torch.stack([f.expand_as(p) for f in channels], -1)

    return tuple(for_one(batch["pair"][:, i], batch["first"][:, i]) for i in range(2))


class PotentialForecast(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        pooled = torch.cat((a, b), 0)
        self.register_buffer("center", pooled.mean((0, 1, 2)))
        self.register_buffer("spread", pooled.std((0, 1, 2)).clamp_min(.025))
        self.map = nn.Sequential(nn.Linear(a.shape[-1], WIDTH), nn.SiLU(),
                                 nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))

    def one(self, v):
        return .075 * self.map(((v-self.center)/self.spread).clamp(-8,8)).squeeze(-1)

    def forward(self, a, b):
        return self.one(a) - self.one(b)


def tensors(batch, family):
    pair = potential_fields(batch) if family == "potential" else fields(batch, family == "probe")
    target = batch["deep"][:, 0] - batch["deep"][:, 1]
    mask = eligible(batch["x"], batch["pivot"])
    return (*pair, target, mask)


def loss(model, data):
    context, signed, target, mask = data
    error = model(context, signed) - target
    return (error.square().sum(-1) * mask).sum() / mask.sum()


def fit_network(train, cal, seed, family):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 810)
    kind = PotentialForecast if family == 'potential' else ConditionalForecast
    model = kind(train[0], train[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    best = None
    curve = []
    for step in range(1, STEPS+1):
        ids = torch.randint(len(train[0]), (16,), generator=generator)
        objective = loss(model, [v[ids] for v in train])
        opt.zero_grad(set_to_none=True)
        objective.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            initial_grad = grad.item()
        opt.step()
        if step % 64 == 0:
            with torch.no_grad():
                error = float(loss(model, cal))
                curve.append(dict(step=step, cal_error=error))
                if best is None or error < best["cal_error"]:
                    best = dict(seed=seed, step=step, cal_error=error,
                                initial_grad=initial_grad, parameters=sum(p.numel() for p in model.parameters()))
                    state = {k: t.detach().clone() for k,t in model.state_dict().items()}
    best["curve"] = curve
    return best, state


def linear_controls(train):
    _, signed, target, mask = train
    x = signed[mask].reshape(-1, signed.shape[-1]).double()
    y = target[mask].flatten().double()
    ridge = torch.linalg.solve(x.T @ x + .001 * torch.eye(x.shape[-1]), x.T @ y)
    scale = x[:, 0].dot(y) / x[:, 0].square().sum()
    context = train[0][mask].reshape(len(x), -1)
    size = x.shape[1]*(context.shape[1]+1)
    gram = torch.zeros(size, size, dtype=torch.float64)
    rhs = torch.zeros(size, dtype=torch.float64)
    for start in range(0, len(x), 16384):
        part = slice(start, start+16384)
        v = tensor_products(context[part].double(), x[part])
        gram += v.T @ v
        rhs += v.T @ y[part]
    interaction = torch.linalg.solve(gram + .001*torch.eye(size), rhs)
    return dict(ridge=ridge.float(), scalar=scale.float(), interaction=interaction.float())


def tensor_products(context, signed):
    products = (context.unsqueeze(-1) * signed.unsqueeze(-2)).flatten(-2)
    return torch.cat((signed, products), -1)


def reload_heads(cache):
    payload = torch.load(cache/"heads.pt", weights_only=True, map_location="cpu")
    heads = {}
    for key, state in payload["states"].items():
        shape = (2, 1, 1)
        if key.startswith("potential-"):
            dummy = torch.zeros(*shape, len(state["center"]))
            model = PotentialForecast(dummy, dummy)
        else:
            model = ConditionalForecast(torch.zeros(*shape,len(state["center"])),
                                        torch.zeros(*shape,len(state["scale"])))
        model.load_state_dict(state)
        heads[key] = model.eval()
    return heads, payload["controls"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    train = read_effects(args.cache, "train")
    cal = read_effects(args.cache, "cal")
    states, fits = {}, {}
    start = perf_counter()
    for family in ("probe", "direct", "potential"):
        fit_tensors, cal_tensors = tensors(train, family), tensors(cal, family)
        if family == 'probe':
            controls = linear_controls(fit_tensors)
        for seed in SEEDS:
            key = f"{family}-{seed}"
            fits[key], states[key] = fit_network(fit_tensors, cal_tensors, seed, family)
            print(key, fits[key]["step"], fits[key]["cal_error"], flush=True)
        del fit_tensors, cal_tensors
    chosen = {family:min((f"{family}-{s}" for s in SEEDS), key=lambda k: fits[k]["cal_error"])
              for family in ("probe","direct","potential")}
    path = args.cache/"heads.pt"
    torch.save(dict(states=states, controls=controls), path)
    metadata = dict(fits=fits, selected=chosen, seconds=perf_counter()-start,
                    controls={k:v.tolist() for k,v in controls.items()},
                    checkpoint=sha256(path), forecast=sha256(__file__),
                    protocol=sha256(HERE/"PROTOCOL.md"),
                    archives={name:json.loads((args.cache/f"{name}-effects.json").read_text())
                              for name in ("train","cal")})
    (args.cache/"frozen.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("locked", chosen, flush=True)


if __name__ == "__main__":
    main()
