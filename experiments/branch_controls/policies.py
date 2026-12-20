"""Whole-board proposals. Decisions depend only on the current puzzle and frozen model."""
from dataclasses import dataclass

import torch

from ..grid_reader.panel import CLOCKS, Panel, branch, generate, inputs, probabilities

BATCH = 64
N = 16384
HALF = N//2
RANDOM = ("random0", "random1", "random2")
METHODS = ("uncertainty", *RANDOM, "serial16", "serial26", "archive", "alternating", "views", "hybrid")
# Number of unmodified observations, number of macro updates, serial dependencies.
COUNTS = dict(uncertainty=(9, 26, 16), serial16=(1, 16, 16), serial26=(1, 26, 26),
              archive=(26, 26, 26), alternating=(11, 26, 16), views=(26, 26, 13),
              hybrid=(6, 26, 11), **{k: (9, 26, 16) for k in RANDOM})
SINGLES = (6, 8, 10, 12, 14)
TEST_ROOT = 513761
DEV_ROOT = 617807


def generator(x, seed):
    return torch.Generator(device=x.device).manual_seed(seed)


def permutations(n, width, device, rng):
    return torch.rand((n, width), device=device, generator=rng, dtype=torch.float64).argsort(1)


@dataclass
class Transform:
    # entry [b, i] gives the position in the original puzzle copied into transformed slot i.
    positions: torch.Tensor
    # entry [b, d] gives the label of symbol d after transformation.
    digits: torch.Tensor

    def apply(self, x):
        return self.digits.gather(1, x.gather(1, self.positions).long()).to(x.dtype)

    def invert(self, y):
        if y.ndim != 3 or y.shape[::2] != self.positions.shape:
            raise ValueError("expected an intact board bank")
        order = self.positions.argsort(1)[:, None].expand_as(y)
        back = self.digits.argsort(1)[:, None].expand(-1, y.shape[1], -1)
        return back.gather(2, y.gather(2, order).long()).to(y.dtype)


def symmetry(x, seed):
    """Task-specific restatement rival. No matching, projection or correctness check."""
    n, device = len(x), x.device
    rng = generator(x, seed)
    def axis():
        groups = permutations(n, 3, device, rng)
        inside = permutations(3*n, 3, device, rng).reshape(n, 3, 3)
        return (3*groups[:, :, None]+inside).reshape(n, 9)
    rows, cols = axis(), axis()
    ordered = 9*rows[:, :, None] + cols[:, None, :]
    flip = torch.randint(0, 2, (n, 1, 1), generator=rng, device=device).bool()
    positions = torch.where(flip, ordered.transpose(1, 2), ordered).reshape(n, 81)
    fixed = torch.arange(2, device=device)[None].expand(n, -1)
    digits = torch.cat((fixed, 2+permutations(n, 9, device, rng)), 1)
    return Transform(positions, digits)


def random_branch(x, p, rng):
    """Draw a fresh blank independently per puzzle and clock, preserving digit ranking."""
    draw = torch.rand(x.shape, dtype=torch.float64, generator=rng, device=x.device)
    site = draw.masked_fill(x != 1, torch.inf).argmin(1)
    top = p[..., 2:].topk(2, dim=-1).indices
    pair = top[torch.arange(len(x), device=x.device), site]+2
    for i in range(2):
        yield x.scatter(1, site[:, None], pair[:, i:i+1].to(x.dtype))


def capture(model, x, depth, clocks, trial=None, rng=None):
    """Keep actual parent states. Every child releases its temporary clue before decoding."""
    b, blank = inputs(x), x == 1
    state = model.initial(b)
    boards, feats = [], []

    def record(s, z):
        p = probabilities(z)
        boards.append(z.argmax(-1).byte())
        highest = p.amax(-1)
        avg = (highest*blank).sum(1)/blank.sum(1)
        low = highest.masked_fill(~blank, 1.).amin(1)
        feats.append(torch.stack((avg, low, model.q_logit(s)), 1))
        return p

    for t in range(1, depth+1):
        state, z = model.step(state, b)
        if t not in clocks:
            continue
        p = record(state, z)
        if trial is None or (trial == "alternating" and t not in SINGLES):
            continue
        if trial == "random":
            edits = random_branch(x, p, rng)
        elif trial in ("pair", "alternating"):
            edits = branch(x, p)
        else:
            raise ValueError("unregistered branch intervention")
        for i, edited in enumerate(edits):
            if trial == "alternating" and i != SINGLES.index(t) % 2:
                continue
            child, _ = model.step(state, inputs(edited))
            child, out = model.step(child, b)
            record(child, out)
    return Panel(x, torch.stack(boards, 1), torch.stack(feats, 1))


@torch.no_grad()
def proposals(model, x, name, seed):
    if name == "uncertainty":
        return generate(model, x, serial=False)[0]
    if name in RANDOM:
        return capture(model, x, 14, CLOCKS, "random", generator(x, seed+RANDOM.index(name)))
    if name == "alternating":
        return capture(model, x, 16, (*SINGLES, 16), "alternating")
    if name == "archive":
        return capture(model, x, 26, tuple(range(1, 27)))
    if name in ("serial16", "serial26"):
        t = COUNTS[name][1]
        return capture(model, x, t, (t,))
    if name in ("views", "hybrid"):
        transform = symmetry(x, seed+7)
        args = (13, tuple(range(1, 14)), None) if name == "views" else (9, (9,), "pair")
        a = capture(model, x, *args)
        b = capture(model, transform.apply(x), *args)
        return Panel(x, torch.cat((a.grids, transform.invert(b.grids)), 1),
                     torch.cat((a.features, b.features), 1))
    raise ValueError("unregistered policy")


@torch.no_grad()
def solve(model, x, name, seed):
    """Return one intact board. Time terminal serial controls without a post-hoc scorer."""
    if name in ("serial16", "serial26"):
        b = inputs(x)
        state = model.initial(b)
        for _ in range(COUNTS[name][1]):
            state, z = model.step(state, b)
        return z.argmax(-1).byte()
    p = proposals(model, x, name, seed)
    return p.grids[torch.arange(len(x), device=x.device), p.features[..., 0].argmax(1)]
