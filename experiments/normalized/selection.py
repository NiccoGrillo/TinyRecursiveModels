"""Untrained A3 selector controls. See SELECTION.md before any fit.

Public panel order matches contrast.py: [layout,start,time,position]. Reader
decisions index candidates time first, then start. Scoring never takes a target.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .contrast import CLOCKS, STARTS, as_time_major
    from ..answer_archive.reader import Decision, Reader, objective, representatives
else:
    from contrast import CLOCKS, STARTS, as_time_major
    from reader import Decision, Reader, objective, representatives


KINDS = ("full", "local", "scalar")


class PointBlock(nn.Module):
    """Two per-position projections. 2 * 5 * width² MACs match (9 + 1) * width²."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv2d(width, 5*width, 1)
        self.out = nn.Conv2d(5*width, width, 1)

    def forward(self, x):
        h = self.norm(x.movedim(1,-1)).movedim(-1,1)
        return x + self.out(F.silu(self.conv(h)))


class LocalReader(Reader):
    """One 3x3 stem, then pointwise processing and the inherited grid reductions."""
    def __init__(self, symbols=6, shape=(30,30), width=32, channels=12):
        # Keep the entire private-reader head, stem, initialization and forward path.
        super().__init__("private", symbols=symbols, shape=shape, width=width, channels=channels)
        self.blocks = nn.Sequential(*(PointBlock(width) for _ in range(3)))

    def context(self, one, k, mode):
        if mode != "private":
            raise ValueError("the patch control cannot read other proposals")
        # Each site sees its candidate symbol, all global symbol fractions and
        # the fraction for its own symbol. Neither summary encodes arrangement.
        freq = one.mean(2, keepdim=True).expand_as(one)
        own = self.record(torch.cat((one, freq, one*freq), -1))
        return own, own.mean(2, keepdim=True).expand_as(own)


class ScalarReader(nn.Module):
    """Order-free contingency counts, clock and energy with the same ranking head."""
    def __init__(self, symbols=6):
        super().__init__()
        self.vocab = symbols
        self.register_buffer("clock", torch.eye(len(CLOCKS)), persistent=False)
        self.confidence = nn.Sequential(nn.Linear(symbols**2+symbols+4, 48), nn.SiLU(),
                                        nn.Linear(48, 1))
        self.cost = nn.Parameter(torch.tensor(-.5))
        self.frequency = nn.Parameter(torch.zeros(symbols))
        nn.init.zeros_(self.confidence[-1].weight)
        nn.init.zeros_(self.confidence[-1].bias)

    def forward(self, x, grids, energy):
        b,c,l = grids.shape
        # Bin (input token, proposed token) pairs over all positions. This
        # includes unchanged symbols and can detect token-count shortcuts.
        pairs = x.long()[:,None]*self.vocab + grids.long()
        hist = pairs.new_zeros((b,c,self.vocab**2), dtype=torch.int32)
        hist.scatter_add_(2, pairs, torch.ones_like(pairs, dtype=hist.dtype))
        table = hist.float().reshape(b,c,self.vocab,self.vocab)
        counts = table.sum(-2)-table.sum(-1)
        time = self.clock.repeat_interleave(STARTS,0).expand(b,-1,-1)
        e = (energy.float()-600)/40
        features = torch.cat((hist.float()/l, time, e[...,None], counts/math.sqrt(l)), -1)
        logit = self.confidence(features).squeeze(-1).float()
        extent = (counts*self.frequency).sum(-1)
        score = logit + extent - F.softplus(self.cost)*e
        return Decision(score, logit, extent, representatives(grids, energy))


def _shape(grids):
    if (grids.ndim != 4 or grids.shape[1:3] != (STARTS,len(CLOCKS))
            or grids.shape[0] == 0 or grids.shape[-1] == 0):
        raise ValueError("expected [layout,8,3,position] in 42/84/168 order")


def _tokens(x, vocab):
    if (x.dtype not in (torch.int32, torch.int64, torch.uint8)
            or x.min() < 0 or x.max() >= vocab):
        raise ValueError("expected integer tokens in the shared vocabulary")


def _energy(grids, energy):
    if (energy is None or energy.shape != grids.shape[:3] or not energy.is_floating_point()
            or energy.device != grids.device or not torch.isfinite(energy).all()):
        raise ValueError("expected aligned finite [layout,8,3] energies")


class Selector(nn.Module):
    """The three learned arms use identical proposal order, costs and tie handling."""
    def __init__(self, kind, *, symbols=6, shape=(30,30), use_energy=True):
        super().__init__()
        if kind not in KINDS or len(shape) != 2 or min(shape) < 1 or symbols < 2:
            raise ValueError("expected a registered selector and positive 2D size")
        self.kind, self.vocab, self.shape = kind, symbols, tuple(shape)
        self.use_energy = use_energy
        if kind == "full":
            self.reader = Reader("private", symbols=symbols, shape=self.shape)
        elif kind == "local":
            self.reader = LocalReader(symbols=symbols, shape=self.shape)
        else:
            self.reader = ScalarReader(symbols=symbols)

    def forward(self, x, grids, energy=None):
        _shape(grids)
        if (x.shape != (len(grids),math.prod(self.shape)) or grids.size(-1) != x.size(-1)
                or x.device != grids.device):
            raise ValueError("inputs and proposals must share layout and device")
        _tokens(x,self.vocab)
        _tokens(grids,self.vocab)
        if self.use_energy:
            _energy(grids,energy)
        else:
            if energy is not None:
                raise ValueError("omit energy entirely for the energy-free variant")
            # This also removes the hidden energy tie break in representatives().
            energy = torch.full(grids.shape[:3],600.,device=grids.device)
        flat, e = as_time_major(grids,energy)
        return self.reader(x,flat,e)


def exact_loss(decision, grids, reference):
    """Only supplied training references supervise the shared objective."""
    _shape(grids)
    if (reference.shape != (len(grids),grids.size(-1)) or reference.device != grids.device
            or reference.dtype not in (torch.int32,torch.int64,torch.uint8)):
        raise ValueError("expected aligned integer training references")
    matches = (grids == reference[:,None,None]).all(-1)
    target = matches.transpose(1,2).flatten(1,2)
    if decision.score.shape != target.shape:
        raise ValueError("decision and training panels disagree")
    return objective(decision,target)


def choose(decision, grids):
    """Return original grid, start index and clock index for each layout."""
    _shape(grids)
    if decision.score.shape != (len(grids),STARTS*len(CLOCKS)):
        raise ValueError("wrong number of scores")
    idx = decision.choose()
    start, clock = idx % STARTS, idx // STARTS
    row = torch.arange(len(grids), device=grids.device)
    return grids[row,start,clock], start, clock


def baseline(grids, energy, method):
    """Energy or whole-answer voting. All occurrences vote before deduplication."""
    _shape(grids)
    _energy(grids,energy)
    g,e = as_time_major(grids,energy)
    keep = representatives(g,e)
    if method == "energy":
        allowed = keep
    elif method == "vote":
        votes = (g[:,:,None] == g[:,None,:]).all(-1).sum(-1)
        allowed = keep & (votes == votes.amax(1,keepdim=True))
    else:
        raise ValueError("expected energy or vote")
    zero = torch.zeros_like(e)
    return choose(Decision(-e,zero,zero,allowed),grids)


def complexity(model):
    """Dense learned projections only, per grid. Excludes arithmetic and memory overhead."""
    macs = 0
    length = math.prod(model.shape)
    for name, layer in model.reader.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            repeats = 1 if name.startswith("confidence.") else length
            macs += repeats*layer.weight.numel()
    return dict(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                projection_macs=macs, panel_projection_macs=macs*STARTS*len(CLOCKS))
