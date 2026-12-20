"""Pointwise alternatives. The only inter-candidate operation is deduplication."""
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from ..answer_archive.budget import visible
    from ..answer_archive.reader import Decision, Reader, representatives
else:
    from budget import visible
    from reader import Decision, Reader, representatives

CHEAP = ("calibrated", "counts", "combined", "histogram", "patch")
DEEP = ("no_energy", "no_counts", "neither")
ARMS = CHEAP + DEEP
METHODS = ("native", "mode", "private", *ARMS)
NO_ENERGY = ("counts", "no_energy", "neither")
NO_COUNTS = ("calibrated", "no_counts", "neither")


class Challenger(Reader):
    """One clock for deployment, three for original multi-clock supervision."""
    def __init__(self, kind, shape=(30, 30), symbols=6):
        if kind not in ARMS:
            raise ValueError(kind)
        if kind in DEEP:
            # Preserve the exact initial parameter draw and head shapes.
            super().__init__("private", symbols=symbols, shape=shape)
        else:
            nn.Module.__init__(self)
            self.shape = shape
            self.register_buffer("symbols", torch.eye(symbols), persistent=False)
            self.register_buffer("clock", torch.eye(3), persistent=False)
            n = 3 + int(kind not in NO_ENERGY) + symbols * int(kind not in NO_COUNTS)
            if kind == "histogram":
                n += symbols**2
            if kind == "patch":
                # A defect detector with a strict 3x3 receptive field before pooling.
                self.patch = nn.Sequential(nn.Conv2d(symbols*2, 32, 3, padding=1), nn.SiLU(),
                                           nn.Conv2d(32, 32, 1), nn.SiLU(), nn.Conv2d(32, 8, 1))
                n += 24
            self.confidence = nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 64),
                                            nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.confidence[-1].weight)
            nn.init.zeros_(self.confidence[-1].bias)
            if kind not in NO_ENERGY:
                self.cost = nn.Parameter(torch.tensor(-.5))
            if kind not in NO_COUNTS:
                self.frequency = nn.Parameter(torch.zeros(symbols))
        self.kind = kind

    def spatial(self, raw, one, k):
        b, c, _, _ = one.shape
        data = (raw[:, None].expand_as(one), one)
        if self.kind in DEEP:
            data = (*data, *self.context(one, k, "private"))
        z = torch.cat(data, -1).reshape(b*c, *self.shape, -1).movedim(-1, 1)
        z = self.patch(z) if self.kind == "patch" else self.local(self.blocks(self.stem(z)))
        z = z.flatten(2).float()
        return torch.cat((z.mean(2), z.amax(2), z.amin(2)), 1).reshape(b, c, -1)

    def forward(self, x, y, energy, clocks=3):
        b, c, length = y.shape
        k = c // clocks if clocks in (1, 3) else 0
        if not k or k*clocks != c or length != math.prod(self.shape) or energy.shape != (b, c) or x.shape != (b, length):
            raise ValueError("use only the available clock-aligned grids")
        kind = self.kind
        time = self.clock[:clocks, None].expand(-1, k, -1).reshape(1, c, 3).expand(b, -1, -1)
        features = [time]
        if kind not in NO_ENERGY:
            e = (energy.float()-600)/40
            features.append(e[..., None])
            order = energy
        else:
            # No indirect use of energy to choose the training clock for duplicates.
            order = energy.new_zeros((b, c))
            if kind in DEEP:
                features.append(order[..., None])
        if kind != "calibrated":
            raw, one = self.symbols[x.long()], self.symbols[y.long()]
            if kind in DEEP or kind == "patch":
                features.insert(0, self.spatial(raw, one, k))
            if kind not in NO_COUNTS:
                counts = one.sum(2) - raw.sum(1, keepdim=True)
                features.append(counts/math.sqrt(length))
            elif kind in DEEP:
                features.append(one.new_zeros((b, c, len(self.symbols))))
            if kind == "histogram":
                # All transition types. No hand-picked symbols or geometry.
                with torch.autocast(x.device.type, enabled=False):
                    hist = raw[:, None].transpose(-1, -2) @ one
                features.append(hist.flatten(2)/math.sqrt(length))
        logit = self.confidence(torch.cat(features, -1)).squeeze(-1).float()
        extent = (counts*self.frequency).sum(-1) if kind not in NO_COUNTS else torch.zeros_like(logit)
        score = logit + extent
        if kind not in NO_ENERGY:
            score = score - F.softplus(self.cost)*e
        return Decision(score, logit, extent, representatives(y, order))


def early(name, model, x, y, e):
    """Choice from eight reads at 42. A caller cannot pass a hidden future bank."""
    if y.shape[:2] != (len(x), 8) or e.shape != y.shape[:2]:
        raise ValueError("eight early nominees only")
    if name == "native":
        return -e.float(), e.argmin(1)
    if name == "mode":
        count = (y[:, :, None] == y[:, None, :]).all(-1).sum(-1)
        pick = e.masked_fill(count < count.amax(1, keepdim=True), torch.inf).argmin(1)
        return count.float(), pick
    if name == "private":
        out = visible(model, x, y, e, 8, 42)
    else:
        if model.kind != name:
            raise ValueError("mismatched arm")
        out = model(x, y, e, clocks=1)
    return out.score, out.choose()


def active_parameters(name, model):
    if model is None:
        return 0
    count = sum(p.numel() for p in model.parameters())
    if name in DEEP:
        # Fixed zero columns in the hidden head and disabled direct coefficients.
        if name in NO_ENERGY:
            count -= 1 + model.confidence[0].out_features
        if name in NO_COUNTS:
            count -= len(model.symbols)*(1+model.confidence[0].out_features)
    return count
