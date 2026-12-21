"""Secondary diagnostics from unmodified EBR logits. No state updates, RNG or labels."""
import torch


CONTROLS = ("mean", "logmean", "weakest", "entropy", "mode", "medoid", "consensus")


class ObserveDecoder:
    """Pass all native calls through unchanged, retaining the six existing decodes."""

    def __init__(self, base):
        self.base = base
        self.readings = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def decode(self, z):
        output = self.base.decode(z)
        self.readings.append(output.detach())
        return output

    def logits(self, batch):
        if len(self.readings) != 6 or any(v.ndim != 3 or len(v) != 4*batch for v in self.readings):
            raise ValueError("need A and B reads at each of three clocks")
        # Calls are [clock, A/B] with flattened [pair, layout] rows.
        # The frozen bank is [layout, clock, pair, A/B, cell, class].
        raw = torch.stack(self.readings).unflatten(0, (3, 2)).unflatten(2, (4, batch))
        return raw.permute(3, 0, 2, 1, 4, 5).flatten(1, 3)


def stablemax(logits):
    """Same float64 transform used by EBR's loss and the FPRM scoring controls."""
    x = logits.double()
    s = torch.where(x < 0, 1/(1-x+1e-30), 1+x)
    return s/s.sum(-1, keepdim=True)


def choose(scores):
    """Max score, then max mean StableMax probability, then earliest eligible slot."""
    maxima = scores.amax(2, keepdim=True)
    return scores[:, :1].expand_as(scores).masked_fill(scores != maxima, -torch.inf).argmax(2)


@torch.no_grad()
def summarize(inputs, grids, logits, check_native=None):
    """Return scores and choices separately for single-clock pools and the full archive."""
    batch, length = inputs.shape
    if (logits.shape != (batch, 24, length, 6) or grids.shape != logits.shape[:-1]
            or grids.dtype != torch.uint8):
        raise ValueError("expected 24 aligned six-symbol distributions per layout")
    ids = logits.argmax(-1)
    if not torch.equal(ids.byte(), grids):
        raise ValueError("decoder and sealed grid order differ")
    space = inputs[:, None] == 2
    count = space.sum(2)
    if not (torch.isfinite(logits).all() & (count > 0).all()).item():
        raise ValueError("invalid logits or no original spaces")
    p = stablemax(logits)
    if check_native is not None:
        torch.testing.assert_close(p.log(), check_native(logits.double(), -1), rtol=1e-12, atol=1e-12)

    def mean(value):
        return value.masked_fill(~space, 0).sum(2)/count

    # These four scores refer to one candidate, with no cross-clock reduction.
    selected = p.gather(3, ids[..., None]).squeeze(3)
    pointwise = torch.stack((mean(selected), mean(selected.log()),
                             selected.masked_fill(~space, 1).amin(2),
                             mean((p*p.log()).sum(-1))), 1)

    def panel(lo, hi):
        pick = ids[:, lo:hi]
        dist = (pick[:, :, None] != pick[:, None, :]).sum(3)
        mixture = p[:, lo:hi].mean(1)
        support = mixture.gather(2, pick.transpose(1, 2)).transpose(1, 2)
        collective = torch.stack(((dist == 0).sum(2).double(), -dist.sum(2).double(),
                                  mean(support.log())), 1)
        scores = torch.cat((pointwise[:, :, lo:hi], collective), 1)
        return scores, choose(scores)+lo

    parts = [panel(start, start+8) for start in range(0, 24, 8)]
    pooled, all_ids = panel(0, 24)
    choices = [a for _, a in parts] + [all_ids]
    return dict(ranks=torch.cat([s for s, _ in parts], 2), pooled=pooled,
                choice=torch.stack(choices, 1).byte())
