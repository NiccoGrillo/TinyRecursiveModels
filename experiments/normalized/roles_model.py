"""An open-loop specialist for a frozen solver with a linear readout.

One worker reads its own three decodes and writes the same field twice.
The solver's decoder fixes how to transport that field between checkpoints.
Only the training objective knows whether four other workers failed.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


READS = (7, 14, 21)
WRITES = (21, 35)  # After each native step, before the next normalization.
ARMS = ("targeted", "shuffled", "ordinary")
PRIORITY = 8.
_INTS = (torch.uint8, torch.int32, torch.int64)


class Writer(nn.Module):
    """Map [B,L] tokens and [B,L,3,V] probabilities to a [B,L,V] bias.

    Grid geometry and vocabulary are shared across checkpoints. No fitted
    latent basis, clock beyond the three fixed reads, or peer observation.
    GroupNorm operates separately on each grid, even in training mode.
    """
    def __init__(self, vocab=6, shape=(30, 30), width=48):
        super().__init__()
        if len(shape) != 2 or min(shape) < 1 or vocab < 2 or width < 1:
            raise ValueError("invalid raster, vocabulary or feature width")
        self.vocab, self.shape = vocab, tuple(shape)
        self.embed = nn.Conv2d((len(READS)+1)*vocab, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GroupNorm(1, width), nn.SiLU(),
                          nn.Conv2d(width, width, 3, padding=d, dilation=d, bias=False))
            for d in (1, 2, 4, 8, 1)
        )
        # A nonzero field at initialization makes one shared gain calibration possible.
        self.head = nn.Sequential(nn.GroupNorm(1, width), nn.SiLU(), nn.Conv2d(width, vocab, 1))

    def forward(self, tokens, probs):
        h, w = self.shape
        if (tokens.ndim != 2 or not len(tokens) or tokens.shape[1] != h*w
                or tokens.dtype not in _INTS or tokens.device != probs.device
                or probs.shape != (*tokens.shape, len(READS), self.vocab)
                or not probs.is_floating_point()):
            raise ValueError("expected integer [B,H*W] tokens and [B,H*W,3,V] probabilities")
        # No derivative through the reads or the solver that produced them.
        x = torch.cat((F.one_hot(tokens.long(), self.vocab).float(),
                       probs.detach().float().flatten(-2)), dim=-1)
        x = self.embed(x.reshape(len(tokens), h, w, -1).permute(0, 3, 1, 2))
        for block in self.blocks:
            x = x + block(x)
        raw = self.head(x).flatten(2).transpose(1, 2).float().tanh()
        # A deliberate constraint on the write. Stablemax is sensitive to
        # common offsets, so the writer may only adjust relative logits.
        return raw - raw.mean(-1, keepdim=True)  # zero sum, each entry in [-2, 2]


def readout_lift(weight):
    """Return frozen [V,H] lift for decoder weight W[V,H], once per checkpoint.

    Supply base.lm_head.weight.to(z.dtype) to match EBR's CastedLinear.
    For a logit field b, the minimum-norm displacement u satisfying Wu=b is
    W.T (W W.T)^-1 b. Equivalently, u is the negative gradient of the
    linear potential -<(W W.T)^-1 b, Wz>. The identity applies before
    casting back, normalizing the state, or taking further native steps.
    """
    if (weight.ndim != 2 or not 1 < weight.shape[0] <= weight.shape[1]
            or not weight.is_floating_point()):
        raise ValueError("expected a wide or square floating readout [V,H]")
    with torch.autocast(device_type=weight.device.type, enabled=False):
        w = weight.detach().float()
        lift = torch.linalg.pinv(w).T.contiguous()
        # Test the inverse once, independent of the run's TF32 matmul policy.
        eye = torch.eye(len(w), device=w.device, dtype=torch.float64)
        if not torch.allclose(lift.double() @ w.double().T, eye, atol=1e-4, rtol=1e-4):
            raise ValueError("readout lacks a stable right inverse")
        return lift


def project(bias, weight):
    """Lift in FP32, without gradients into the solver. Cache readout_lift for repeated use."""
    if (bias.ndim != 3 or not bias.is_floating_point() or weight.ndim != 2
            or bias.shape[-1] != weight.shape[0] or bias.device != weight.device):
        raise ValueError("expected [B,L,V] bias and compatible [V,H] readout")
    with torch.autocast(device_type=bias.device.type, enabled=False):
        return bias.float() @ readout_lift(weight)


def weights(miss, arm, permutation=None, *, priority=PRIORITY):
    """Normalized training weights, one per layout.

    miss[i] is true iff none of four frozen reference attempts exactly
    matched the training target. The shuffled control reassigns this
    very batch's weights. It retains chance overlaps with the actual misses.
    Pass a precomputed permutation so this never changes rollout randomness.
    """
    if arm not in ARMS or not math.isfinite(priority) or priority < 1:
        raise ValueError("invalid role arm or priority")
    if miss.ndim != 1 or not len(miss) or miss.dtype != torch.bool:
        raise ValueError("miss must be a nonempty boolean vector")
    if arm == "shuffled":
        if (permutation is None or permutation.shape != miss.shape or permutation.dtype != torch.long
                or not torch.equal(permutation.sort().values, torch.arange(len(miss), device=permutation.device))):
            raise ValueError("provide a complete within-batch permutation")
        miss = miss.index_select(0, permutation.to(miss.device))
    if arm == "ordinary":
        priority = 1.
    raw = 1 + (priority-1)*miss.float()
    return raw / raw.sum()


def objective(logp, target, miss, arm, permutation=None, *, priority=PRIORITY):
    """One scalar. Score every token against the exact training reference.

    logp is computed by the native solver (EBR uses log_stablemax).
    Mean over tokens per layout, then normalized weighted mean over layouts.
    """
    if (logp.ndim != 3 or not logp.is_floating_point() or min(logp.shape) < 1
            or target.shape != logp.shape[:2] or target.dtype not in _INTS
            or miss.shape != (len(logp),) or target.device != logp.device or miss.device != logp.device):
        raise ValueError("expected [B,L,V] log probabilities, [B,L] targets and [B] misses")
    w = weights(miss, arm, permutation, priority=priority)
    nll = -logp.gather(-1, target.long().unsqueeze(-1)).float().mean((1, 2))
    return (w*nll).sum()
