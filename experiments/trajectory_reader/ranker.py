"""Shared verifier for complete predictions from any set of trajectories.

Scores use only the puzzle, the decoded answers, and their token frequencies.
Call under torch.autocast('cuda', dtype=torch.bfloat16). Largest score wins.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


VOCAB, WIDTH, HEADS = 6, 64, 2


class Context(nn.Module):
    """Local spatial features and unrestricted attention over all positions."""
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.patch = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH),
                                nn.SiLU(), nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x, side):
        m, n, _ = x.shape
        image = self.norm1(x).view(m, side, side, WIDTH).permute(0, 3, 1, 2)
        h = self.patch(image).permute(0, 2, 3, 1).reshape(m, n, WIDTH)
        x = x + F.silu(h)
        packed = self.qkv(self.norm2(x)).view(m, n, 3, HEADS, WIDTH//HEADS)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(context.transpose(1, 2).reshape(m, n, WIDTH))
        return x + self.ff(x)


class Ranker(nn.Module):
    """Permutation equivariant in candidates. Repeated answers count as votes."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(3*VOCAB+1, WIDTH)
        self.blocks = nn.ModuleList([Context(), Context()])
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3))

    def forward(self, ids, candidates):
        b, k, n = candidates.shape
        side = math.isqrt(n)
        if k < 1 or n == 0 or side*side != n or ids.shape != (b, n):
            raise ValueError('Expected aligned square inputs and one or more answers')
        puzzle = F.one_hot(ids, VOCAB).float()[:, None].expand(-1, k, -1, -1)
        answers = F.one_hot(candidates, VOCAB).float()
        # Sum exact integer counts in FP32 before dividing. No slot embeddings,
        # checkpoint names, or ordering-dependent recurrent reduction.
        frequency = answers.mean(1, keepdim=True).expand_as(answers)
        support = frequency.gather(-1, candidates.unsqueeze(-1))
        x = torch.cat((puzzle, answers, frequency, support), dim=-1)
        x = self.input(x.flatten(0, 1))
        for block in self.blocks:
            x = block(x, side)
        error, quality, focus = self.readout(x).float().view(b, k, n, 3).unbind(-1)
        # A rare bad cell can dominate the smooth maximum. The learned pooling
        # term can also attend to other cells that establish its significance.
        risk = (torch.logsumexp(2*error, dim=-1) - math.log(n)) / 2
        score = (quality * (focus + error).softmax(-1)).sum(-1) - risk
        return score, error


def _balanced_bce(logits, target):
    """Equal mass per present class along the last axis, even for one error."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    count = target.sum(-1)
    positive = (loss * target).sum(-1) / count.clamp_min(1)
    negative = (loss * ~target).sum(-1) / (target.size(-1)-count).clamp_min(1)
    both = (count > 0) & (count < target.size(-1))
    return (positive + negative) / (1 + both.long())


def rank_loss(score, error_logits, candidates, truth):
    """Exact-set likelihood, global exact BCE, and local supervision.

    All-wrong and all-correct groups have zero ranking term. Their global and
    local labels still teach correctness. Every puzzle gets equal total weight.
    """
    if (error_logits.shape != candidates.shape or score.shape != candidates.shape[:2]
            or truth.shape != (candidates.size(0), candidates.size(-1))):
        raise ValueError('Incompatible verifier supervision')
    score = score.float()
    errors = candidates != truth[:, None, :]
    exact = ~errors.any(-1)
    # Give an empty positive set all candidates for a finite, exactly zero loss.
    valid = exact | ~exact.any(-1, keepdim=True)
    select = score.logsumexp(-1) - score.masked_fill(~valid, -torch.inf).logsumexp(-1)
    global_loss = _balanced_bce(score, exact)
    local = _balanced_bce(error_logits, errors)
    # Extra weight on contested positions, without suppressing agreement errors.
    disputed = (candidates != candidates[:, :1]).any(1, keepdim=True)
    count = disputed.sum(-1)
    bce = F.binary_cross_entropy_with_logits(error_logits.float(), errors.float(), reduction='none')
    focused = (bce * disputed).sum(-1) / count.clamp_min(1)
    local = torch.where(count > 0, (local + focused) / 2, local)
    return (select + .5*global_loss + .5*local.mean(-1)).mean()


def audit_ranker():
    """GPU-only synthetic check. Leave caller's CPU and current CUDA RNG intact."""
    if not torch.cuda.is_available():
        raise RuntimeError('Run the verifier audit on the cluster GPU')
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.enable_grad():
        torch.random.default_generator.manual_seed(1713)
        torch.cuda.manual_seed(1713)
        model = Ranker().cuda()
        ids = torch.randint(VOCAB, (3, 900), device='cuda')
        truth = torch.randint_like(ids, VOCAB)
        guesses = truth[:, None].repeat(1, 10, 1)
        # All correct, all wrong by one cell, and mixed with duplicates.
        guesses[1, :, 551] = (truth[1, 551] + 1) % VOCAB
        guesses[2, 2:, 8] = (truth[2, 8] + 1) % VOCAB
        guesses[2, 5:, 260] = (truth[2, 260] + 2) % VOCAB
        guesses[2, 8:, 399:] = torch.randint_like(guesses[2, 8:, 399:], VOCAB)
        perm = torch.randperm(10, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            score, error = model(ids, guesses)
            if score.dtype != torch.float32 or error.dtype != torch.float32:
                raise ValueError('Expected FP32 verifier outputs')
            loss = rank_loss(score, error, guesses, truth)
            with torch.no_grad():
                s, e = model(ids, guesses[:, perm])
                parts = torch.stack([rank_loss(score[i:i+1], error[i:i+1], guesses[i:i+1],
                                               truth[i:i+1]) for i in range(3)])
        loss.backward()
        torch.testing.assert_close(parts.mean(), loss.detach())
        torch.testing.assert_close(score[:, perm], s, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(error[:, perm], e, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(score[:, 0], score[:, 1], atol=1e-4, rtol=1e-4)
        norms = torch.stack([p.grad.float().norm() for p in model.parameters()])
        if not (torch.isfinite(parts).all() and torch.isfinite(norms).all() and (norms > 0).all()):
            raise FloatingPointError('Nonfinite verifier loss or invalid gradient')
        return dict(parameters=sum(p.numel() for p in model.parameters()),
                    loss_correct_wrong_mixed=parts.tolist(), min_grad_norm=norms.min().item(),
                    score_permutation_max=(score[:, perm]-s).abs().max().item(),
                    error_permutation_max=(error[:, perm]-e).abs().max().item())
