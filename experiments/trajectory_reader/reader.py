"""Recurrent composition of frozen trajectory records on a 30 by 30 board.

The only inputs are puzzle tokens, probabilities and hard guesses. Lane identity
is used for tracking changes and pooling a summary of one attempt, never as an
embedding. Jointly permuting all attempts at every frame preserves the result
up to roundoff. No solver internals, targets or validity checks enter forward.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


SIDE, CLASSES, FRAMES, LANES = 30, 6, 8, 9
CELLS = SIDE * SIDE
WIDTH, HEADS, KEY = 128, 4, 32
HEAD = WIDTH // HEADS


def _positions():
    # First half of each head uses the row, second half the column.
    coord = torch.arange(SIDE, dtype=torch.float32)
    inverse = 10000.0 ** (-torch.arange(HEAD // 4, dtype=torch.float32) / (HEAD // 4))
    line = torch.outer(coord, inverse)
    rows = line[:, None, :].expand(SIDE, SIDE, -1)
    cols = line[None, :, :].expand(SIDE, SIDE, -1)
    angle = torch.cat((rows, cols), -1).reshape(1, CELLS, 1, 1, HEAD // 2)
    return angle.cos(), angle.sin()


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH),
                                nn.GELU(approximate='tanh'), nn.Linear(3 * WIDTH, WIDTH))

    def forward(self, board, cos, sin):
        packed = self.qkv(self.pre(board)).view(*board.shape[:2], 3, HEADS, HEAD)
        # Rotate adjacent pairs for both queries and keys. Cast back to the
        # projection dtype to keep SDPA eligible for fused CUDA kernels.
        pair = packed[:, :, :2]
        a, b = pair[..., ::2], pair[..., 1::2]
        rot = torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
        q, k = rot.flatten(-2).to(packed.dtype).unbind(2)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                              packed[:, :, 2].transpose(1, 2))
        board = board + self.out(attn.transpose(1, 2).reshape_as(board))
        return board + self.ff(board)


class Reader(nn.Module):
    """Same weights and recurrent work for time, last-frame and blind policies."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(CLASSES, WIDTH)
        self.phase = nn.Parameter(0.02 * torch.randn(FRAMES, WIDTH))
        self.local = nn.Sequential(nn.Linear(4 * CLASSES, 48), nn.GELU(approximate='tanh'),
                                   nn.LayerNorm(48))
        self.salience = nn.Linear(48, 1, bias=False)
        self.cell_kv = nn.Linear(48, KEY * 2, bias=False)
        self.lane_kv = nn.Linear(48, KEY * 2, bias=False)
        self.query = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, KEY, bias=False))
        self.null_key = nn.Parameter(torch.zeros(KEY))
        self.write = nn.Linear(KEY, WIDTH, bias=False)
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.norm = nn.LayerNorm(WIDTH)
        self.answer = nn.Linear(WIDTH, CLASSES)
        cos, sin = _positions()
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        self.register_buffer('alphabet', torch.arange(CLASSES), persistent=False)

    def _records(self, probs, votes):
        # Vectorize encoding across frames. No reduction over time or batch.
        hard = (votes[..., None] == self.alphabet).float()
        deviation = hard - hard.mean(2, keepdim=True)
        change = torch.cat((torch.zeros_like(probs[:, :1]), probs[:, 1:] - probs[:, :-1]), 1)
        code = self.local(torch.cat((probs, hard, deviation, change), -1))
        # Each lane at each frame gets a learned summary over its own sites.
        focus = self.salience(code).float().softmax(3)
        summary = (focus * code).sum(3, keepdim=True)
        return (self.cell_kv(code) + self.lane_kv(summary)).chunk(2, -1)

    def _message(self, board, keys, values):
        # One board query per site. The null item has a learned key and a
        # zero value, with prior weight equal to that of all the real items.
        q = self.query(board).unsqueeze(1)
        score = (q * keys).sum(-1, dtype=torch.float32) / math.sqrt(KEY)
        skip = (q * self.null_key).sum(-1) / math.sqrt(KEY) + math.log(LANES)
        weight = torch.cat((score, skip), 1).softmax(1)[:, :-1]
        return self.write((weight[..., None] * values).sum(1))

    def forward(self, ids, probs, votes, mode='time'):
        """Return float32 logits [B,8,900,6] with an intact recurrent graph.

        ids [B,900], probs [B,8,9,900,6], votes [B,8,9,900]. The caller can
        supply CUDA bfloat16 autocast. 'last' never observes previous records.
        'blind' computes every message and multiplies it by zero before use.
        """
        shape = (len(ids), FRAMES, LANES, CELLS)
        if ids.shape != (len(ids), CELLS) or probs.shape != (*shape, CLASSES) or votes.shape != shape:
            raise ValueError('Unexpected trajectory dimensions')
        if mode not in ('time', 'last', 'blind'):
            raise ValueError(f'Unknown reader mode {mode}')
        probs, votes = probs.detach().float(), votes.detach()
        if mode == 'last':
            # Repeat *before* extracting changes. No t-1 for the terminal frame.
            probs = probs[:, -1:].expand_as(probs)
            votes = votes[:, -1:].expand_as(votes)
        keys, values = self._records(probs, votes)
        x = self.tokens(ids.detach().clone())
        board = x
        outputs = []
        for t in range(FRAMES):
            board = board + 0.25 * x + self.phase[t]
            message = self._message(board, keys[:, t], values[:, t])
            board = board + (message * 0.0 if mode == 'blind' else message)
            for block in self.blocks:
                board = block(board, self.cos, self.sin)
            board = self.norm(board)
            outputs.append(board)
        return self.answer(torch.stack(outputs, 1)).float()


def reader_loss(logits, truth, votes):
    """Endpoint CE plus half the ramp-weighted CE of the first seven outputs.

    A fixed weighting shared across policies uses terminal guesses only. A
    unanimously wrong site still gets extra weight. Normalize within each
    puzzle so a board with many disagreements cannot dominate the batch.
    """
    b = len(logits)
    if (logits.shape != (b, FRAMES, CELLS, CLASSES) or truth.shape != (b, CELLS)
            or votes.shape != (b, FRAMES, LANES, CELLS)):
        raise ValueError('Unexpected supervision dimensions')
    y = truth.detach().long()
    final = votes.detach()[:, -1]
    wrong = (final != y[:, None]).float().mean(1)
    disagree = (final != final[:, :1]).any(1)
    weight = 1.0 + 16.0 * wrong + 8.0 * disagree.float()
    labels = y[:, None].expand(-1, FRAMES, -1).reshape(-1)
    ce = F.cross_entropy(logits.float().reshape(-1, CLASSES), labels, reduction='none')
    per_frame = (ce.view(b, FRAMES, CELLS) * weight[:, None]).sum(-1) / weight.sum(-1, keepdim=True)
    ramp = torch.arange(1, FRAMES, dtype=torch.float32, device=logits.device)
    early = (per_frame[:, :-1] * ramp).sum(1) / ramp.sum()
    return (per_frame[:, -1] + 0.5 * early).mean()


def audit_reader():
    """CUDA synthetic gradient and isolation audit. No optimizer or data files."""
    if not torch.cuda.is_available():
        raise RuntimeError('Run the reader audit on a CUDA worker')
    device = torch.cuda.current_device()
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[device]):
        torch.manual_seed(130817)
        model = Reader().cuda().train()
        ids = torch.randint(CLASSES, (2, CELLS), device='cuda')
        truth = torch.randint(CLASSES, ids.shape, device='cuda')
        shape = (2, FRAMES, LANES, CELLS, CLASSES)
        p = torch.randn(shape, device='cuda').softmax(-1).requires_grad_()
        votes = p.detach().argmax(-1)
        messages = []
        hook = model.write.register_forward_hook(lambda m, args, out: messages.append(out))
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids, p, votes)
                loss = reader_loss(logits, truth, votes)
        finally:
            hook.remove()
        if logits.dtype != torch.float32 or not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError('Invalid reader output')
        # Exclude intermediate supervision from this particular credit test.
        last = F.cross_entropy(logits[:, -1].reshape(-1, CLASSES), truth.flatten())
        first_grad, = torch.autograd.grad(last, messages[0], retain_graph=True)
        first = first_grad.float().norm().item()
        loss.backward()
        if p.grad is not None or not 0 < first < math.inf:
            raise RuntimeError('Detached-input or temporal credit failure')
        params = dict(model.named_parameters())
        if any(v.grad is None for v in params.values()):
            raise RuntimeError('Disconnected reader parameter')
        norms = torch.stack([v.grad.norm() for v in params.values()])
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise RuntimeError('Invalid reader gradient')

        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            base = model(ids, p, votes)
            perm = torch.randperm(LANES, device='cuda')
            shuffled = model(ids, p[:, :, perm], votes[:, :, perm])
            relative = ((base - shuffled).norm() / base.norm().clamp_min(1e-8)).item()
            if not relative < 0.02:
                raise RuntimeError(f'Lane permutation changed logits by {relative}')

            def changed(frame):
                other, hard = p.detach().clone(), votes.clone()
                other[:, frame] = other[:, frame].roll(1, -1)
                hard[:, frame] = (hard[:, frame] + 1) % CLASSES
                return other, hard

            early, late = changed(0), changed(-1)
            effect = (base[:, -1] - model(ids, *early)[:, -1]).square().mean().sqrt().item()
            if not 0 < effect < math.inf:
                raise RuntimeError('Early perturbation lost or nonfinite')
            if not torch.equal(base[:, :-1], model(ids, *late)[:, :-1]):
                raise RuntimeError('Earlier outputs have access to a later record')
            if not torch.equal(model(ids, p, votes, 'last'), model(ids, *early, mode='last')):
                raise RuntimeError('Earlier records reached the last-frame reader')
            blind = model(ids, p, votes, 'blind')
            if not torch.equal(blind, model(ids, p.roll(1, -1), (votes + 1) % CLASSES, 'blind')):
                raise RuntimeError('Nonzero message in blind replay')
            if torch.equal(blind, model((ids + 1) % CLASSES, p, votes, 'blind')):
                raise RuntimeError('Blind replay lost access to inputs')
        return dict(parameters=sum(v.numel() for v in params.values()), loss=loss.item(),
                    first_message_grad=first, min_parameter_grad=norms.min().item(),
                    permutation_relative_l2=relative, early_change_final_rms=effect,
                    detached_inputs=True, causal=True, endpoint_only=True, blind=True)
