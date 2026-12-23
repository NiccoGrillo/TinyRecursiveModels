"""C10 conditional low-rank perturbations inside the scalar EBR energy.

The generator sees only puzzle tokens and a slot ID. Its four codes are computed
once per training segment or deployment and carried alongside the embeddings.
Only the modulated projections run inside the energy gradient. No hidden state,
other trajectories, answers or solver-specific score are used to make codes.
"""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("static", "board", "codes", "slots")
ALPHA = .125


class _Residual(nn.Module):
    """Perturb a 256-dimensional projected output before its residual addition."""

    def __init__(self, hidden, rank):
        super().__init__()
        self.scale = ALPHA * math.sqrt(hidden / rank)
        self.down = nn.Parameter(torch.randn(rank, hidden) / math.sqrt(hidden))
        self.up = nn.Parameter(torch.randn(hidden, rank) / math.sqrt(hidden))

    def forward(self, u, gates):
        # Both sets of directions have unit length. The initialization makes
        # residual RMS approximately alpha times branch RMS before fitting.
        down = F.normalize(self.down, dim=1, eps=1e-6).to(u.dtype)
        up = F.normalize(self.up, dim=0, eps=1e-6).to(u.dtype)
        coeff = F.linear(u, down) * gates[:, None, :]
        return u + self.scale * F.linear(coeff, up)


class Generator(nn.Module):
    """Same parameters across the board-context × slot-count factorial.

    Static arms see a spatially constant symbol distribution. The positional
    channels are identical in all arms. The rows of a 4-way Hadamard matrix
    seed four learned queries and the corresponding signs of the coefficients.
    All-positive row zero is the sole query for the one-slot arms.
    """

    def __init__(self, arm, hidden=256, shape=(30, 30), vocab=6, rank=16):
        super().__init__()
        if (arm not in ARMS or len(shape) != 2 or
                any(type(n) is not int or n <= 0 for n in (*shape, hidden, rank, vocab))
                or rank % 4 or 4*rank > hidden):
            raise ValueError("invalid C10 arm, geometry or rank")
        self.arm, self.hidden, self.shape = arm, hidden, tuple(shape)
        self.rank, self.vocab = rank, vocab
        self.conditioned = arm in ("board", "slots")
        self.multiple = arm in ("codes", "slots")
        signs = torch.tensor([[1., 1., 1., 1.], [1., -1., 1., -1.],
                              [1., 1., -1., -1.], [1., -1., -1., 1.]])
        self.register_buffer("signs", signs.repeat(1, rank//4), persistent=False)
        self.register_buffer("alphabet", torch.eye(vocab), persistent=False)
        axes = [torch.linspace(-.25, .25, n) for n in shape]
        self.register_buffer("coords", torch.stack(torch.meshgrid(*axes, indexing="ij")),
                             persistent=False)
        channels = 32
        self.spatial = nn.Sequential(
            nn.Conv2d(vocab+2, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1), nn.SiLU())
        self.query = nn.Linear(rank, channels, bias=False)
        self.readout = nn.Linear(channels, 4*rank)
        self.residuals = nn.ModuleList(_Residual(hidden, rank) for _ in range(4))

    def forward(self, tokens, ids):
        if (tokens.ndim != 2 or not len(tokens) or tokens.shape[1] != math.prod(self.shape)
                or tokens.dtype not in (torch.int32, torch.int64, torch.uint8)
                or ids.shape != (len(tokens),) or ids.dtype != torch.long
                or ids.device != tokens.device):
            raise ValueError("expected puzzle tokens [N,L] and long slot IDs [N]")
        n = len(tokens)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            if self.conditioned:
                field = F.embedding(tokens.long(), self.alphabet).transpose(1, 2)
                field = field.reshape(n, self.vocab, *self.shape)
            else:
                field = self.alphabet.new_full((n, self.vocab, *self.shape), 1./self.vocab)
            features = self.spatial(torch.cat((field, self.coords.expand(n, -1, -1, -1)), 1))
            patches = features.flatten(2).transpose(1, 2)
            patches = F.layer_norm(patches, (patches.size(-1),))
            labels = ids if self.multiple else torch.zeros_like(ids)
            signs = F.embedding(labels, self.signs)
            query = self.query(signs)
            score = (patches * query[:, None]).sum(-1) / math.sqrt(query.size(-1))
            pooled = (patches * score.softmax(1).unsqueeze(-1)).sum(1)
            raw = self.readout(query + pooled).reshape(n, 4, self.rank)
            # Keep each sign, including a common positive quarter across slots.
            gates = signs[:, None] * (1. + .5 * torch.tanh(raw))
            return gates * torch.rsqrt(gates.square().mean(-1, keepdim=True))


def pack(x, codes):
    """Append one metadata row, preserving all puzzle rows and the model dtype."""
    if (x.ndim != 3 or codes.ndim != 3 or not x.is_floating_point()
            or not codes.is_floating_point() or x.device != codes.device
            or codes.shape[:2] != (len(x), 4) or not 0 < 4*codes.shape[2] <= x.shape[2]):
        raise ValueError("expected embeddings [N,L,H] and four codes fitting one row")
    flat = codes.flatten(1).to(x.dtype)
    padding = x.shape[2] - flat.shape[1]
    return torch.cat((x, F.pad(flat, (0, padding))[:, None]), dim=1)


class _Energy(nn.Module):
    """Reuse the original modules by name, including native RoPE and attention."""

    def __init__(self, native, generator):
        super().__init__()
        from models.layers import RMS_NORM_EPS, rms_norm
        self.norm, self.eps = rms_norm, RMS_NORM_EPS
        self.layers, self.energy_head = native.layers, native.energy_head
        self.generator = generator

    def forward(self, latent, puzzle, cos_sin):
        gen = self.generator
        if puzzle.shape != (latent.shape[0], latent.shape[1]+1, gen.hidden):
            raise ValueError("C10 energy requires packed puzzle embeddings")
        gates = puzzle[:, -1, :4*gen.rank].reshape(-1, 4, gen.rank)
        h = latent + puzzle[:, :-1]
        for i, layer in enumerate(self.layers):
            value = layer.self_attn(cos_sin, h)
            update = gen.residuals[2*i](value, gates[:, 2*i])
            h = self.norm(h + update, variance_epsilon=self.eps)
            value = layer.mlp(h)
            update = gen.residuals[2*i+1](value, gates[:, 2*i+1])
            h = self.norm(h + update, variance_epsilon=self.eps)
        return self.energy_head(h).to(torch.float32).squeeze(-1).sum(dim=1)


def _training_embeddings(self, input_ids):
    # Native rollout calls this with the retained maze *after* applying resets.
    x = type(self).input_embeddings(self, input_ids)
    ids = torch.arange(len(input_ids), device=input_ids.device) % 4
    return pack(x, self.level.energy.generator(input_ids, ids))


def install(base, gen, training=False):
    """Install on the auxiliary InnerNetwork before any descent or compilation.

    Training auto-packs the current rows on each segment. At evaluation the
    caller supplies explicit packed gates and draws native-shaped latent noise.
    Separately set train/eval modes and restrict optimizer updates to gen.
    """
    level = base.level
    native = level.energy
    cfg = base.config
    if (type(training) is not bool or not isinstance(gen, Generator)
            or getattr(level, "_compiled_energy_grad", None) is not None
            or "input_embeddings" in vars(base) or hasattr(native, "generator")
            or len(native.layers) != 2 or gen.hidden != cfg.hidden_size or gen.vocab != cfg.vocab_size
            or gen.shape != (cfg.board_height, cfg.board_width)):
        raise ValueError("expected a fresh compatible two-block EBR and generator")
    level.energy = _Energy(native, gen)
    level.energy.training = native.training
    gen.train(native.training)
    if training:
        base.input_embeddings = MethodType(_training_embeddings, base)
    return base
