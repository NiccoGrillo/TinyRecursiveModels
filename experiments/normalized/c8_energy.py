"""Persistent C8 roles inside both energy blocks of the original Maze EBR.

Install on a freshly constructed training LossHead *before* optimizers, EMA
registration or the first descent. Keep row order fixed across all segments.
For deployment, fold a selected role into the unmodified model's state dict.
"""
import torch
from torch import nn
from torch.nn import functional as F


class RoleProjection(nn.Module):
    """Two independent row halves use an identical computation in both arms."""

    def __init__(self, original, other):
        super().__init__()
        self.weight = original.weight
        self.register_parameter("other", other)
        self.bias = None

    def forward(self, x):
        if x.ndim != 3 or x.size(0) < 2 or x.size(0) % 2:
            raise ValueError("expected two equal, nonempty [batch, cells, hidden] groups")
        a, b = x.chunk(2, dim=0)
        second = self.weight if self.other is None else self.other
        # Exactly the CastedLinear convention, including the BF16 weight cast.
        return torch.cat((F.linear(a, self.weight.to(x.dtype)),
                          F.linear(b, second.to(x.dtype))), dim=0)


def install(head, split: bool, seed: int):
    """Install in place and return head. Preserve all original names and values.

    A holds the original parameter object. Draw B with the original layer
    constructor on the same device under a private RNG scope. With split=False
    there are no additional parameter objects or names.
    """
    if type(split) is not bool or type(seed) is not int:
        raise ValueError("expected a boolean split flag and integer seed")
    level = head.model.inner.level
    if getattr(level, "_compiled_energy_grad", None) is not None:
        raise ValueError("install before compiling the energy gradient")
    blocks = level.energy.layers
    if len(blocks) != 2:
        raise ValueError("expected two EBR energy blocks")
    targets = [(parent, name, getattr(parent, name)) for layer in blocks
               for parent, name in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj"))]
    device = targets[0][2].weight.device
    for _, _, old in targets:
        if (isinstance(old, RoleProjection) or old.bias is not None or old.weight.ndim != 2
                or old.weight.device != device or not old.weight.requires_grad):
            raise ValueError("expected fresh trainable bias-free projections on one device")
    if len({id(m.weight) for _,_,m in targets}) != 4:
        raise ValueError("original output projections must be distinct")

    devices = [device.index] if device.type == "cuda" else []
    replacements = []
    with torch.random.fork_rng(devices=devices):
        # torch.manual_seed would also reseed unrelated devices.
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        with torch.device(device):
            for parent,name,old in targets:
                other = None
                if split:
                    out_features,in_features = old.weight.shape
                    fresh = type(old)(in_features,out_features,bias=False)
                    # In the EBR this invokes CastedLinear's native rescaled
                    # truncated-normal initialization, not nn.Linear's default.
                    other = fresh.to(device=device,dtype=old.weight.dtype).weight
                replacements.append((parent,name,RoleProjection(old,other).train(old.training)))
    for parent,name,projection in replacements:
        setattr(parent,name,projection)
    return head


def native(weights, role):
    """A plain A1 weight view, sharing tensor storage with the supplied mapping.

    Supports full LossHead, inner, and energy-only prefixes. Use this on the
    final EMA shadow or state_dict, never the outer checkpoint container.
    """
    if role not in ("a","b"):
        raise ValueError("role must be 'a' or 'b'")
    names = {name for name in weights if name.endswith(".other")}
    originals = {name[:-len("weight")] for name in weights
                 if name.endswith((".self_attn.o_proj.weight",".mlp.down_proj.weight"))}
    if len(originals) != 4 or (names and names != {prefix+"other" for prefix in originals}):
        raise ValueError("expected four original projections and either four or zero role B tensors")
    folded = {k:v for k,v in weights.items() if k not in names}
    for name in names:
        key = name[:-len("other")]+"weight"
        original, alternate = weights[key], weights[name]
        if (original.shape != alternate.shape or original.dtype != alternate.dtype
                or original.device != alternate.device):
            raise ValueError("incompatible role projection")
        if role == "b":
            folded[key] = alternate
    return folded


def count(head):
    """Number of distinct parameters, counting each tensor element once."""
    return sum(p.numel() for p in head.parameters())


def counts(head):
    """native is one folded role. per_role counts private projection values.

    For the tied control every parameter is shared and per_role is zero.
    """
    total = count(head)
    extra = sum(p.numel() for name,p in head.named_parameters() if name.endswith(".other"))
    return dict(total=total, native=total-extra, extra=extra, shared=total-2*extra, per_role=extra)
