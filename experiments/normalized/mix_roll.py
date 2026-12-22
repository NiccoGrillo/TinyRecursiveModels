"""A3 paired groups of four. Keep canonical eight-lane RNG shapes.

A single prefix or segment can be used without the rest of the benchmark.
The groups are [0,1,2,3] and [4,5,6,7] in interleaved *decoded* order.
A future correction must preserve the state order, noise shapes, and segment
seeding below. Never seed the second solver from its own training seed.
"""
import torch

if __package__:
    from ..live_budget import adaptive as a
else:
    import adaptive as a


def subset(t, groups, half):
    """Gather two of four lane pairs from canonical group-major order."""
    if groups not in (1, 2) or half not in (0, 1) or len(t) != groups*4*a.BATCH:
        raise ValueError("invalid canonical noise or packing")
    return t.unflatten(0, (groups, 4, a.BATCH))[:, 2*half:2*half+2].flatten(0, 2)


def begin(ops, base, tokens, draw, half):
    native = a.begin(ops, base, tokens, draw, 8)
    return a.State(subset(native.x, 2, half), subset(native.z, 2, half), 4, draw)


def noise(z, groups, half):
    """Consume the full eight-start RNG stream, executing only four starts."""
    eps = torch.randn((groups*4, a.BATCH, *z.shape[1:]), dtype=z.dtype, device=z.device)
    return .4 * subset(eps.flatten(0, 1), groups, half).reshape_as(z)


def segment(ops, base, state, half, index):
    if state.k != 4 or state.rows is not None or index not in (1, 2):
        raise ValueError("expected four full-layout trajectories at clock one or two")
    x, z = state.x, state.z
    a.reset(z.device, state.seed + index)
    for _ in range(30):
        z = ops.step(base, z, x, noise(z, 2, half))
    left, right = z.chunk(2)
    xx = x[:len(left)]
    for _ in range(12):
        el, er = noise(left, 1, half), noise(right, 1, half)
        left = ops.step(base, left, xx, el)
        right = ops.step(base, right, xx, er)
    return a.State(x, torch.cat((left, right)), 4, state.seed)


def prefix(ops, base, tokens, draw, half):
    state = segment(ops, base, begin(ops, base, tokens, draw, half), half, 1)
    return state, a.observe(ops, base, state)


@torch.no_grad()
def probe(ops, anchor, donors, tokens, draw):
    """Verify every initial-state lane and every paired innovation on a warmup.

    Use a separately advanced native RNG stream. Never store a history of
    latent-size tensors. This probe cannot establish activation equivalence
    between different batch sizes. The live comparison records that separately.
    """
    full = a.begin(ops, anchor, tokens, draw, 8)
    first, second = [begin(ops, anchor, tokens, draw, h) for h in (0, 1)]
    a0 = a.begin(ops, anchor, tokens, draw, 4)
    if not (torch.equal(first.x, a0.x) and torch.equal(first.z, a0.z)
            and torch.equal(second.z, subset(full.z, 2, 1))):
        raise ValueError("canonical initial states differ")
    for donor in donors:
        if not torch.equal(second.z, begin(ops, donor, tokens, draw, 1).z):
            raise ValueError("donor initialization differs")
    dev = full.z.device
    rng = torch.cuda if dev.type == "cuda" else torch
    for index in (1, 2):
        a.reset(dev, draw + index)
        equal = []
        for groups in [2]*30 + [1]*24:
            z = full.z if groups == 2 else full.z.chunk(2)[0]
            before = rng.get_rng_state()
            native = a.noise(full, z, groups, None)
            after = rng.get_rng_state()
            for h in (0, 1):
                rng.set_rng_state(before)
                expected = subset(native, groups, h)
                actual = noise(expected, groups, h)
                equal.append((expected == actual).all())
                if not torch.equal(after, rng.get_rng_state()):
                    raise ValueError("RNG advance differs")
        if not torch.stack(equal).all():
            raise ValueError("mismatched step noise")
