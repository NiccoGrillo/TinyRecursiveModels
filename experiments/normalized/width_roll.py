"""Fixed-work Maze-Hard sweeps. No labels, selectors or policy selection.

A block is four consecutive slots in *decoded* order. The first two blocks
reproduce MIX1. Each further pair uses the next independent eight-slot draw.
The packed path changes the solver batch shape, never the assigned noise.
"""
import torch

if __package__:
    from . import mix_roll
else:
    import mix_roll

a = mix_roll.a
CLOCKS = (21, 42, 84, 168)


def _roll(ops, base, tokens, draw, depth, history, width, half):
    """Run a native pack or one chosen half of its eight-start counterpart."""
    if width == 4:
        state = mix_roll.begin(ops, base, tokens, draw, half)
    else:
        state = a.begin(ops, base, tokens, draw, width)
    x, z = state.x, state.z
    reads = []

    def observe():
        reads.append(a.observe(ops, base, a.State(x, z, width, draw)))

    def noise(value, groups):
        if width == 4:
            return mix_roll.noise(value, groups, half)
        return a.noise(state, value, groups, extra)

    for segment in range(1, 1 + (depth+41)//42):
        a.reset(z.device, draw+segment)
        extra = None
        if width == 16:
            extra = torch.Generator(device=z.device).manual_seed(draw+10+segment)
        # Keep the native 30 full + 12 split descents even at the 21-step read.
        for step in range(1, 22 if depth == 21 else 31):
            z = ops.step(base, z, x, noise(z, 2))
            if segment == 1 and step == 21 and (history or depth == 21):
                observe()
        if depth == 21:
            break
        left, right = z.chunk(2)
        xx = x[:len(left)]
        for _ in range(12):
            el, er = noise(left, 1), noise(right, 1)
            left = ops.step(base, left, xx, el)
            right = ops.step(base, right, xx, er)
        z = torch.cat((left, right))
        if segment*42 == depth or (history and segment*42 in CLOCKS):
            observe()
    return reads


@torch.no_grad()
def bank(ops, models, tokens, draw, depth, blocks, history=True, packed=False):
    """Return adaptive.Bank, [layout, clock*width, ...], starts varying fastest.

    blocks[i] selects a solver from models for slots 4*i through 4*i+3.
    With history=True include 21, 42, 84, 168 up to depth, never 126.
    With history=False decode just the endpoint. No other depth is exposed.
    """
    if (tokens.ndim != 2 or len(tokens) != a.BATCH or depth not in CLOCKS
            or not 1 <= len(blocks) <= 8
            or any(type(i) is not int or not 0 <= i < len(models) for i in blocks)):
        raise ValueError("invalid width, clock, solver index or layout batch")
    if packed:
        if len(set(blocks)) != 1 or len(blocks) not in (2, 4):
            raise ValueError("native packing requires homogeneous width 8 or 16")
        panels = _roll(ops, models[blocks[0]], tokens, draw, depth, history, 4*len(blocks), None)
    else:
        series = [_roll(ops, models[index], tokens, draw+10*(i//2), depth, history, 4, i%2)
                  for i, index in enumerate(blocks)]
        panels = [item for clock in zip(*series, strict=True) for item in clock]
    if len(panels) == 1:
        return panels[0]
    return a.Bank(torch.cat([p.e for p in panels], 1), torch.cat([p.y for p in panels], 1))


def _part(value, groups, block):
    """Extract four starts from a packed pre-decode tensor for the audit."""
    t = value.unflatten(0, (groups, -1, a.BATCH))
    return t[:, 2*block:2*block+2].flatten(0, 2)


def _paired_noise(ops, models, tokens, draw):
    """Verify all 168 innovations per start against separate native streams.

    A generator state, not a history of 900-token latent arrays, is retained
    for each independent draw. The native implementation has one additional
    generator for starts 9-16. Set and test its state independently.
    """
    small = a.begin(ops, models[0], tokens, draw, 8)
    wide = a.begin(ops, models[0], tokens, draw, 16)
    for i in range(4):
        expected = _part(wide.z, 2, i)
        if i < 2 and not torch.equal(expected, _part(small.z, 2, i)):
            raise ValueError("native initial states do not nest")
        for model in models:
            block = mix_roll.begin(ops, model, tokens, draw+10*(i//2), i%2)
            if not torch.equal(block.z, expected):
                raise ValueError("block initial states differ")
    dev = wide.z.device
    rng = torch.cuda if dev.type == "cuda" else torch
    for segment in range(1, 5):
        a.reset(dev, draw+segment)
        extra = torch.Generator(device=dev).manual_seed(draw+10+segment)
        checks = []
        for groups in [2]*30 + [1]*24:
            z = wide.z if groups == 2 else wide.z.chunk(2)[0]
            before = rng.get_rng_state(), extra.get_state()
            native = a.noise(wide, z, groups, extra)
            after = rng.get_rng_state(), extra.get_state()
            rng.set_rng_state(before[0])
            compact = a.noise(small, z[:len(z)//2], groups, None)
            for i in range(4):
                expected = _part(native, groups, i)
                if i < 2:
                    checks.append((expected == _part(compact, groups, i)).all())
                rng.set_rng_state(before[i//2])
                actual = mix_roll.noise(expected, groups, i%2)
                checks.append((expected == actual).all())
                if not torch.equal(rng.get_rng_state(), after[i//2]):
                    raise ValueError("canonical and native RNG advance differ")
            rng.set_rng_state(after[0])
        if not torch.stack(checks).all():
            raise ValueError("canonical and native innovations differ")


def _same(full, part, start, label):
    end = start + part.y.shape[1]
    if not (torch.equal(full.y[:, start:end], part.y) and torch.equal(full.e[:, start:end], part.e)):
        raise ValueError("rollout parity failed for " + label)


@torch.no_grad()
def probe(ops, models, tokens, draw):
    """Warm-up audit on one full input batch. Different packings may round differently."""
    _paired_noise(ops, models, tokens, draw)
    canonical = bank(ops, models, tokens, draw, 168, (0, 0))
    for j, depth in enumerate(CLOCKS):
        endpoint = bank(ops, models, tokens, draw, depth, (0, 0), history=False)
        _same(canonical, endpoint, j*8, "endpoint " + str(depth))
    for half in (0, 1):
        _, old = mix_roll.prefix(ops, models[0], tokens, draw, half)
        _same(canonical, old, 8+half*4, "MIX1 half " + str(half))
    packing = {}
    for width in (8, 16):
        blocks = (0,) * (width//4)
        packed = bank(ops, models, tokens, draw, 168, blocks, packed=True)
        state, early = a.prefix(ops, models[0], tokens, draw, width)
        reference = a.finish(ops, models[0], state, early, last=168)
        _same(packed, reference, width, "native " + str(width))
        fixed = canonical if width == 8 else bank(ops, models, tokens, draw, 168, blocks)
        packing[str(width)] = dict(grids_changed=int((fixed.y != packed.y).any(-1).sum()),
                                   energies_changed=int((fixed.e != packed.e).sum()),
                                   candidates=int(packed.e.numel()))
    return dict(matched_initial=True, matched_noise=True, clocks=list(CLOCKS),
                canonical_endpoint_replay=True, mix1_replay=True, packed_native_replay=True,
                packing=packing)
