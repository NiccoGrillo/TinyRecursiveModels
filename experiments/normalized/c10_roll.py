"""C10 auxiliary starts. One complete group of four under the MIX1 noise stream.

All observations, including terminal energy, use the unmodified solver. The
first four starts and the reader are outside this module. No labels or scores
of correctness enter the rollout.
"""
import torch

if __package__:
    from . import c10_model, mix_roll
else:
    import c10_model, mix_roll


a = mix_roll.a
BATCH = a.BATCH
REPEATS = ("repeat0", "repeat1", "repeat2", "repeat3")
POLICIES = ("off", "mixed", *REPEATS, "guard", "random", "delayed")
RANDOM_OFFSET = 1000000000


@torch.no_grad()
def native_trace(ops, base, tokens, draw):
    """Replay only the unmodified second half outside the timed comparison.

    Return uint8 decoded grids [maze, slot, cell] at 7, 21 and 42. The first
    two taps occur before the split into two subgroups. The final grids come
    directly from the native MIX1 call, which also supplies the noise schedule.
    """
    if (type(draw) is not int or draw < 0 or tokens.ndim != 2 or len(tokens) != BATCH
            or tokens.dtype not in (torch.int32, torch.int64, torch.uint8)
            or getattr(base, "training", False) or torch.is_inference_mode_enabled()):
        raise ValueError("invalid C10 native trace")
    grids = {}

    class Recorder:
        def __init__(self):
            self.fresh, self.energy = ops.fresh, ops.energy
            self.calls = 0

        def step(self, model, z, x, eps):
            state = ops.step(model, z, x, eps)
            self.calls += 1
            if self.calls in (7, 21):
                left, right = (model.decode(w).argmax(-1).byte() for w in state.chunk(2))
                # Interleave the same two subgroups as adaptive.observe().
                pairs = torch.stack((left, right), 1).unflatten(0, (2, BATCH))
                grids[self.calls] = pairs.transpose(0, 1).flatten(1, 2).contiguous()
            return state

    recorder = Recorder()
    _, bank = mix_roll.prefix(recorder, base, tokens, draw, 1)
    if recorder.calls != 30 + 2*12:
        raise ValueError("unexpected native step packing")
    grids[42] = bank.y
    return grids


def _packed(values):
    """[maze, decoded slot] to packed lanes 0,2,1,3 with mazes innermost."""
    return values.reshape(BATCH, 2, 2).permute(2, 1, 0).reshape(-1)


def _decoded(values):
    return values.reshape(2, 2, BATCH).permute(2, 1, 0).reshape(BATCH, 4)


def _movement(before, after):
    """Relative L2 displacement over the whole hidden grid of each trajectory."""
    z = before.float().flatten(1)
    movement = torch.linalg.vector_norm(after.float().flatten(1)-z, dim=1)
    return _decoded(movement / torch.linalg.vector_norm(z, dim=1).clamp_min(1e-12))


def _retire(active, signal):
    # argmin breaks exact ties by the first decoded slot. Never reactivate.
    take = signal.masked_fill(~active, torch.inf).argmin(1, keepdim=True)
    return active.scatter(1, take, False)


@torch.no_grad()
def run(ops, base, alt, gen, tokens, draw, policy="mixed", context=None):
    """Return a Bank for decoded slots 4..7, plus optional [B,4] guard telemetry.

    After steps 7 and 21 True in mask7/mask21 means modulated. The smallest
    signal among still active lanes resumes native dynamics, keeping the
    current latent. Guard uses last-step movement and random uses independent
    uniform priorities. Delayed switches on all four after the native prefix.
    """
    if context is None:
        context = tokens
    if (policy not in POLICIES or type(draw) is not int or draw < 0
            or tokens.ndim != 2 or len(tokens) != BATCH
            or tokens.shape != context.shape or tokens.device != context.device
            or any(t.dtype not in (torch.int32, torch.int64, torch.uint8) for t in (tokens, context))
            or any(getattr(m, "training", False) for m in (base, alt, gen))
            or torch.is_inference_mode_enabled()):
        raise ValueError("invalid C10 rollout")

    device = tokens.device
    state = mix_roll.begin(ops, base, tokens, draw, 1)
    x, z = state.x, state.z
    if policy in REPEATS:
        ids = torch.full((4*BATCH,), REPEATS.index(policy), device=device, dtype=torch.long)
    else:
        ids = _packed(torch.arange(4, device=device).expand(BATCH, 4))
    codes = gen(context.repeat(4, 1), ids)
    if (codes.ndim != 3 or codes.shape[:2] != (4*BATCH, 4) or codes.dtype != torch.float32
            or codes.device != device):
        raise ValueError("invalid C10 gates")
    if policy == "off":
        codes = torch.zeros_like(codes)

    guard = policy in ("guard", "random")
    delayed = guard or policy == "delayed"
    info = {}
    if guard:
        active = torch.ones((BATCH, 4), dtype=torch.bool, device=device)
    if policy == "random":
        private = torch.Generator(device=device).manual_seed(draw+RANDOM_OFFSET)
        priority = torch.rand((2, BATCH, 4), device=device, generator=private)

    # Prefix assignments use the native call itself. Zero-gate 'off' deliberately
    # runs the modulated implementation to allow a bitwise parity check.
    model, puzzle = (base, x) if delayed else (alt, c10_model.pack(x, codes))
    a.reset(device, draw+1)
    for t in range(1, 31):
        before = z
        z = ops.step(model, z, puzzle, mix_roll.noise(z, 2, 1))
        if (t == 7 and delayed) or (t == 21 and guard):
            if guard:
                signal = (priority[int(t == 21)] if policy == "random"
                          else _movement(before, z))
                active = _retire(active, signal)
                info["mask"+str(t)] = active
                info["signal"+str(t)] = signal
                codes = codes.masked_fill(~_packed(active)[:, None, None], 0.)
            model, puzzle = alt, c10_model.pack(x, codes)

    # The two subgroups share the puzzle, but can have different modifiers.
    # Preserve the exact 30+12 draw order, including both draws before stepping.
    left, right = z.chunk(2)
    x_left, x_right = puzzle.chunk(2)
    for _ in range(12):
        el, er = mix_roll.noise(left, 1, 1), mix_roll.noise(right, 1, 1)
        left = ops.step(model, left, x_left, el)
        right = ops.step(model, right, x_right, er)
    final = a.State(x, torch.cat((left, right)), 4, draw)
    return a.observe(ops, base, final), info
