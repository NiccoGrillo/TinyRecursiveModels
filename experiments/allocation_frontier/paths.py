"""Live computation only. Immutable callers supply frozen weights and puzzle inputs."""
import torch

if __package__:
    from ..live_budget.adaptive import (BATCH, EXTEND, Bank, State, allocate, answer, begin,
                                        compact_tail, finish, observe, prefix, read, reset)
    from ..marginal_value.priority import early_features, forecasts
else:
    from adaptive import (BATCH, EXTEND, Bank, State, allocate, answer, begin,
                          compact_tail, finish, observe, prefix, read, reset)
    from priority import early_features, forecasts

ROUTES = ("gain", "risk")
WIDTH = {"wide16": 16, "wide18": 18}
METHODS = ("short", "full", *ROUTES, *WIDTH)
DESCENTS = dict(short=336, full=1344, gain=651, risk=651, wide16=672, wide18=756)
POLICY = "16439c6ef9d92201f9529f50d45181958974cd700fc25506395a5eddc20f1670"
TEST = "6ff12380d4768aeca30173cb8804be904acaa697af4edec6c91f9f28e2852fd0"
ROOTS = {17: 111000017, 53: 111000053}
START, REPS, CAPACITY = 551764, 24, 186


def columns(method, j):
    """Bank positions used by a reader. Unused suffixes repeat position zero."""
    if j not in range(4):
        raise ValueError("unknown reader")
    if method in ROUTES:
        start = 58+16*(ROUTES.index(method)*4+j)
        return [*range(8), *range(start, start+16)]
    start, size = {"short": (0, 8), "full": (0, 24), "wide16": (24, 16), "wide18": (40, 18)}[method]
    return list(range(start, start+size))


def begin18(ops, base, tokens, seed):
    """Two lanes appended after the first sixteen, preserving the A and B halves."""
    first = begin(ops, base, tokens, seed, 16)
    reset(first.x.device, seed+20)
    last = first.x[:2*BATCH]
    new = ops.fresh(base, last)
    z = torch.cat((first.z.unflatten(0, (2, 8, BATCH)), new.unflatten(0, (2, 1, BATCH))), 1)
    return State(torch.cat((first.x, last)), z.flatten(0, 2), 18, seed)


def width18(ops, base, tokens, seed):
    """Same draws as the 16-wide execution plus independent pair 9.

    The physical batch contains 18*16 rows for 30 steps, then two half
    batches of 9*16 at each of the last 12, like the original width control.
    """
    state = begin18(ops, base, tokens, seed)
    x, z = state.x, state.z
    del state
    reset(z.device, seed+1)
    extra = torch.Generator(device=z.device).manual_seed(seed+11)
    last = torch.Generator(device=z.device).manual_seed(seed+21)
    # Capture only metadata. Do not retain the old latent through the noise closure.
    size, dtype, device = z.shape[1:], z.dtype, z.device
    def noise(groups):
        shape = (groups, 4, BATCH, *size)
        a = torch.randn((groups*4, BATCH, *size), dtype=dtype, device=device).unflatten(0, (groups, 4))
        b = torch.randn(shape, dtype=dtype, device=device, generator=extra)
        c = torch.randn((groups, 1, BATCH, *size), dtype=dtype, device=device, generator=last)
        return .4*torch.cat((a, b, c), 1).flatten(0, 2)
    for _ in range(30):
        z = ops.step(base, z, x, noise(2))
    a, b = z.chunk(2)
    half = x[:len(a)]
    for _ in range(12):
        ea, eb = noise(1), noise(1)
        a, b = ops.step(base, a, half, ea), ops.step(base, b, half, eb)
    return observe(ops, base, State(x, torch.cat((a, b)), 18, seed))


def wide(ops, base, tokens, seed, method):
    if method == "wide18":
        return width18(ops, base, tokens, seed)
    if method != "wide16":
        raise ValueError("unknown width")
    return prefix(ops, base, tokens, seed, 16)[1]


def risk(features, parameters):
    """The very same wrong-answer probability with only one model evaluated."""
    mean, std, beta = (t[0] for t in parameters)
    z = ((features.double()-mean)/std).clamp(-5., 5.)
    return ((z*beta[1:]).sum(-1)+beta[0]).sigmoid()


def deploy(ops, base, model, tokens, seed, params, method):
    """A single standalone deployment. Only the requested policy is charged."""
    if method in WIDTH:
        bank = wide(ops, base, tokens, seed, method)
        return answer(bank, read(model, tokens, bank, WIDTH[method], 42).choose())
    state, bank = prefix(ops, base, tokens, seed)
    if method == "full":
        full = finish(ops, base, state, bank)
        return answer(full, read(model, tokens, full, 8, 168).choose())
    d = read(model, tokens, bank, 8, 42)
    idx = d.choose()
    result = answer(bank, idx)
    if method == "short":
        return result
    if method not in ROUTES:
        raise ValueError("unknown deployment")
    f = early_features(bank, d, idx)
    value = risk(f, params) if method == "risk" else forecasts(f, params)[1][:, 0]
    rows = allocate(-value)
    tail = compact_tail(ops, base, state, bank, rows)
    pick = read(model, tokens.index_select(0, rows), tail, 8, 168).choose()
    return result.index_copy_(0, rows, answer(tail, pick))


def collect(ops, base, readers, x, seed, params):
    """Commit all routes before any suffix. Equal row lists share real compact work."""
    if len(readers) != 4 or len(params) != 4 or len(x) != BATCH:
        raise ValueError("expected four frozen deployments on a complete batch")
    state, start = prefix(ops, base, x, seed)
    early = [read(m, x, start, 8, 42) for m in readers]
    short = [d.choose() for d in early]
    features, probs, priorities, subsets, checks = [], [], [], [], []
    for d, idx, q in zip(early, short, params, strict=True):
        f = early_features(start, d, idx)
        p, priority = forecasts(f, q)
        # Use the exact standalone operation. Audit its order against the original.
        r = risk(f, q)
        rows = torch.stack((allocate(-priority[:, 0]), allocate(-r)))
        checks.append((rows[1] == allocate(-priority[:, 1])).all())
        features.append(f)
        probs.append(p)
        priorities.append(torch.stack((priority[:, 0], r), 1))
        subsets.append(rows)
    rows = torch.stack(subsets, 1)                       # route, reader, active
    masks = torch.zeros((BATCH, 2, 4), dtype=torch.bool, device=x.device)
    masks.scatter_(0, rows.permute(2, 0, 1), True)
    ids = rows.cpu().tolist()
    calls, compact = {}, []
    for i, method in enumerate(ids):
        for j, r in enumerate(method):
            if tuple(r) not in calls:
                calls[tuple(r)] = compact_tail(ops, base, state, start, rows[i, j])
            compact.append(calls[tuple(r)])
    full = finish(ops, base, state, start)
    del state
    w16, w18 = [wide(ops, base, x, seed, m) for m in WIDTH]
    picks, scores, drift = [], [], []
    for j, m in enumerate(readers):
        late = read(m, x, full, 8, 168)
        choices = [short[j], late.choose()]
        logits = [early[j].score, late.score]
        reference = answer(full, choices[1])
        changed = []
        for i in range(len(ROUTES)):
            r, panel = rows[i, j], compact[4*i+j]
            ranking = read(m, x.index_select(0, r), panel, 8, 168)
            choice = ranking.choose()
            choices.append(short[j].index_copy(0, r, choice))
            pad = torch.nn.functional.pad(early[j].score, (0, 16))
            logits.append(pad.index_copy_(0, r, ranking.score))
            unequal = (answer(panel, choice) != reference.index_select(0, r)).any(-1)
            changed.append(unequal.new_zeros(BATCH).index_copy_(0, r, unequal))
        for k, bank in ((16, w16), (18, w18)):
            wide_rank = read(m, x, bank, k, 42)
            choices.append(wide_rank.choose())
            logits.append(wide_rank.score)
        picks.append(torch.stack(choices, 1))
        scores.append(torch.cat(logits, 1))
        drift.append(torch.stack(changed, 1))
    # Materialize only for the sealed replay record. Halted tails are storage padding.
    banks = [full, w16, w18]
    for r, tail in zip(rows.flatten(0, 1), compact, strict=True):
        e = start.e[:, :1].expand(-1, 16).index_copy(0, r, tail.e[:, 8:])
        y = start.y[:, :1].expand(-1, 16, -1).index_copy(0, r, tail.y[:, 8:])
        banks.append(Bank(e, y))
    if not bool(torch.stack(checks).all()):
        raise RuntimeError("standalone risk order differs from frozen forecast")
    return dict(grids=torch.cat([v.y for v in banks], 1),
                energy=torch.cat([v.e for v in banks], 1), scores=torch.stack(scores, 1),
                choice=torch.stack(picks, 2).byte(), route=masks,
                features=torch.stack(features, 1), probs=torch.stack(probs, 1),
                priority=torch.stack(priorities, 2), compact_drift=torch.stack(drift, 2),
                distinct_calls=torch.full((BATCH,), len(calls), dtype=torch.uint8, device=x.device))


def selected(batch, name, reader):
    """Reconstruct a returned grid strictly from the committed choice indices."""
    choices, bank = batch["choice"], batch["grids"]
    ids = torch.tensor(columns(name, reader), device=bank.device)
    idx = ids[choices[:, METHODS.index(name), reader].long()]
    return bank[torch.arange(len(idx), device=bank.device), idx]
