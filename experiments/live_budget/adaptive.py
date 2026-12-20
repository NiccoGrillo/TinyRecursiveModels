"""Matched-noise live execution. This module has no access to answers or outcome flags."""

from dataclasses import dataclass

import torch

if __package__:
    from ..answer_archive.budget import visible
else:
    from budget import visible


BATCH = 16
EXTEND = 5
ROUTES = ("reader", "energy")
METHODS = ("short", "depth", "full", "wide", *ROUTES, "narrow")
FIXED = {"short": (8, 42), "depth": (8, 84), "full": (8, 168),
         "wide": (16, 42), "narrow": (4, 84)}


@dataclass
class Bank:
    e: torch.Tensor       # layout, clock * lane
    y: torch.Tensor       # layout, clock * lane, position

    def subset(self, rows):
        return Bank(self.e.index_select(0, rows), self.y.index_select(0, rows))

    def append(self, new):
        return Bank(torch.cat((self.e, new.e), 1), torch.cat((self.y, new.y), 1))


@dataclass
class State:
    x: torch.Tensor       # lane * layout, position, hidden
    z: torch.Tensor
    k: int
    seed: int
    rows: torch.Tensor | None = None

    def compact(self, rows):
        if self.rows is not None or self.k != 8 or rows.shape != (EXTEND,):
            raise ValueError("compact eight ordinary trajectories once")
        def take(t):
            return t.unflatten(0, (self.k, BATCH)).index_select(1, rows).flatten(0, 1)
        return State(take(self.x), take(self.z), self.k, self.seed, rows)


def reset(device, seed):
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    else:
        torch.random.default_generator.manual_seed(seed)


def begin(ops, base, tokens, seed, k=8):
    """The first eight draws always use the collector's original packed shape."""
    if k not in (4, 8, 16) or len(tokens) != BATCH:
        raise ValueError("use complete batches with a registered width")
    emb = base.input_embeddings(tokens)
    x = emb.repeat(8, 1, 1)
    reset(x.device, seed)
    z = ops.fresh(base, x)
    if k != 8:
        z = z.unflatten(0, (2, 4, BATCH))
        if k == 4:
            z = z[:, :2]
        else:
            reset(x.device, seed + 10)
            other = ops.fresh(base, x).unflatten(0, (2, 4, BATCH))
            z = torch.cat((z, other), 1)
        z = z.flatten(0, 2)
        x = emb.repeat(k, 1, 1)
    return State(x, z, k, seed)


def noise(state, z, groups, extra):
    """Native draw first, then gather the surviving layouts or lanes on device.

    Only random draws use canonical shape. Solver activations use the live batch.
    The second eight lanes of the wide policy have a distinct generator.
    """
    shape = (groups * 4, BATCH, *z.shape[1:])
    eps = torch.randn(shape, dtype=z.dtype, device=z.device)
    if state.rows is not None:
        eps = eps.index_select(1, state.rows)
    elif state.k != 8:
        eps = eps.unflatten(0, (groups, 4))
        if state.k == 4:
            eps = eps[:, :2]
        else:
            more = torch.randn(eps.shape, dtype=z.dtype, device=z.device, generator=extra)
            eps = torch.cat((eps, more), 1)
    return .4 * eps.reshape_as(z)


def advance(ops, base, state, segment):
    """42 descents in the prior 30+12 packing, no decoding or routing."""
    if segment not in (1, 2, 3, 4):
        raise ValueError("unknown segment")
    x, z = state.x, state.z
    reset(z.device, state.seed + segment)
    extra = None
    if state.k == 16:
        extra = torch.Generator(device=z.device).manual_seed(state.seed + 10 + segment)
    for _ in range(30):
        z = ops.step(base, z, x, noise(state, z, 2, extra))
    a, b = z.chunk(2)
    half = x[:len(a)]
    for _ in range(12):
        ea, eb = noise(state, a, 1, extra), noise(state, b, 1, extra)
        a, b = ops.step(base, a, half, ea), ops.step(base, b, half, eb)
    return State(x, torch.cat((a, b)), state.k, state.seed, state.rows)


def observe(ops, base, state):
    """Interleave A0 B0 A1 B1 after native endpoint energy and whole-grid decode."""
    a, b = state.z.chunk(2)
    x = state.x[:len(a)]
    def read(w):
        return ops.energy(base, w, x), base.decode(w).argmax(-1).byte()
    def packed(u, v):
        pair = torch.stack((u, v), 1).unflatten(0, (state.k // 2, -1))
        return pair.transpose(0, 1).flatten(1, 2).contiguous()
    ea, ya = read(a)
    eb, yb = read(b)
    return Bank(packed(ea, eb), packed(ya, yb))


def prefix(ops, base, tokens, seed, k=8):
    state = advance(ops, base, begin(ops, base, tokens, seed, k), 1)
    return state, observe(ops, base, state)


def finish(ops, base, state, bank, last=168):
    """Continue the supplied carry, keeping original grids and time tags."""
    if last not in (42, 84, 168):
        raise ValueError("unknown depth")
    for seg in range(2, 1 + last // 42):
        state = advance(ops, base, state, seg)
        if seg in (2, 4):
            bank = bank.append(observe(ops, base, state))
    return bank


def read(model, tokens, bank, k, depth):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):
        return visible(model, tokens, bank.y, bank.e, k, depth)


def winning_score(rank, index):
    return rank.gather(1, index[:, None]).squeeze(1)


def allocate(values):
    """Lowest first, preserving original input order on ties and in the compact batch."""
    if values.shape != (BATCH,):
        raise ValueError("one scalar for each layout in the batch")
    return torch.argsort(values, stable=True)[:EXTEND].sort().values


def route(early, decision, choice, method):
    if early.e.shape != (BATCH, 8) or decision.score.shape != early.e.shape:
        raise ValueError("routing requires the isolated first clock")
    if method == "reader":
        return allocate(winning_score(decision.score, choice))
    if method == "energy":
        return allocate(-early.e.amin(1))
    raise ValueError("unknown policy")


def compact_tail(ops, base, state, bank, rows):
    return finish(ops, base, state.compact(rows), bank.subset(rows))


def answer(bank, choice):
    return bank.y[torch.arange(len(choice), device=choice.device), choice]


def deploy(ops, base, model, tokens, seed, method):
    """One real standalone policy. Includes final answer assembly in original row order."""
    if method in FIXED:
        k, depth = FIXED[method]
        state, bank = prefix(ops, base, tokens, seed, k)
        bank = finish(ops, base, state, bank, depth)
        return answer(bank, read(model, tokens, bank, k, depth).choose())
    state, bank = prefix(ops, base, tokens, seed)
    first = read(model, tokens, bank, 8, 42)
    idx = first.choose()
    rows = route(bank, first, idx, method)
    result = answer(bank, idx)
    late = compact_tail(ops, base, state, bank, rows)
    pick = read(model, tokens.index_select(0, rows), late, 8, 168).choose()
    return result.index_copy_(0, rows, answer(late, pick))


def collect_batch(ops, base, readers, tokens, seed):
    """Reuse only identical prefix computations. Every distinct routing is run live."""
    if len(readers) != 4:
        raise ValueError("use all private fits")
    state, start = prefix(ops, base, tokens, seed)
    first = [read(m, tokens, start, 8, 42) for m in readers]
    short = [d.choose() for d in first]
    # Commit to all decisions before even the first late state is computed.
    rows = [route(start, d, idx, "reader") for d, idx in zip(first, short, strict=True)]
    rows.append(route(start, first[0], short[0], "energy"))
    masks = [torch.zeros(BATCH, dtype=torch.bool, device=tokens.device).index_fill_(0, r, True)
             for r in rows]
    compact = [compact_tail(ops, base, state, start, r) for r in rows]
    # A shared selected subset depends on the solver alone under energy routing.
    # Reader routing uses four actual compact runs, regardless of mask overlaps.
    late = finish(ops, base, state, start)
    middle = Bank(late.e[:, :16].contiguous(), late.y[:, :16].contiguous())
    fixed = {"depth": middle, "full": late}
    for method in ("wide", "narrow"):
        k, depth = FIXED[method]
        new_state, bank = prefix(ops, base, tokens, seed, k)
        fixed[method] = finish(ops, base, new_state, bank, depth)
    del state, new_state
    choices = {"short": short}
    finite = [torch.isfinite(d.score).all() for d in first]
    for method, bank in fixed.items():
        rank = [read(m, tokens, bank, *FIXED[method]) for m in readers]
        choices[method] = [d.choose() for d in rank]
        finite.extend(torch.isfinite(d.score).all() for d in rank)
        if method == "full":
            full = rank

    # Compare to the retrospective proxy. It must not choose the actual routes.
    early_values, sd, cd, rd = [], [], [], []
    for j, (d, idx) in enumerate(zip(first, short, strict=True)):
        early_values.append(winning_score(d.score, idx))
        retro = full[j].score[:, :8]
        retro_idx = retro.masked_fill(~d.keep, -torch.inf).argmax(1)
        retro_mask = torch.zeros_like(masks[j]).index_fill_(
            0, allocate(winning_score(retro, retro_idx)), True)
        sd.append((retro-d.score).abs().amax(1))
        cd.append(idx != retro_idx)
        rd.append(masks[j] != retro_mask)

    masks_out, grid, ed, choice_diff, answer_diff = [], [], [], [], []
    stack = lambda xs: torch.stack(xs, 1)
    for method in ROUTES:
        changed, delta, id_diff, grid_diff, routed, picks = [], [], [], [], [], []
        for j, model in enumerate(readers):
            q = j if method == "reader" else len(readers)
            r, panel = rows[q], compact[q]
            d = read(model, tokens.index_select(0, r), panel, 8, 168)
            finite.append(torch.isfinite(d.score).all())
            take = d.choose()
            picks.append(short[j].index_copy(0, r, take))
            routed.append(masks[q])
            reference = late.subset(r)
            replay_idx = choices["full"][j].index_select(0, r)
            def scatter(x):
                return x.new_zeros(BATCH).index_copy_(0, r, x)
            changed.append(scatter((panel.y[:, 8:] != reference.y[:, 8:]).any(-1).sum(1)))
            delta.append(scatter((panel.e[:, 8:] - reference.e[:, 8:]).abs().amax(1)))
            id_diff.append(scatter(take != replay_idx))
            grid_diff.append(scatter((answer(panel, take) != answer(reference, replay_idx)).any(1)))
        choices[method] = picks
        masks_out.append(stack(routed))
        grid.append(stack(changed))
        ed.append(stack(delta))
        choice_diff.append(stack(id_diff))
        answer_diff.append(stack(grid_diff))

    # No extra nominees during deployment. Repeat the first answer only as a
    # storage placeholder in the unused tails of the rectangular evidence file.
    banks = [late, fixed["wide"], fixed["narrow"]]
    for r, tail in zip(rows, compact, strict=True):
        e = start.e[:, :1].expand(-1, 16).index_copy(0, r, tail.e[:, 8:])
        y = start.y[:, :1].expand(-1, 16, -1).index_copy(0, r, tail.y[:, 8:])
        banks.append(Bank(e, y))
    energies = torch.cat([b.e for b in banks], 1)
    finite.append(torch.isfinite(energies).all())
    if not bool(torch.stack(finite).all()):
        raise ValueError("nonfinite solver or reader scores")
    mismatch = lambda x, y: (x != y).any(2).sum(1)
    width = [mismatch(fixed["wide"].y[:, :8], start.y),
             mismatch(fixed["narrow"].y, middle.y[:, [0, 1, 2, 3, 8, 9, 10, 11]])]
    return dict(grids=torch.cat([b.y for b in banks], 1), e=energies,
                choice=stack([stack(choices[name]) for name in METHODS]).byte(),
                early_score=stack(early_values), min_energy=start.e.amin(1),
                route=stack(masks_out), score_delta=stack(sd), score_choice_changed=stack(cd),
                score_route_changed=stack(rd), compact_grid_delta=stack(grid).byte(),
                compact_energy_delta=stack(ed), compact_choice_delta=stack(choice_diff),
                compact_answer_delta=stack(answer_diff), width_grid_delta=stack(width).byte())


def columns(method, reader):
    """Method-local choice index to storage column. Tail placeholders repeat column 0."""
    if not 0 <= reader < 4:
        raise ValueError("unexpected reader position")
    if method in ROUTES:
        begin = 48 + 16 * (reader if method == "reader" else 4)
        return [*range(8), *range(begin, begin + 16)]
    start, size = {"short": (0, 8), "depth": (0, 16), "full": (0, 24),
                   "wide": (24, 16), "narrow": (40, 8)}[method]
    return list(range(start, start + size))


def summarize(outcomes, choices, masks):
    """Offline only. No access to outcome flags while generating the decision file."""
    import numpy as np
    n = len(choices)
    if choices.shape != (n, len(METHODS), 4) or masks.shape != (n, 2, 4):
        raise ValueError("wrong choice or route shape")
    result = {}
    for key in ("strict", "shortest", "exact"):
        y = outcomes[key]
        if y.shape != (n, 128) or y.dtype != np.bool_:
            raise ValueError("wrong outcome shape")
        hit, available = (np.empty_like(choices, dtype=np.bool_) for _ in range(2))
        for i, method in enumerate(METHODS):
            for j in range(4):
                ids = choices[:, i, j]
                cols = columns(method, j)
                if ids.max() >= len(cols):
                    raise ValueError("choice outside bank")
                hit[:, i, j] = y[np.arange(n), np.asarray(cols)[ids]]
                available[:, i, j] = y[:, cols].any(1)
                if method in ROUTES:
                    halted = ~masks[:, ROUTES.index(method), j]
                    if (np.any(ids[halted] != choices[halted, 0, j])
                            or np.any(available[halted, i, j] != available[halted, 0, j])):
                        raise ValueError("unavailable continuation")
        result["bank_" + key] = y
        result[key] = hit
        result["available" if key == "strict" else "available_" + key] = available
    return result
