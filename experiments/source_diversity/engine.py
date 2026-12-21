"""Physical four-plus-four EBR at the first read, with no labels or grading."""

import torch

if __package__:
    from ..live_budget import adaptive
else:
    import adaptive


BATCH = adaptive.BATCH
METHODS = ("mixed", "two", "split", "joint")


def _partition(t, groups):
    """Split A0 A1 A2 A3 [B0 B1 B2 B3] before observe interleaves A and B."""
    grouped = t.unflatten(0, (groups, 4, BATCH))
    return tuple(part.flatten(0, 2) for part in grouped.chunk(2, dim=1))


def _split(ops, anchor, right, x, draw):
    """Compute one common left half and only the requested right halves."""
    # The checkpoints share the same iid initialization law. Draw all eight
    # once. Only the puzzle embeddings depend on the checkpoint here.
    state = adaptive.begin(ops, anchor, x, draw)
    first, last = _partition(state.z, 2)
    models = (anchor, *right)
    z = [first] + [last] * len(right)
    inputs = [state.x[:4*BATCH] if model is anchor else
              model.input_embeddings(x).repeat(4, 1, 1) for model in models]
    adaptive.reset(x.device, draw + 1)

    def advance(states, groups):
        template = state.z[:groups*4*BATCH]
        eps = _partition(adaptive.noise(state, template, groups, None), groups)
        return [ops.step(model, w, emb[:len(w)], eps[int(i > 0)])
                for i, (model, w, emb) in enumerate(zip(models, states, inputs, strict=True))]

    for _ in range(30):
        z = advance(z, 2)
    a, b = zip(*(w.chunk(2) for w in z), strict=True)
    for _ in range(12):
        a = advance(a, 1)
        b = advance(b, 1)
    return [adaptive.observe(ops, m, adaptive.State(emb, torch.cat((u, v)), 4, draw))
            for m, emb, u, v in zip(models, inputs, a, b, strict=True)]


def _rank(left, right):
    """Keep lowest-energy duplicates within each side. Raw scores stay intact."""
    score = torch.cat((left.score, right.score), 1)
    keep = torch.cat((left.keep, right.keep), 1)
    return score, score.masked_fill(~keep, -torch.inf).argmax(1)


@torch.no_grad()
def collect(ops, bases, readers, x, draw):
    """Return layout x arm x [reader x] lane arrays in METHODS order."""
    if len(readers) != 4:
        raise ValueError("use the four private readers")
    anchor, release, other = bases
    left, *rights = _split(ops, anchor, (release, other, anchor), x, draw)
    joint = adaptive.prefix(ops, anchor, x, draw)[1]
    banks = [left.append(piece) for piece in rights] + [joint]
    scores, choices = [], []
    for model in readers:
        first = adaptive.read(model, x, left, 4, 42)
        ranks = [_rank(first, adaptive.read(model, x, piece, 4, 42)) for piece in rights]
        full = adaptive.read(model, x, joint, 8, 42)
        ranks.append((full.score, full.choose()))
        scores.append(torch.stack([s for s, _ in ranks], 1))
        choices.append(torch.stack([c for _, c in ranks], 1))
    return dict(grids=torch.stack([bank.y for bank in banks], 1),
                energy=torch.stack([bank.e for bank in banks], 1),
                scores=torch.stack(scores, 2), choices=torch.stack(choices, 2).byte())


@torch.no_grad()
def deploy(ops, bases, reader, x, draw, arm):
    """One timed policy, one private reader, no unused alternatives."""
    anchor, release, other = bases
    if arm == 3:
        return adaptive.deploy(ops, anchor, reader, x, draw, "short")
    if arm not in (0, 1, 2):
        raise ValueError("unknown deployment")
    second = (release, other, anchor)[arm]
    left, right = _split(ops, anchor, (second,), x, draw)
    _, chosen = _rank(adaptive.read(reader, x, left, 4, 42),
                      adaptive.read(reader, x, right, 4, 42))
    return adaptive.answer(left.append(right), chosen)


class _Trace:
    """Hold references to the actual operands during one untimed audit batch."""
    def __init__(self, ops):
        self.ops = ops
        self.energy = ops.energy
        self.runs = []

    def fresh(self, base, x):
        self.runs.append(([], []))
        return self.ops.fresh(base, x)

    def step(self, base, z, emb, eps):
        starts, noise = self.runs[-1]
        if len(noise) < (4 if len(self.runs) == 1 else 1):
            starts.append(z)
        noise.append(eps)
        return self.ops.step(base, z, emb, eps)


def _check_draws(ops, bases, x, draw, runs):
    """Match every operand to explicit canonical indices, independently of _partition."""
    (starts, pieces), ([initial], joint) = runs
    if len(starts) != 4 or len(pieces) != 4*54 or len(joint) != 54:
        raise ValueError("unexpected number of solver calls")
    lanes = [[0, 1, 4, 5], [2, 3, 6, 7]]
    checks = []

    def verify(full, parts, indices):
        blocks = full.split(BATCH)
        if len(blocks) != 2 * len(indices[0]):
            raise ValueError("unexpected draw width")
        for idx, ids in enumerate(indices):
            expected = torch.cat([blocks[i] for i in ids])
            for w in (parts[:1] if idx == 0 else parts[1:]):
                checks.append((w == expected).all())

    for base in bases:
        checks.append((adaptive.begin(ops, base, x, draw).z == initial).all())
    verify(initial, starts, lanes)
    for i, eps in enumerate(joint):
        verify(eps, pieces[4*i:4*i+4], lanes if i < 30 else [[0, 1], [2, 3]])
    if not bool(torch.stack(checks).all()):
        raise ValueError("initial states or noise differ from the canonical lane assignment")
    return lanes


@torch.no_grad()
def preflight(ops, bases, readers, x, draw):
    """Require exact standalone parity. Split-versus-joint drift is descriptive."""
    trace = _Trace(ops)
    batch = collect(trace, bases, readers, x, draw)
    lanes = _check_draws(ops, bases, x, draw, trace.runs)
    del trace
    grids, energy = batch["grids"], batch["energy"]
    scores, choices = batch["scores"], batch["choices"].long()
    if not (torch.isfinite(scores).all() and torch.isfinite(energy).all()):
        raise ValueError("nonfinite reader or solver")
    prior = adaptive.prefix(ops, bases[0], x, draw)[1]
    if not (torch.equal(prior.y, grids[:, 3]) and torch.equal(prior.e, energy[:, 3])):
        raise ValueError("joint bank differs from original")
    answer = grids.gather(2, choices[..., None].expand(-1, -1, -1, grids.shape[-1]))
    for j, reader in enumerate(readers):
        old = adaptive.read(reader, x, prior, 8, 42)
        if not (torch.equal(old.score, scores[:, 3, j]) and torch.equal(old.choose(), choices[:, 3, j])):
            raise ValueError("joint ranking differs from original")
        for arm in range(4):
            single = deploy(ops, bases, reader, x, draw, arm)
            if not torch.equal(answer[:, arm, j], single):
                raise ValueError(f"standalone mismatch arm {arm}, reader {j}")

    def delta(value):
        return float((value[:, 2] - value[:, 3]).abs().max())

    return dict(draw=int(draw), canonical=True, noise_calls=54, initial_lanes=lanes,
                standalone=16, joint=True,
                changed_grids=int((grids[:, 2] != grids[:, 3]).any(-1).sum()),
                changed_choices=int((choices[:, 2] != choices[:, 3]).sum()),
                changed_answers=int((answer[:, 2] != answer[:, 3]).any(-1).sum()),
                max_energy_delta=delta(energy), max_score_delta=delta(scores))
