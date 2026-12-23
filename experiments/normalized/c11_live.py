"""C11 live Maze-Hard sampling and independent replay checks. No target access.

Each timed policy generates all eight trajectories, then runs the frozen reader.
The swap and half diagnostics use extra draws or stored trajectories off the clock.
"""
import hashlib
import math

import numpy as np
import torch

if __package__:
    from . import c10_live, c11_model, mix_eval as mix, mix_roll
else:
    import c10_live, c11_model, mix_eval as mix, mix_roll


ARMS = ("solo", "solo_team", "peer", "peer_team")
NATIVE = ("original", "next", "previous")
NAMES = (*NATIVE, *ARMS, "swap", "repeat", "half", "uniform")
LIVE = tuple(k for k in NAMES if k not in ("swap", "half"))
READERS, FIELDS = c10_live.READERS, c10_live.FIELDS
BATCH, SEEDS = mix.BATCH, mix.SEEDS
require, Bank = mix.require, mix.a.Bank


def draw(seed, repeat, batch):
    require(type(seed) is int and seed in SEEDS and type(repeat) is int and repeat in range(3)
            and type(batch) is int and batch >= 0, "invalid C11 stream")
    return mix.draw(seed, batch) + repeat*100000000


def _pack(delta):
    """[maze, slot, cell, feature] -> packed slots 0,2,1,3 with mazes innermost."""
    return delta.unflatten(1, (2, 2)).permute(2, 1, 0, 3, 4).flatten(0, 2)


def _unpack(x):
    return x.unflatten(0, (2, 2, BATCH)).permute(2, 1, 0, 3, 4).flatten(1, 2)


@torch.no_grad()
def run(ops, base, tokens, stream, delta):
    """Match the native second group. Apply the field at 1–39 and use native X at 40–42."""
    state = mix_roll.begin(ops, base, tokens, stream, 1)
    x, z = state.x, state.z
    require(delta.shape == (BATCH, 4, *x.shape[1:]) and delta.device == x.device
            and delta.dtype == torch.float32, "invalid C11 field")
    guided = c11_model.adjust(x, _pack(delta))
    require(guided.shape == x.shape and guided.dtype == x.dtype and guided.device == x.device,
            "invalid adjusted embedding")
    mix.a.reset(z.device, stream+1)
    for _ in range(30):
        z = ops.step(base, z, guided, mix_roll.noise(z, 2, 1))
    left, right = z.chunk(2)
    a, b = guided.chunk(2)
    for t in range(31, 43):
        if t == 40:
            a, b = x.chunk(2)
        el, er = mix_roll.noise(left, 1, 1), mix_roll.noise(right, 1, 1)
        left = ops.step(base, left, a, el)
        right = ops.step(base, right, b, er)
    final = mix.a.State(x, torch.cat((left, right)), 4, stream)
    return mix.a.observe(ops, base, final), (delta, guided, x)


def _live(ops, originals, models, basis, reader, x, seed, stream, name):
    """Basis is frozen model state. Count generator, modified solver and local selection."""
    base = originals[seed]
    partners = dict(zip(NATIVE, (seed, *mix.partners(seed)), strict=True))
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    start = mix._sync(x)
    left = mix_roll.prefix(ops, base, x, stream, 0)[1]
    between = mix._sync(x)
    if name in partners:
        right = mix_roll.prefix(ops, originals[partners[name]], x, stream, 1)[1]
        field = None
    else:
        gen = models[name if name in ARMS else "peer_team"]
        delta = c11_model.field(gen, x, left.y, basis,
                                repeat=name == "repeat", uniform=name == "uniform")
        right, field = run(ops, base, x, stream, delta)
    bank = left.append(right)
    after = mix._sync(x)
    d, i, _ = mix._read(reader, x, bank, False)
    end = mix._sync(x)
    peak = torch.cuda.max_memory_allocated() if x.is_cuda else 0
    seconds = dict(total=end-start, generation=after-start, reader=end-after,
                   first=between-start, second=after-between)
    return (c10_live.record(reader, x, bank, d, i), field,
            dict(seconds=seconds, peak=peak, extra=peak-before if x.is_cuda else 0))


def _read(reader, x, bank):
    d, i, _ = mix._read(reader, x, bank, False)
    return c10_live.record(reader, x, bank, d, i)


def _half(rows):
    def take(k):
        return torch.cat((rows["original"][k][:, :6], rows["peer_team"][k][:, 6:]), dim=1)
    return Bank(take("energy"), take("grids"))


def _field_stats(field, n):
    """Record actual embedding displacement after the cast and exclude padded mazes."""
    delta, guided, x = field
    applied = _unpack(guided.float() - x.float())[:n]
    centered = applied - applied.mean(1, keepdim=True)
    stats = torch.stack((delta[:n].square().mean(), applied.square().mean(),
                         centered.square().mean(), (applied == 0).all(-1).float().mean()))
    return stats, applied


def _field_summary(history, n):
    v = torch.stack(history).sum(0).cpu().tolist()
    require(all(math.isfinite(x) and x >= 0 for x in v), "nonfinite C11 field")
    return dict(rms=math.sqrt(v[0]/n), applied_rms=math.sqrt(v[1]/n),
                between_slots_rms=math.sqrt(v[2]/n), zero_cell_fraction=v[3]/n)


def _sha(data):
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def _swap_summary(data, repeat, changes):
    """Each donor is regenerated with the next draw, keeping recipient noise fixed."""
    protected = data["grids"][:, 0, :4]
    donor = data["swap_donors"]
    donor_diff = (protected != donor).any(-1)
    pair = [data["grids"][:, NAMES.index(k), 4:] for k in ("peer_team", "swap")]
    grid_diff = (pair[0] != pair[1]).any(-1)
    sq, slots, rows = torch.stack(changes).sum(0).cpu().tolist()
    require(math.isfinite(sq) and sq >= 0, "nonfinite C11 swap")
    return dict(donor_repeat=(repeat+1)%3, protected_sha256=_sha(protected),
                swap_donors_sha256=_sha(donor), layouts=len(protected),
                donor_slots_changed=int(donor_diff.sum()), donor_rows_changed=int(donor_diff.any(1).sum()),
                field_slots_changed=int(slots), field_rows_changed=int(rows),
                applied_difference_rms=math.sqrt(sq/len(protected)),
                grid_slots_changed=int(grid_diff.sum()), grid_rows_changed=int(grid_diff.any(1).sum()))


def verify_swaps(timings):
    """Verify the complete cycle of donor provenance for one solver before grading."""
    require(len(timings) == 3, "expected all three C11 draws")
    for r, entry in enumerate(timings):
        nxt = timings[(r+1)%3]
        swap = entry["swap"]
        require(entry["repeat"] == r and entry["seed"] in SEEDS and entry["seed"] == nxt["seed"]
                and swap["donor_repeat"] == (r+1)%3 and swap["layouts"] == nxt["swap"]["layouts"]
                and swap["swap_donors_sha256"] == nxt["swap"]["protected_sha256"],
                "C11 swap donor provenance mismatch")


@torch.no_grad()
def deploy(ops, originals, models, reader, tokens, seed, repeat, progress=None):
    require(set(originals) == set(SEEDS) and set(models) == set(ARMS)
            and all(not getattr(m, "training", False) for m in (*originals.values(), *models.values()))
            and reader.arm == "private" and not reader.training and not torch.is_inference_mode_enabled()
            and tokens.ndim == 2 and len(tokens) > 0 and tokens.shape[1] > 0
            and tokens.dtype in (torch.int64, torch.int32, torch.uint8), "invalid C11 deployment")
    first = draw(seed, repeat, 0)
    base = originals[seed]
    probe = c10_live.pad(tokens[:BATCH])
    start = mix._sync(tokens)
    basis = c11_model.basis(base)
    mix_roll.probe(ops, base, list(originals.values()), probe, first)
    warm = {k: _live(ops, originals, models, basis, reader, probe, seed, first, k)[0] for k in LIVE}
    off = torch.zeros_like(base.input_embeddings(probe), dtype=torch.float32)
    zero, (_, adjusted, x0) = run(ops, base, probe, first, off[:, None].expand(-1, 4, -1, -1))
    require(torch.equal(adjusted, x0) and torch.equal(zero.y, warm["original"]["grids"][:, 4:])
            and torch.equal(zero.e, warm["original"]["energy"][:, 4:]), "C11 zero-field parity")
    warmup = mix._sync(tokens)-start
    del zero, adjusted, x0, off
    blocks = {k: [] for k in LIVE}
    fields = {k: [] for k in (*ARMS, "repeat", "uniform", "swap")}
    records, changes = [], []
    for b, batch in enumerate(tokens.split(BATCH)):
        x, n, stream = c10_live.pad(batch), len(batch), draw(seed, repeat, b)
        offset = (b+repeat)%len(LIVE)
        rows = {}
        for k in LIVE[offset:] + LIVE[:offset]:
            row, info, cost = _live(ops, originals, models, basis, reader, x, seed, stream, k)
            if b == 0:
                require(all(torch.equal(row[f], warm[k][f]) for f in FIELDS), "warm replay changed "+k)
            rows[k] = row
            blocks[k].append(cost)
            if info is not None:
                moments, applied = _field_stats(info, n)
                fields[k].append(n*moments)
                if k == "peer_team":
                    actual = applied
                del applied, info
        if b == 0:
            del warm

        # Extra source draw is outside all live timing. Save it for an independent
        # comparison against the protected grids actually recorded on that draw.
        donor = mix_roll.prefix(ops, base, x, draw(seed, (repeat+1)%3, b), 0)[1].y
        delta = c11_model.field(models["peer_team"], x, donor, basis)
        right, info = run(ops, base, x, stream, delta)
        left = Bank(rows["original"]["energy"][:, :4], rows["original"]["grids"][:, :4])
        rows["swap"] = _read(reader, x, left.append(right))
        rows["half"] = _read(reader, x, _half(rows))
        moments, other = _field_stats(info, n)
        fields["swap"].append(n*moments)
        changed = (other != actual).flatten(2).any(2)
        changes.append(torch.stack((n*(other-actual).square().mean(), changed.sum(), changed.any(1).sum())))
        del other, actual, info, delta
        record = {f: torch.stack([rows[k][f][:n] for k in NAMES], 1).cpu().numpy() for f in FIELDS}
        record["swap_donors"] = donor[:n].cpu().numpy()
        records.append(record)
        if progress is not None:
            progress(b+1)
        if b == 0 or (b+1)%16 == 0:
            print("C11", seed, "draw", repeat, "batches", b+1, flush=True)
    data = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    data.update(policies=np.asarray(NAMES), readers=np.asarray(READERS),
                draws=np.array([draw(seed, repeat, b) for b in range(len(records))], dtype=np.int64))
    timing = dict(seed=seed, donors=list(mix.partners(seed)), repeat=repeat, batch=BATCH,
                  padded=(-len(tokens))%BATCH, logical_depth=42, serial_depth=84, per_policy_steps=336,
                  executed_per_live_policy=len(records)*BATCH*336, warmup_seconds=warmup,
                  live={k: mix.summarize_times(v, len(tokens)) for k, v in blocks.items()},
                  fields={k: _field_summary(v, len(tokens)) for k, v in fields.items()},
                  swap=_swap_summary(data, repeat, changes),
                  probes=dict(canonical=True, zero_field=True, warm=True))
    return data, timing


def validate(data, seed, repeat, n, length):
    """Replay both duplicate masks, four selectors and recombined controls on CPU."""
    require(set(data) == {*FIELDS, "draws", "policies", "readers", "swap_donors"}
            and all(isinstance(v, np.ndarray) and not np.ma.isMaskedArray(v) for v in data.values())
            and n > 0 and length > 0, "unexpected C11 data")
    g, e, scores, keep, choice, flat, flat_keep = (data[k] for k in FIELDS)
    donor = data["swap_donors"]
    require(data["policies"].tolist() == list(NAMES) and data["readers"].tolist() == list(READERS)
            and data["draws"].dtype == np.int64 and data["draws"].tolist() == [
                draw(seed, repeat, b) for b in range((n+BATCH-1)//BATCH)]
            and g.shape == (n, len(NAMES), 8, length) and g.dtype == np.uint8 and g.max() <= 5
            and donor.shape == (n, 4, length) and donor.dtype == np.uint8 and donor.max() <= 5
            and e.shape == scores.shape == flat.shape == keep.shape == flat_keep.shape == g.shape[:-1]
            and keep.dtype == flat_keep.dtype == np.bool_ and e.dtype == scores.dtype == flat.dtype == np.float32
            and all(np.isfinite(v).all() for v in (e, scores, flat)) and choice.dtype == np.uint8
            and choice.shape == (n, len(NAMES), len(READERS)), "bad C11 arrays")
    unchanged = (g[:, 0, :4] == donor).all((1, 2))
    for v in (g, e):
        require((v[:, :, :4] == v[:, :1, :4]).all(), "first four changed")
        half, team = v[:, NAMES.index("half")], v[:, NAMES.index("peer_team")]
        require(np.array_equal(half[:, :6], v[:, 0, :6])
                and np.array_equal(half[:, 6:], team[:, 6:]), "invalid half panel")
        require(np.array_equal(team[unchanged], v[unchanged, NAMES.index("swap")]),
                "identical evidence changed swap")
    votes = np.empty(g.shape[:-1], dtype=np.uint8)
    for i in range(8):
        same = (g == g[:, :, i:i+1]).all(-1)
        votes[:, :, i] = same.sum(-1)
        first = np.where(same, e, np.inf).argmin(-1)
        require(np.array_equal(keep[:, :, i], first == i) and
                np.array_equal(flat_keep[:, :, i], same.argmax(-1) == i), "duplicate mismatch")
    allowed = keep & (votes == votes.max(-1, keepdims=True))
    expected = np.stack((np.where(keep, scores, -np.inf).argmax(-1),
                         np.where(allowed, e, np.inf).argmin(-1),
                         np.where(keep, e, np.inf).argmin(-1),
                         np.where(flat_keep, flat, -np.inf).argmax(-1)), axis=-1)
    require(np.array_equal(choice, expected), "reader choices do not replay")
