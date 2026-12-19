"""Two funded retry slots on an unmodified TRM stream. No answer inputs."""
import numpy as np
import torch

from experiments.adaptive_depth.live import take, put
from experiments.consequence_reader.policy import guesses
from experiments.consequence_reader.train import SEEDS
from experiments.live_pairing.choice import ordinary
from experiments.live_pairing.execute import dispatch, allocate, WIDTH
from experiments.parked_trial.policy import SLOT, END, pad
from experiments.parked_trial.prefix import prefix

TYPES = ("normal", "saved", "delayed", "repeat")
NAMES = tuple(f"{k}-{s}" for k in TYPES for s in SEEDS)
SLOT74, END74 = SLOT + 2, END + 8


def solve(model, x, nets, readers, names, wave, balanced=False, verify=False):
    """Run one wave. verify=True adds separate, untimed direct-copy parity calls."""
    assert len(set(names)) == len(names) > 0 and set(names) <= set(NAMES)
    modes, seeds = zip(*(name.split("-") for name in names), strict=True)
    q = prefix(model, x, nets, serial=True, balanced=balanced)
    perm, inv = q["perm"], q["inverse"]
    obs, idx, ids = q["obs"], q["at"], q["ids"]
    b, s, p, c = (q[k] for k in ("b", "s", "p", "c"))
    early = ["paired-" + seed for seed in seeds]
    needed = tuple(dict.fromkeys((*early, "frozen")))
    proposals, _ = guesses(obs, nets, readers, needed, None)
    trial = torch.stack([proposals[needed.index(k)] for k in early])
    frozen = proposals[needed.index("frozen")]
    w, n = len(names), len(x)
    best = q["best"][None].expand(w, -1).clone()
    grid = q["grid"][None].expand(w, -1, -1).clone()
    work = np.broadcast_to(q["work"], (w, n)).copy()
    remain = np.broadcast_to(q["remaining"], (w, n//WIDTH)).copy()
    calls = q["calls"]
    snapshots, direct, visits, visits74 = {}, {}, {}, {}
    checked = dict(saved=0, delayed=0, padded_steps=0)

    def save(rows, eligible, conf, answer):
        use = eligible & (conf > best[:, rows])
        best[:, rows] = torch.where(use, conf, best[:, rows])
        grid[:, rows] = torch.where(use[:, :, None], answer, grid[:, rows])

    def snapshot(mode, rows, edits):
        # Advanced indexing copies the two carries before the live stream advances.
        snapshots[mode] = (rows, {k: v[rows] for k, v in b.items()}, take(s, rows), edits)
        if verify:
            _, _, value, answer, k = dispatch(model, b, s, rows.repeat_interleave(2),
                                              edits.reshape(-1, 81))
            direct[mode] = value.reshape(-1, 2), answer.reshape(-1, 2, 81)
            checked["padded_steps"] += k * WIDTH

    if "saved" in modes:
        snapshot("saved", idx, frozen)
    rows = idx.repeat_interleave(2).repeat(w)
    _, _, val, cand, k = dispatch(model, b, s, rows, trial.reshape(-1, 81))
    calls += k
    cand = cand.reshape(w, len(ids), 2, 81)
    val = val.reshape(w, len(ids), 2)
    for i in range(2):
        save(idx, True, val[:, :, i], cand[:, :, i])
    post = grid[:, idx]
    active = np.zeros_like(work, dtype=bool)
    active[:, ids] = best[:, idx].cpu().numpy() < .98

    def attempt(i, mode, u, records):
        nonlocal calls
        r = torch.as_tensor(u, device=p.device)
        loc = torch.searchsorted(idx, r)
        assert torch.equal(idx[loc], r)
        if mode in ("saved", "delayed"):
            index, inputs, state, edits = snapshots[mode]
            source = torch.searchsorted(index, r)
            assert torch.equal(index[source], r)
            edit = edits[source]
        else:
            inputs, state, source = b, s, r
            edit = ordinary(b["inputs"][r], p[r], None)[0] if mode == "normal" else frozen[loc]
        _, _, value, answer, k = dispatch(model, inputs, state, source.repeat_interleave(2),
                                         edit.reshape(-1, 81))
        calls += k
        value, answer = value.reshape(-1, 2), answer.reshape(-1, 2, 81)
        if verify and mode in direct:
            expected, grids = direct[mode]
            assert torch.equal(value, expected[source]) and torch.equal(answer, grids[source])
            checked[mode] += len(u)
        before = grid[i, r]
        for j in range(2):
            better = value[:, j] > best[i, r]
            grid[i, r] = torch.where(better[:, None], answer[:, j], grid[i, r])
            best[i, r] = torch.where(better, value[:, j], best[i, r])
        records[names[i]] = dict(ids=u, before=before, edit=edit, early=trial[i, loc],
                                 answer=answer, strength=value, after=grid[i, r],
                                 retired=best[i, r] >= .98)

    for purchase in range(3, 30):
        funded = allocate(active[:, perm], c.cpu().numpy()[perm], remain, 4)[:, inv]
        use = np.flatnonzero(funded.any(0))
        if not len(use):
            break
        rows = torch.as_tensor(use, device=p.device)
        eligible = torch.as_tensor(funded[:, use], device=p.device)
        if purchase in (SLOT, SLOT74):
            first = purchase == SLOT
            assert (work[funded] == (END if first else END74) - 4).all()
            if first and "delayed" in modes:
                # The unfunded rows cannot re-enter a later purchase.
                delayed = [i for i, mode in enumerate(modes) if mode == "delayed"]
                rows34 = torch.as_tensor(np.flatnonzero(funded[delayed].any(0)), device=p.device)
                if len(rows34):
                    snapshot("delayed", rows34, ordinary(b["inputs"][rows34], p[rows34], None)[0])
            for i, mode in enumerate(modes):
                u = np.flatnonzero(funded[i])
                if len(u):
                    attempt(i, "live" if first else mode, u, visits if first else visits74)
        elif purchase % 2:
            for _ in range(4):
                state, now, value, answer, k = dispatch(model, b, s, rows)
                calls += k
                put(s, rows, state)
                save(rows, eligible, value[None], answer[None])
            p[rows], c[rows] = now, value
        else:
            edits = ordinary(b["inputs"][rows], p[rows], None)[0]
            _, _, value, answer, k = dispatch(model, b, s, rows.repeat_interleave(2),
                                             edits.reshape(-1, 81))
            calls += k
            for i in range(2):
                save(rows, eligible, value[i::2][None], answer[i::2][None])
        work[funded] += 4
        active = funded & (best.cpu().numpy() < .98) & (work < 126)

    assert np.all(work[:, perm].reshape(w, -1, WIDTH).sum(2) + remain == 1024)
    assert work.max() <= 126
    assert np.array_equal(work >= 18, np.broadcast_to(q["work"] >= 18, work.shape))
    memory = sum(v.numel() * v.element_size() for _, _, old, _ in snapshots.values()
                 for v in (old.z_H, old.z_L))
    charges = dict(steps=calls*WIDTH, prior=q["reads"], padded_prior=q["padded_reads"],
                   correction=len(ids), padded_correction=pad(len(ids)),
                   saved_state_bytes=memory) if w == 1 else None
    return dict(ids=ids, perm=perm, first=q["first"], second=q["second"], obs=obs, prior=q["prior"],
                raw=q["raw"], trial=trial, val=val, cand=cand, post=post, visits=visits,
                visits74=visits74, grid=grid.cpu().numpy(), best=best, work=work,
                charges=charges, verified=checked if verify else None)
