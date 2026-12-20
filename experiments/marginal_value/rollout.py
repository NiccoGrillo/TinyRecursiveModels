"""All continuations happen after committing to each five-of-sixteen decision."""

import torch

if __package__:
    from ..live_budget.adaptive import (BATCH, EXTEND, allocate, answer, compact_tail,
                                        finish, prefix, read, deploy as baseline)
    from .priority import METHODS, ROUTES, early_features, forecasts
else:
    from adaptive import (BATCH, EXTEND, allocate, answer, compact_tail,
                          finish, prefix, read, deploy as baseline)
    from priority import METHODS, ROUTES, early_features, forecasts


def early(model, x, bank, parameters):
    d = read(model, x, bank, 8, 42)
    idx = d.choose()
    f = early_features(bank, d, idx)
    p, priority = forecasts(f, parameters)
    rows = torch.stack([allocate(-v) for v in priority.unbind(1)])
    return idx, f, p, priority, rows


def deploy(ops, base, reader, x, seed, params, method):
    """Single live inference. Native rivals bypass the feature/forecast overhead."""
    if method not in ("gain", "risk"):
        return baseline(ops, base, reader, x, seed, method)
    state, bank = prefix(ops, base, x, seed)
    idx, _, _, _, subsets = early(reader, x, bank, params)
    result = answer(bank, idx)
    rows = subsets[ROUTES.index(method)]
    late = compact_tail(ops, base, state, bank, rows)
    pick = read(reader, x.index_select(0, rows), late, 8, 168).choose()
    return result.index_copy_(0, rows, answer(late, pick))


def collect(ops, base, readers, x, seed, params):
    """Return one intact answer per policy and reader. Share only identical compact calls."""
    if len(readers) != len(params) or len(x) != BATCH:
        raise ValueError("wrong deployments or batch size")
    state, bank = prefix(ops, base, x, seed)
    entries = [early(m, x, bank, q) for m, q in zip(readers, params, strict=True)]
    idx, feats, probs, priority, subsets = (torch.stack(u, 1) for u in zip(*entries, strict=True))
    # subsets [route, reader, selected] are final before any future is executed.
    paths = subsets.cpu().tolist()
    masks = torch.zeros((BATCH, len(ROUTES), len(readers)), dtype=torch.bool, device=x.device)
    masks.scatter_(0, subsets.permute(2, 0, 1), True)
    panels = {}
    for i, method in enumerate(paths):
        for j, ids in enumerate(method):
            if tuple(ids) not in panels:
                panels[tuple(ids)] = compact_tail(ops, base, state, bank, subsets[i, j])

    full = finish(ops, base, state, bank)
    picks, grids = [], []
    for j, model in enumerate(readers):
        late_pick = read(model, x, full, 8, 168).choose()
        indices = [idx[:, j], late_pick]
        selected = [answer(bank, idx[:, j]), answer(full, late_pick)]
        for i in range(len(ROUTES)):
            rows = subsets[i, j]
            part = panels[tuple(paths[i][j])]
            chosen = read(model, x.index_select(0, rows), part, 8, 168).choose()
            indices.append(idx[:, j].index_copy(0, rows, chosen))
            selected.append(selected[0].index_copy(0, rows, answer(part, chosen)))
        picks.append(torch.stack(indices, 1).byte())
        grids.append(torch.stack(selected, 1))
    grids = torch.stack(grids, 2)
    if grids.shape[:3] != (BATCH, len(METHODS), len(readers)):
        raise ValueError("wrong deployment shape")
    drift = (grids[:, 2:] != grids[:, 1:2]).any(-1) & masks
    return dict(choice=torch.stack(picks, 2), grids=grids, route=masks,
                features=feats, probs=probs, priority=priority.permute(0, 2, 1),
                compact_drift=drift, distinct_calls=torch.full(
                    (BATCH,), len(panels), dtype=torch.uint8, device=x.device))
