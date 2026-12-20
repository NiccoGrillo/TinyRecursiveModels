"""Frozen-reader search over single-site revisions.

All inputs end at the first read clock. There is no solver step, answer key,
task rule, fitted threshold, or use of the later four starts for proposing an
edit. The intact eight enter only the final ranking. The same candidate budget
applies to each parent, including rows with no disagreement.
"""
from typing import NamedTuple

import torch

BUDGET = 16
ARMS = ("private", "paired", "all_peers")


class Search(NamedTuple):
    """Exposes the complete bounded search for a separate offline audit.

    Each of the four fields starts with [batch, parent in cycle order]. The
    first three include a budget axis. Ineligible slots repeat the parent and
    are never counted as edits. An empty list returns its unchanged parent.
    """
    candidates: torch.Tensor
    scores: torch.Tensor
    eligible: torch.Tensor
    choice: torch.Tensor

    def drafts(self):
        take = self.choice[:, :, None, None].expand(-1, -1, 1, self.candidates.shape[-1])
        return self.candidates.gather(2, take).squeeze(2)


@torch.no_grad()
def substitutions(grid, p, order, arm, budget=BUDGET):
    """One alternate per site, sorted by its strongest own probability.

    grid [B,4,L] and p [B,4,L,3,V] are the same four starts. Each order row
    permutes them. Paired uses exactly the next parent in this cycle. All_peers
    can copy any other parent's endpoint symbol. Private sees only the current
    parent's history. Ties use lower symbol ID, then earlier site index.
    """
    if arm not in ARMS or grid.ndim != 3 or p.ndim != 5:
        raise ValueError("unknown rival or panel rank")
    b, k, length = grid.shape
    vocab = p.shape[-1]
    if (k != 4 or p.shape != (b, k, length, 3, vocab) or vocab < 2
            or order.shape != (b, k) or order.dtype not in (torch.int64, torch.int32, torch.uint8)
            or not p.is_floating_point() or grid.dtype != torch.uint8
            or not isinstance(budget, int) or not 1 <= budget <= length):
        raise ValueError("expected first four starts, three aligned clocks and a positive site budget")
    # Static shapes only. The caller supplies the same validated cycle as for
    # the learned mechanism. No per-batch device synchronisation for mask sizes.
    index = order.long()[:, :, None].expand(-1, -1, length)
    parent = grid.gather(1, index)
    history = p.amax(3).gather(1, index[..., None].expand(-1, -1, -1, vocab))
    if arm == "paired":
        alt = parent.roll(-1, dims=1)
        priority = history.gather(3, alt.long()[..., None]).squeeze(3)
        priority.masked_fill_(alt == parent, -torch.inf)
    else:
        if arm == "all_peers":
            supplied = (parent[..., None] == torch.arange(vocab, device=grid.device)).any(1)
            history.masked_fill_(~supplied[:, None], -torch.inf)
        history.scatter_(3, parent.long()[..., None], -torch.inf)
        priority, alt = history.max(3)
        alt = alt.byte()

    site = torch.argsort(priority, dim=2, descending=True, stable=True)[:, :, :budget]
    eligible = torch.isfinite(priority.gather(2, site))
    replacement = torch.where(eligible, alt.gather(2, site), parent.gather(2, site))
    candidates = parent[:, :, None].expand(-1, -1, budget, -1).scatter(
        3, site[..., None], replacement[..., None])
    return candidates, eligible


def _read(reader, x, grids):
    if (reader.kind != "no_energy" or reader.training or x.shape != grids.shape[::2]
            or x.dtype != torch.long or len(reader.symbols) < 2):
        raise ValueError("expected a frozen no_energy reader and aligned inputs")
    zeros = grids.new_zeros(grids.shape[:2], dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return reader(x, grids, zeros, clocks=1)


@torch.no_grad()
def search(reader, x, grid, p, order, arm, budget=BUDGET):
    """Score at most budget genuine changes per parent with the frozen reader.

    Evaluate the full rectangle, including padding. This avoids data-dependent
    execution and charges every rival equally for proposal evaluation.
    """
    if len(reader.symbols) != p.shape[-1]:
        raise ValueError("reader and trajectory vocabularies differ")
    candidates, eligible = substitutions(grid, p, order, arm, budget)
    b, k, _, length = candidates.shape
    if x.shape != (b, length):
        raise ValueError("questions and trajectories do not align")
    flat = candidates.flatten(0, 1)
    raw = _read(reader, x.repeat_interleave(k, dim=0), flat).score.reshape(b, k, budget)
    # All genuine proposals for one parent change distinct sites. Empty lists
    # pick the first padding slot. The original eight compete separately below.
    choice = raw.masked_fill(~eligible, -torch.inf).argmax(2)
    return Search(candidates, raw, eligible, choice)


@torch.no_grad()
def drafts(reader, x, grid, p, order, arm, budget=BUDGET):
    """Four reader-ranked drafts, in the same cyclic order as the learned arm."""
    return search(reader, x, grid, p, order, arm, budget).drafts()


@torch.no_grad()
def deploy(reader, x, ordinary, p, order, arm, budget=BUDGET):
    """Standalone post-solver timing endpoint. Returns index, 12 grids and scores.

    The caller times the ordinary solver and its three probability reads as well.
    Reread the assembled panel at the same shape as the learned alternatives.
    The usual earliest-copy convention protects originals on duplicate ties.
    """
    if ordinary.ndim != 3 or ordinary.shape[1] != 8:
        raise ValueError("retain eight complete ordinary starts")
    edits = drafts(reader, x, ordinary[:, :4], p, order, arm, budget)
    panel = torch.cat((ordinary, edits), 1)
    ranking = _read(reader, x, panel)
    return ranking.choose(), panel, ranking.score
