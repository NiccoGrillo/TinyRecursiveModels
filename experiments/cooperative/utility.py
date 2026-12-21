"""One-worker action routing. Axes are [recipient, action, feature].
Action zero is off, one is private, and later actions are exchangeable.
"""
import torch
from torch import nn


class UtilityRouter(nn.Module):
    """Estimate changes in returned success and availability relative to private."""

    def __init__(self, recipient_dim, bank_dim, width=64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(recipient_dim + bank_dim + 2, width),
                                   nn.SiLU(), nn.Linear(width, 2))

    def forward(self, recipient, banks):
        """Inputs are observable recipient and candidate summaries only."""
        if banks.ndim != 3 or recipient.ndim != 2 or banks.size(0) != recipient.size(0):
            raise ValueError("expected aligned recipient and bank batches")
        if banks.size(1) < 2:
            raise ValueError("off and private actions are required")
        batch, actions, _ = banks.shape
        roles = banks.new_zeros(batch, actions, 2)
        roles[:, 0, 0] = 1
        roles[:, 1, 1] = 1
        own = recipient[:, None].expand(-1, actions, -1)
        scores = self.score(torch.cat((own, banks, roles), dim=-1))
        return scores - scores[:, 1:2]


def choose(predicted, peer_order=None):
    """Use returned success. Optional row permutations reassign only peer scores."""
    if predicted.ndim != 3 or predicted.size(-1) != 2 or predicted.size(1) < 2:
        raise ValueError("expected [batch, actions, two utility heads]")
    scores = predicted[..., 0]
    if peer_order is not None:
        peers = scores[:, 2:]
        expected = torch.arange(peers.size(1), device=peers.device).expand_as(peers)
        if peer_order.shape != peers.shape or not torch.equal(peer_order.sort().values, expected):
            raise ValueError("expected one permutation of peer offsets per row")
        scores = torch.cat((scores[:, :2], peers.gather(1, peer_order)), dim=1)
    return scores.argmax(dim=1)  # First maximum favors the off action.


@torch.no_grad()
def training_targets(returned, available):
    """Privileged paired panel outcomes [batch, draw, action], fixed other workers.

    The caller recomputes duplicate suppression and reader choice per replacement.
    All actions on a draw must use the same initial state and continuation noise.
    """
    if (returned.dtype != torch.bool or available.dtype != torch.bool
            or returned.shape != available.shape or returned.ndim != 3
            or returned.size(1) == 0 or returned.size(2) < 2):
        raise ValueError("expected aligned boolean [batch, draws, actions] outcomes")
    if (returned & ~available).any():
        raise ValueError("a returned success must be available")
    outcomes = torch.stack((returned, available), dim=-1).float()
    paired = outcomes - outcomes[:, :, 1:2]
    return paired.mean(1), paired.ne(0).sum(1)
