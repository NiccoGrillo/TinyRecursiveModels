"""Use off-site response alignment to choose a set of answer tokens to revisit."""
import torch

from experiments.decision_stability.model import State
from .forecast import eligible, fields, potential_fields
from .trajectories import macro, prepare, probability


def split_positions(size):
    order = torch.randperm(size, generator=torch.Generator().manual_seed(12377))
    mask = torch.zeros(size, dtype=torch.bool)
    mask[order[:size//2]] = True
    return mask


def project(direction, change, allowed, current, half):
    agreement = (direction * change).sum(-1) * allowed
    from_a = (agreement * half).sum(-1, keepdim=True)
    from_b = (agreement * ~half).sum(-1, keepdim=True)
    current_component = direction.gather(-1, current[..., None]).squeeze(-1)
    return -current_component * torch.where(half, from_b, from_a)


def top_set(rank, allowed, abstain, count=16):
    if not torch.isfinite(rank).all() or int(allowed.sum(1).min()) < count:
        raise ValueError("Invalid rank or insufficient editable sites")
    positions = rank.masked_fill(~allowed, -torch.inf).argsort(dim=1, descending=True, stable=True)
    chosen = torch.zeros_like(allowed).scatter_(1, positions[:, :count], True)
    act = (~abstain) & ((rank != 0) & allowed).any(1)
    return chosen & act[:, None]


def decisions(features, p6, directions):
    x, p4 = features["x"], features["p4"]
    keep = eligible(x, features["pivot"])
    blank = x == 1
    current = p6.argmax(-1)
    confidence = p6.amax(-1)
    stable = ~((current != p4.argmax(-1)) & blank).any(-1)
    abstain = stable & (confidence.masked_fill(~blank, 1).amin(-1) > .90)
    half = split_positions(x.shape[-1])
    rank = {key:project(v, p6-p4, keep, current, half) for key,v in directions.items()}
    learned = directions["probe"]
    rank["unsigned"] = learned.square().sum(-1)
    rank["uncertainty"] = -confidence
    crossed = torch.where(half[None, :, None], -learned, learned)
    rank["crossed"] = project(crossed, p6-p4, keep, current, half)
    if not torch.equal(rank["crossed"], -rank["probe"]):
        raise AssertionError("Crossing must reverse the signed score")
    masks = {k:top_set(v, keep, abstain) for k,v in rank.items()}
    return masks, abstain


def reset_answer(model, state, mask):
    """Only original blanks are eligible. Prefix, non-selected H, and all L persist."""
    high = state.z_H.clone()
    view = high[:, model.inner.puzzle_emb_len:]
    view[mask.to(high.device)] = model.inner.H_init
    return State(high, state.z_L)


def predicted(batch, head, family):
    pair = potential_fields(batch) if family == "potential" else fields(batch, family == "probe")
    return head(*pair)


def assigned(batch, index):
    return {**batch, "first":batch["first"][:,index], "pair":batch["pair"][:,index]}


@torch.inference_mode()
def solve(model, head, x, device):
    """Deployed path, without the deep audit rollout, other models or targets."""
    state4, original, _, _, features = prepare(model, x, device)
    features["x"] = torch.as_tensor(x)
    direction = predicted(features, head, "probe")
    state6, z6 = macro(model, state4, original, 2)
    masks, _ = decisions(features, probability(z6).cpu(), {"probe":direction})
    start = reset_answer(model, state6, masks["probe"])
    _, scores = macro(model, start, original, 6)
    return scores.argmax(-1).cpu(), masks["probe"]
