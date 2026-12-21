"""Training-only supervision on complete outcomes. No gradient through a judge."""
import torch


@torch.no_grad()
def panels(grids, valid, score):
    """Score the original four, all eight and each leave-one-out panel.

    Scores are candidate-local. Recompute the earliest retained occurrence of
    every answer after deletion. Omitted candidates can never win on ties.
    """
    if (grids.ndim != 3 or grids.shape[1] != 8 or valid.shape != score.shape
            or valid.shape != grids.shape[:2] or valid.dtype != torch.bool):
        raise ValueError("expected four originals and four recipients")
    ids = torch.arange(8,device=grids.device)
    masks = torch.cat(((ids<4)[None],(ids<8)[None],ids[None]!=ids[4:,None]))
    same = (grids[:,:,None]==grids[:,None]).all(-1)
    earlier = same & (ids[None,:]<ids[:,None])
    skip = (earlier[:,None] & masks[None,:,None]).any(-1)
    keep = masks[None] & ~skip
    choices = score[:,None].masked_fill(~keep,-torch.inf).argmax(-1)
    have = (valid[:,None] & masks).any(-1)
    picked = valid.gather(1,choices)
    return have,picked,choices


@torch.no_grad()
def target(y, grids, valid):
    """Closest certified complete route, including the recipient itself if valid."""
    b,_,l = grids.shape
    options = torch.cat((y[:,None],grids.long()),1)
    distance = (grids[:,4:,None]!=options[:,None]).sum(-1)
    distance[:,:,1:].masked_fill_(~valid[:,None],l+1)
    ids = distance.argmin(-1)
    return options.gather(1,ids[...,None].expand(b,4,l))


def loss(logp, intermediate, goal, have, picked):
    """A smooth best-of-four surrogate with detached pivotal-candidate weights."""
    if len(intermediate) != 2 or logp.shape[:-1] != goal.shape:
        raise ValueError("expected two supervision points and aligned labels")
    def nll(x):
        return -x.gather(-1,goal[...,None]).squeeze(-1).sum(-1)
    end = nll(logp)
    # Credit the closest worker when all originals fail, while teaching the
    # others to recover too. The gradient of this soft minimum sums to one.
    best = -4.*(end.neg()/4.).logsumexp(-1) + 4.*end.new_tensor(4.).log()
    focus = (~have[:,0]).float()*.65
    risk = focus*best + (1.-focus)*end.mean(-1)
    unique = have[:,1:2] & ~have[:,2:]
    helps = picked[:,1:2] & ~picked[:,2:]
    hurts = ~picked[:,1:2] & picked[:,2:]
    # A harmful worker gets a stronger correction towards a valid route.
    # Reinforce useful workers on their own already-valid route.
    incentive = .5*unique.float() + .5*helps.float() + hurts.float()
    early,late = map(nll,intermediate)
    total = risk + (end*incentive + .05*early + .1*late).mean(-1)
    return total.mean(),end.detach().mean()


def counts(valid, have, picked):
    empty = ~have[:,0]
    return dict(layouts=torch.ones_like(empty),source_empty=empty,
                available=have[:,1],selected=picked[:,1],original_selected=picked[:,0],
                new_coverage=empty & have[:,1],empty_solved=empty & picked[:,1],
                gains=~picked[:,0] & picked[:,1],losses=picked[:,0] & ~picked[:,1],
                recipients=valid[:,4:].sum(-1))
