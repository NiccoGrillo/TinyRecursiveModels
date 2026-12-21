"""Offline C4 supervision from independent suffixes. No inference-time labels.

One batch row holds one layout, a single continuation draw for each worker,
the four protected endings, then each worker's six candidate endings, worker
major. Cached scores must be candidate-local and computed with a fixed clock,
identical precision and no energy. Check against direct reader calls before use.
"""
import torch


@torch.no_grad()
def replay(grids, valid, score, actions=6):
    """Rebuild each eight-way panel, honoring first-copy suppression and slot order.

    The output has axes layout, action 0, action 1, action 2, action 3, metric.
    The two metrics are returned success and available success respectively.
    Use small chunks of layouts to cap memory. No extra solver calls here.
    """
    if (actions not in range(2, 7) or grids.ndim != 3 or grids.size(1) != 4+4*actions
            or grids.size(0)==0 or grids.size(2)==0 or score.shape != grids.shape[:2]
            or valid.shape != score.shape or valid.dtype != torch.bool or score.device != grids.device
            or valid.device != grids.device or not score.is_floating_point()
            or not torch.isfinite(score).all()):
        raise ValueError("expected four originals and four equally sized sets of actions")
    candidate = torch.arange(actions,device=score.device)
    combinations = torch.cartesian_prod(*([candidate]*4))
    worker = torch.arange(4,device=score.device)
    ix = torch.cat((worker.expand(len(combinations),4), 4+actions*worker+combinations),1)
    equal = (grids[:,:,None,:] == grids[:,None,:,:]).all(-1)
    if (equal & (valid[:,:,None]!=valid[:,None,:])).any():
        raise ValueError("duplicate answers have inconsistent success flags")
    duplicate = equal[:,ix[:,:,None],ix[:,None,:]].tril(-1).any(-1)
    chosen = score[:,ix].masked_fill(duplicate,-torch.inf).argmax(-1,keepdim=True)
    flags = valid[:,ix]
    selected = flags.gather(-1,chosen).squeeze(-1)
    result = torch.stack((selected,flags.any(-1)),dim=-1)
    return result.reshape(len(grids),actions,actions,actions,actions,2)


@torch.no_grad()
def contrasts(table):
    """Private-relative differences, integrating uniformly over all other actions.

    For each worker and action, pair with private at every setting of the other
    three. Return the mean signed gain and the fraction of these pairs that
    disagree. A zero mean need not imply no pivotal cases.
    """
    if (table.ndim != 6 or table.dtype != torch.bool or table.size(-1)!=2
            or len(set(table.shape[1:5]))!=1 or table.size(1) not in range(2,7)
            or (table[...,0] & ~table[...,1]).any()):
        raise ValueError("expected aligned returned and available outcomes")
    changes,decisive = [],[]
    for worker in range(4):
        values = table.movedim(worker+1,1).float()
        diff = values-values[:,1:2]
        changes.append(diff.mean((2,3,4)))
        decisive.append(diff.abs().mean((2,3,4)))
    return torch.stack(changes,1),torch.stack(decisive,1)


@torch.no_grad()
def cross_draw(a,b):
    """Transfer four actions chosen on one draw to another. Diagnostic only.

    Compare both directions. Each worker breaks utility ties in favor of off.
    This is a noisy hindsight rule, neither a deployable policy nor a bound.
    """
    if a.shape != b.shape or a.device!=b.device:
        raise ValueError("align layouts, actions and order between draws")
    results = []
    for source,dest in ((a,b),(b,a)):
        gain,_ = contrasts(source)
        policy = gain[...,0].argmax(2)
        ix = (torch.arange(len(a),device=a.device),*policy.unbind(1))
        results.append(dict(action=policy,same=source[ix],fresh=dest[ix],
                            private=dest[:,1,1,1,1],off=dest[:,0,0,0,0]))
    return results


@torch.no_grad()
def conditional(table, teammates):
    """Hold peers at out-of-fold predictions instead of averaging all contexts.

    teammates must be actions from a policy fitted without the current layout.
    Gathering all 24 replacements uses the same fixed replay. Outcomes are
    privileged targets, never observable features or deployable decisions.
    """
    if (table.ndim!=6 or len(set(table.shape[1:5]))!=1 or table.dtype!=torch.bool
            or table.size(-1)!=2 or table.size(1) not in range(2,7)
            or teammates.shape!=(len(table),4) or teammates.device!=table.device
            or teammates.dtype!=torch.long or (teammates<0).any()
            or (teammates>=table.size(1)).any() or (table[...,0] & ~table[...,1]).any()):
        raise ValueError("one valid teammate action per worker and layout")
    rows = torch.arange(len(table),device=table.device)[:,None]
    actions = torch.arange(table.size(1),device=table.device)[None,:]
    diff = []
    for worker in range(4):
        ix = [x[:,None] for x in teammates.unbind(1)]
        ix[worker] = actions
        values = table[(rows,*ix)].float()
        diff.append(values-values[:,1:2])
    return torch.stack(diff,1)
