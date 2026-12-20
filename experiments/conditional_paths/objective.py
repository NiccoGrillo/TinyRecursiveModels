"""Counterfactual credit, complete-target assignment and supervised losses.

The caller supplies success bits only after completing both potential outcomes.
No domain-specific checker or reward can be called by the controller.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F


def choose(ea,eb,ha,hb):
    """Minimum energy, with deterministic interleaved ties A0 B0 A1 B1 ..."""
    energy = torch.stack((ea,eb),-2).flatten(-3,-2)
    hit = torch.stack((ha,hb),-2).flatten(-3,-2)
    return hit.gather(-2,energy.argmin(-2,keepdim=True)).squeeze(-2)


@torch.no_grad()
def advantages(ea,e0,e1,ha,h0,h1,logit):
    """Exact change in expected current-segment utility if just i intervenes.

    Enumerate 2^R masks only during training (R<=4). Hold the distribution
    of the other decisions fixed. The same-noise tails are independent of
    these switches because no recipient can write to another one.
    """
    r,n = ea.shape
    if r not in (1,2,4):
        raise ValueError("counterfactual training supports 1, 2 or 4 decisions")
    bits = torch.arange(r,device=ea.device)
    plans = torch.arange(1<<r,device=ea.device)
    mask = ((plans[:,None]>>bits)&1).bool()[...,None]
    eb,hb = torch.where(mask,e1,e0), torch.where(mask,h1,h0)
    selected = choose(ea.expand_as(eb),eb,ha.expand_as(hb),hb)
    any_hit = ha.any(0) | hb.any(1)
    value = selected.float()+.25*any_hit.float()+.125*hb.float().mean(1)
    p = logit.sigmoid()
    mass = torch.where(mask,p,1-p)
    # P(other choices), with no division by p or 1-p for saturated decisions.
    other = (~torch.eye(r,dtype=torch.bool,device=ea.device))[None,:,:,None]
    marginal = torch.where(other,mass[:,:,None,:],1.).prod(1)
    advantage = (value[:,None,:]*marginal*torch.where(mask,1.,-1.)).sum(0)
    advantage = torch.where(advantage.abs()<1e-6,0.,advantage)
    return advantage, selected.any(0) & ~selected.all(0)


def nearest(reference,anchor,hits,grid):
    """One coherent reference per worker. Only already-verified alternatives qualify."""
    choices = torch.cat((reference.unsqueeze(0),anchor),0)
    valid = torch.cat((torch.ones_like(hits[:1]),hits),0)
    distance = (grid[:,None]!=choices[None]).sum(-1)
    which = distance.masked_fill(~valid[None],grid.size(-1)+1).argmin(1)
    return choices[which,torch.arange(grid.size(1),device=grid.device)]


def nll(logp,target):
    return -logp.gather(-1,target.unsqueeze(-1)).squeeze(-1)


def portfolio(cost, temperature):
    """Cost sums tokens per complete answer. A per-position minimum is invalid."""
    return temperature*(math.log(len(cost))-torch.logsumexp(-cost/temperature,dim=0))


@dataclass
class Credit:
    target: torch.Tensor
    persistent: torch.Tensor
    adv: torch.Tensor
    need: torch.Tensor
    counts: torch.Tensor


@torch.no_grad()
def label(out,y,hits):
    a,b0,b1 = out.native,out.shadow,out.acted
    ha,h0,h1 = hits.unbind()
    g0,g1 = b0.grid(),b1.grid()
    target = nearest(y,a.grid(),ha,g0)
    target = torch.where(h0[...,None],g0,target)
    # No credit for changing a belief that would self-correct within this segment.
    persistent = (out.before!=target) & (g0!=target) & ~h0[...,None]
    adv,decisive = advantages(a.energy,b0.energy,b1.energy,ha,h0,h1,out.proposal.use)
    need = ~ha.any(0)
    base = choose(a.energy,b0.energy,ha,h0)
    take = out.take
    live = torch.where(take,h1,h0)
    picked = choose(a.energy,torch.where(take,b1.energy,b0.energy),ha,live)
    available = ~need | live.any(0)
    lost = h0.any(0) & need & ~available
    added = ~h0.any(0) & need & available
    items = [torch.ones_like(need), need, need & ~h0.any(0), decisive,
             base, picked, available, picked & ~base, base & ~picked, added, lost,
             torch.ones_like(h0), take, h1 & ~h0, h0 & ~h1, adv>0, adv<0,
             h0 & (g0!=y).any(-1), persistent, out.before!=g0]
    return Credit(target,persistent,adv,need,torch.stack([item.sum() for item in items]))


COUNT_NAMES = ("layouts","anchor_miss","all_untreated_miss","switchable_selection",
               "untreated_selected","policy_selected","policy_available","rescued","displaced",
               "added","lost","decisions","take","forced_repairs","forced_damage",
               "positive_credit","negative_credit","valid_alternative","persistent_tokens",
               "natural_token_changes")


def objective(out,y,hits,progress):
    op = out.proposal
    credit = label(out,y,hits)
    # Let an already verified alternative stay intact at the released endpoint.
    end_target = torch.where(hits[2,...,None],out.acted.grid(),credit.target)
    cost = nll(out.acted.logp,end_target).sum(-1)
    temp = 16. - 12.*min(progress*2.,1.)
    best = portfolio(cost,temp)
    per_layout = (.25*cost.mean(0)+.75*best)/y.shape[-1]
    weight = 1.+11.*credit.need.float()
    released = (per_layout*weight).sum()/weight.sum()

    wrong = credit.persistent.float()
    # Cost-sensitive edit scores are control strengths, not calibrated probabilities.
    gate_loss = F.binary_cross_entropy_with_logits(
        op.edit.squeeze(-1),wrong,pos_weight=wrong.new_tensor(20.))
    token = nll(op.replace.log_softmax(-1),credit.target)
    propose = (token*wrong).sum()/wrong.sum().clamp_min(1.)
    advantage = credit.adv
    utility = (advantage.abs()*F.softplus(-advantage.sign()*op.use)).mean()
    total = released + .04*gate_loss + .008*propose + .30*utility
    stats = torch.stack([total,released,gate_loss,propose,utility,op.strength.mean(),
                         op.use.sigmoid().mean(),credit.need.float().mean()]).detach()
    return total,stats,credit
