"""GH200 inference only. Share exact repeated subcomputations across policies.

No task labels, hashes of answers or score checks belong in the solver.
All comparisons reset identical streams on the same packed tensors.
"""
from dataclasses import dataclass

import torch

from branches import State, CHUNK, WRITE, FORK


METHODS = ("never", "peer", "temporal", "peer_all", "temporal_all", "cross")
MODES = ("never", "policy", "policy", "always", "always", "cross")


def actor(pair, i):
    return pair[int(i in (2,4))]


def interleave(a, b):
    # pair, example, ... -> example, candidate, ...
    return torch.stack((a,b),1).flatten(0,1).transpose(0,1).contiguous()


@dataclass
class Row:
    state: State
    grid: torch.Tensor
    energy: torch.Tensor
    take: torch.Tensor
    logit: torch.Tensor
    strength: torch.Tensor
    winner: torch.Tensor


def outputs(state, native, acted, take, op):
    grid = interleave(native.grid(),acted.grid()).byte()
    energy = interleave(native.energy,acted.energy)
    return Row(state, grid, energy, take.T.contiguous(), op.use.T.contiguous(),
               op.strength.squeeze(-1).mean(-1).T.contiguous(), energy.argmin(1))


@torch.no_grad()
def together(pair, tokens, states, seed):
    """One segment. Only the two packed *ordinary* calculations can be reused.

    Observation depends solely on the full starting z, x and the common draw.
    B with no edits executes the same tail as any unedited B with that z.
    A is unaffected. Recompute all acted tails and every individual history.
    """
    base = pair[0]
    groups, plans, row_indices = [], [], []
    for i, state in enumerate(states):
        idx = next((j for j,(z,*_) in enumerate(groups) if z is state.z or torch.equal(z,state.z)),None)
        if idx is None:
            torch.cuda.manual_seed(seed)
            x,a,b = base.observe(tokens,state)
            idx = len(groups)
            groups.append((state.z,x,a,b))
        _,x,a,b = groups[idx]
        model = actor(pair,i)
        mode = MODES[i]
        r,n = state.role.shape[:2]
        proposal = model.controller(x.unflatten(0,(r,n)),a,b,state.role,state.history,
                                    "cross" if mode=="cross" else model.arm)
        take = proposal.use >= 0
        if mode in ("always","never"):
            take = torch.full_like(take,mode=="always")
        plans.append((proposal,take,proposal.q,proposal.strength))
        row_indices.append(idx)

    # Every observation consumes the same 30 draws. No controller samples.
    # Group only completely inactive tails with the same observation.
    paths, index, passive = [], [], {}
    for i, idx in enumerate(row_indices):
        inactive = not bool(plans[i][1].any())
        if inactive and idx in passive:
            index.append(passive[idx])
        else:
            if inactive:
                passive[idx] = len(paths)
            index.append(len(paths))
            paths.append([groups[idx][3].z30,i,inactive])

    _,x,a,b = groups[0]
    za = a.z30
    for t in range(CHUNK-FORK):
        eps_a,eps_b = .4*torch.randn_like(za), .4*torch.randn_like(b.z30)
        za = base.advance(za,x,eps_a)
        for path in paths:
            zg,i,inactive = path
            if t < WRITE and not inactive:
                _,take,q,amount = plans[i]
                edited = actor(pair,i).update(zg,q,amount)
                zg = torch.where(take[...,None,None],edited,zg)
            path[0] = base.advance(zg,x,eps_b)
    native = base.endpoint(za,x)
    ends = [base.endpoint(zg,x) for zg,_,_ in paths]
    rows = []
    for i, (state,(op,take,q,amount)) in enumerate(zip(states,plans,strict=True)):
        b = groups[row_indices[i]][3]
        end, next_z = ends[index[i]], paths[index[i]][0]
        history = torch.cat((b.now,q,end.logp.exp()-b.now,amount*take[...,None,None]),-1)
        carry = State(torch.stack((za,next_z)), state.role, history)
        rows.append(outputs(carry,native,end,take,op))
    return rows,(len(groups),len(paths))


@torch.no_grad()
def serial(model,tokens,state,i,seed):
    """Original single-policy call on the same inputs for the parity audit."""
    torch.cuda.manual_seed(seed)
    y = model(tokens,state,mode=MODES[i])
    assert y.shadow is None
    return outputs(y.state,y.native,y.acted,y.take,y.proposal)


@torch.no_grad()
def run(pair,tokens,k,seed,verify=False):
    """Return all four readings. Never use a previous choice to stop a trajectory."""
    if k not in (8,32):
        raise ValueError(k)
    m = 6 if k==8 else 3
    torch.cuda.manual_seed(seed)
    initial = pair[0].start(tokens,k)
    states = [initial]*m
    pieces, work = [], []
    for t in range(1,5):
        rows, calls = together(pair,tokens,states,seed+t)
        if verify:
            for i, state in enumerate(states):
                direct = serial(actor(pair,i),tokens,state,i,seed+t)
                same = rows[i]
                for field in ("grid","energy","take","logit","strength","winner"):
                    if not torch.equal(getattr(direct,field),getattr(same,field)):
                        raise ValueError((k, t, METHODS[i], field))
                for field in ("z","history","role"):
                    if not torch.equal(getattr(direct.state,field),getattr(same.state,field)):
                        raise ValueError((k, t, METHODS[i], field))
        states = [row.state for row in rows]
        pieces.append({key:torch.stack([getattr(row,key) for row in rows])
                       for key in ("grid","energy","take","logit","strength","winner")})
        work.append(calls)
        del rows
    return {key:torch.stack([p[key] for p in pieces],1) for key in pieces[0]}, work
