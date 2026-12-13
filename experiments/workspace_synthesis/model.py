"""Conditional blank-workspace update with a fixed, shared recurrent backbone."""
import torch
from torch import nn
import torch.nn.functional as F

from experiments.decision_stability.model import State
from experiments.conditional_response.reader import split_positions

ARMS = ("bound","unordered","single","history")


def other_mean(values, allowed):
    active = allowed[...,None].float()
    return ((values*active).sum(1,keepdim=True)-values*active)/(active.sum(1,keepdim=True)-active).clamp_min(1)


class WorkspaceWrite(nn.Module):
    def __init__(self, hidden, arm, width=64):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.parent = nn.Sequential(nn.Linear(2*hidden,width),nn.SiLU())
        self.compare = nn.Sequential(nn.Linear(2*hidden,width),nn.SiLU(),nn.Linear(width,width),nn.Tanh())
        self.decode = nn.Sequential(nn.Linear(4*width,2*width),nn.SiLU(),nn.Linear(2*width,hidden))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        self.register_buffer("half_mask",split_positions(81))

    def forward(self,data,mode="aligned"):
        x = data["x"]
        h,l = data["h"],data["l"]
        high,low = h[:,0],l[:,0]
        u = torch.cat((h[:,:,-81:].float(),l[:,:,-81:].float()),-1)
        p = u[:,0]
        peers = u[:,1:]
        if self.arm=="history":
            past = torch.cat((data["past_h"][:,-81:].float(),data["past_l"][:,-81:].float()),-1)
            peers = past[:,None].expand_as(peers)
        elif self.arm=="single":
            which = data["c8"][:,1:].argmax(1)
            peers = peers[torch.arange(len(x),device=x.device),which][:,None].expand_as(peers)
        elif mode in ("left","right"):
            k = 0 if mode=="left" else 1
            peers = peers[:,k:k+1].expand_as(peers)
        elif mode=="donor":
            peers = peers.roll(1,0)
        elif mode not in ("aligned","swap","cross","zero"):
            raise ValueError(mode)
        a,b = self.compare(peers-p[:,None]).unbind(1)
        gap = a-b
        absolute = gap.abs()
        if mode=="cross":
            gap = torch.where(self.half_mask[None,:,None], -gap, gap)
        elif mode=="swap":
            gap = -gap
        if self.arm=="unordered":
            gap = absolute
        blank = x==1
        relation = gap*other_mean(gap,blank)
        context = torch.cat((self.parent(p),(a+b)*.5,absolute,relation),-1)
        delta = .20*self.decode(context).tanh()*blank[...,None]
        if mode=="zero":
            delta = torch.zeros_like(delta)
        return State(high,low), F.pad(delta,(0,0,high.shape[1]-81,0))


def batch(x):
    return dict(inputs=x.to(torch.int32),puzzle_identifiers=torch.zeros(len(x),device=x.device,dtype=torch.int32))


def inject(model,state,data,delta):
    """The first high state changes only through the native update_answer call."""
    inp,cos = model.outer_context(data)
    h,l = state.z_H,state.z_L
    for _ in range(model.config.L_cycles):
        l = model.inner.L_level(l,h+inp,cos_sin=cos)
    written = (l.float()+delta).to(l.dtype)
    new_h = model.inner.update_answer(h,written,cos_sin=cos)
    current = State(new_h,written)
    realized = (written.detach().float()-l.float()).square().mean().sqrt()
    for _ in range(1,model.config.H_cycles):
        low,high = current.z_L,current.z_H
        for _ in range(model.config.L_cycles):
            low = model.inner.L_level(low,high+inp,cos_sin=cos)
        current = State(model.inner.update_answer(high,low,cos_sin=cos),low)
    return current,model.readout(current),realized


def read(z):
    z = z.float()
    value = torch.where(z>=0,z+1,(1-z.clamp_max(0)).reciprocal())
    return value/value.sum(-1,keepdim=True)


def blank_loss(z,x,y):
    p = read(z).gather(2,y.long()[...,None]).squeeze(-1)
    free = x==1
    return (-(p.clamp_min(1.e-25).log()*free).sum(-1)/free.sum(-1)).mean()


def train_pass(model,writer,data):
    state,delta = writer(data)
    inputs = batch(data["x"])
    state,z9,norm = inject(model,state,inputs,delta)
    _,z10 = model.step(state,inputs,differentiable=True)
    return (blank_loss(z9,data["x"],data["y"]),
            blank_loss(z10,data["x"],data["y"]),norm)
