"""One shared, deterministic controller for two rounds of EBR input guidance.

Batched workers read immutable source trajectories. No recipient can write to
a source or another recipient. No state persists outside the solver rollout.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from ..conditional_paths.proposal import Block, phases, unit
else:
    from proposal import Block, phases, unit


K, ROLES = 4, 16
ARMS = ("private", "single", "linked", "marginal", "swap")


def sparse_strength(priority, scale):
    """Same top-8% support and 1.5 RMS limit as recovery_generator.prior."""
    count = max(1, math.ceil(.08*priority.shape[-1]))
    threshold = priority.detach().topk(count+1, dim=-1).values[..., -1:]
    return 1.5*scale.sigmoid()*torch.tanh(2.*F.relu(priority-threshold))


def swap_sources(donors, edges):
    """Diagnostic partial spatial disruption preserving each site's history multiset.

    Follow the supplied cycle a fixed number of hops at each position. The
    permutation depends on the cycle, never on a probability or worker state.
    Sites with the same hop count keep their original binding throughout both
    reads. A drop here alone cannot establish useful cross-attempt reasoning.
    """
    b,k,length = donors.shape[:3]
    successor = torch.zeros_like(edges[...,0]).scatter(1,edges[...,0],edges[...,1])
    ids = torch.arange(k,device=donors.device)[None].expand(b,-1)
    hops = [ids]
    for _ in range(k-1):
        hops.append(successor.gather(1,hops[-1]))
    site = torch.arange(length,device=donors.device)
    phase = (((site+1)*65537+109) % 1000003).square() % 1000003 % k
    indices = torch.stack(hops,2).index_select(2,phase)
    return donors.gather(1,indices[...,None,None].expand_as(donors))


def evidence(own, donors, edges, arm):
    """Return four source records and the four permitted addresses per worker."""
    b,k = own.shape[:2]
    all_ids = torch.arange(k,device=own.device).expand(b,k,-1)
    if arm == "private":
        return own, all_ids.transpose(1,2)
    if arm == "single":
        return donors, edges[...,:1].expand_as(all_ids)
    if arm == "linked":
        return donors, all_ids
    if arm == "marginal":
        return donors.float().mean(1,keepdim=True).expand_as(donors), all_ids
    if arm == "swap":
        return swap_sources(donors,edges), all_ids
    raise ValueError("unregistered evidence arm")


class Controller(nn.Module):
    """Choose whole donors per head, then retrieve their aligned spatial values."""
    def __init__(self, d, v, shape):
        super().__init__()
        self.d, self.v, self.shape = d,v,tuple(shape)
        if len(shape) != 2 or min(shape) < 1 or math.prod(shape) < 2:
            raise ValueError("expected at least two positions on a rectangular grid")
        width, memory, rank = 96,48,32
        self.heads = 4
        for name, size in (("worker",width),("source",memory)):
            angle = phases(shape,size//4)
            self.register_buffer(name+"_cos",angle.cos(),persistent=False)
            self.register_buffer(name+"_sin",angle.sin(),persistent=False)

        self.state = nn.Linear(d,memory,bias=False)
        self.record = nn.Sequential(nn.Linear(3*v,memory),nn.SiLU(),nn.LayerNorm(memory))
        self.round = nn.Parameter(.02*torch.randn(2,ROLES))
        self.worker = nn.Linear(4*memory+ROLES,width)
        self.source = nn.Linear(2*memory,memory)
        self.observe = Block(width)
        self.bind = Block(memory)

        self.ask = nn.Linear(width,self.heads,bias=False)
        self.focus = nn.Linear(memory,self.heads,bias=False)
        self.query = nn.Linear(width,16)
        self.key = nn.Linear(memory,16)
        self.value = nn.Linear(memory,memory)
        self.mix = nn.Linear(2*memory,width)

        self.reason = Block(width)
        self.norm = nn.LayerNorm(width)
        self.priority = nn.Linear(width,1,bias=False)
        self.position = nn.Linear(width,rank)
        self.modulate = nn.Linear(width,2*rank)
        self.amplitude = nn.Linear(rank,1)
        self.write = nn.Linear(rank,d,bias=False)

    def history(self, h):
        early,mid,last = h.float().unbind(-2)
        return self.record(torch.cat((last,mid-early,last-mid),-1))

    def retrieve(self, worker, source, addresses):
        """One distribution per head and worker, shared across every position.

        A zero-message option competes with the four addressed records. This
        lets query and key learn even if the private or single arm repeats one
        record four times. Four identical zero logits give total weight 1/2.
        """
        b,k,length,_ = source.shape
        rows = torch.arange(b,device=source.device)[:,None,None]
        q = self.query(self.ask(worker).transpose(-1,-2).softmax(-1) @ worker)
        keys = self.key(self.focus(source).transpose(-1,-2).softmax(-1) @ source)
        score = (q[:,:,None]*keys[rows,addresses]).sum(-1).float()/math.sqrt(q.size(-1))
        empty = torch.full_like(score[:,:,:1],math.log(k))
        weights = torch.cat((score,empty),2).softmax(2)[:,:,:k]
        values = self.value(source).reshape(b,k,length,self.heads,-1)
        aligned = values[rows,addresses]
        read = (aligned*weights[:,:,:,None,:,None]).sum(2).flatten(-2)
        return read,weights

    def forward(self, x, lag, z, own, donors, edges, roles, arm, round_id):
        """Return a float32 [B,4,L,D] field. The caller adds it to the original x."""
        b,k,length,d = z.shape
        if (k != K or length != math.prod(self.shape) or d != self.d
                or x.shape != (b,length,d) or z.shape != lag.shape
                or own.shape != (b,k,length,3,self.v) or donors.shape != own.shape
                or edges.shape != (b,k,2) or edges.dtype != torch.long
                or roles.shape != (b,k,ROLES) or round_id not in (0,1)):
            raise ValueError("misaligned C3 controller inputs or unknown round")
        records,addresses = evidence(own,donors,edges,arm)
        token = self.state(unit(x))[:,None].expand(-1,k,-1,-1)
        now = self.state(unit(z))
        own_r = self.history(own)
        role = (roles.float()+self.round[round_id])[:,:,None].expand(-1,-1,length,-1)
        worker = self.worker(torch.cat((token,now,now-self.state(unit(lag)),own_r,role),-1))
        worker = self.observe(worker.flatten(0,1),self.worker_cos,self.worker_sin).unflatten(0,(b,k))
        source = self.source(torch.cat((token,self.history(records)),-1))
        source = self.bind(source.flatten(0,1),self.source_cos,self.source_sin).unflatten(0,(b,k))
        read,_ = self.retrieve(worker,source,addresses)
        h = worker + self.mix(torch.cat((read,own_r*read),-1))
        h = self.norm(self.reason(h.flatten(0,1),self.worker_cos,self.worker_sin)).unflatten(0,(b,k))
        score = self.priority(h).squeeze(-1).float()
        summary = (score.softmax(-1).unsqueeze(-1)*h).sum(2,keepdim=True)
        bias,gain = self.modulate(summary).chunk(2,-1)
        code = (self.position(h)*(1+gain.tanh())+bias).tanh()
        gate = sparse_strength(score,self.amplitude(code).squeeze(-1).float())
        scale = x.float().square().mean(-1,keepdim=True).sqrt()
        return unit(self.write(code))*gate[...,None]*scale[:,None]
