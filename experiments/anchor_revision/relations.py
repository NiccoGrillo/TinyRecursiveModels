"""A streamed, symbol-equivariant relation-memory residual on a frozen solver."""
import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Memory:
    row: torch.Tensor
    column: torch.Tensor
    interaction: torch.Tensor | None


def double_center(table):
    """Remove the additive row, column and constant subspaces."""
    return table-table.mean(-1,keepdim=True)-table.mean(-2,keepdim=True)+table.mean((-1,-2),keepdim=True)


def relative_read(memory, beliefs, interaction):
    """Return separate unary and anchor-conditioned evidence, [B,N,M,K] each.

    beliefs [B,M,K] is normalized and can contain zeros. Subtract the response
    to a uniform anchor and then the digitwise mean. An additive column term
    alone cannot induce a digit-specific response. Row shapes can still encode
    unary biases that become visible under a nonuniform anchor.
    """
    if interaction is None:
        return memory.row, torch.zeros_like(memory.row)
    table=memory.column.unsqueeze(-2)+interaction
    logp=beliefs.clamp_min(torch.finfo(beliefs.dtype).tiny).log()[:,None,:,None,:]
    with_anchor=(table+logp).logsumexp(-1)
    uniform=table.logsumexp(-1)-math.log(beliefs.shape[-1])
    change=with_anchor-uniform
    return memory.row,change-change.mean(-1,keepdim=True)


def grid_positions(n,device,dtype):
    size=math.isqrt(n)
    if size*size!=n:
        raise ValueError("Pass explicit [N,4] positions for nonsquare inputs")
    index=torch.arange(n,device=device)
    r=(index//size).to(dtype)/max(1,size-1)
    c=(index%size).to(dtype)/max(1,size-1)
    return torch.stack((r,c,torch.sin(math.pi*r),torch.sin(math.pi*c)),dim=-1)


class AnchorReviser(nn.Module):
    """Inputs [B,T,N,K+2] frozen native logits and [B,N] native-encoded givens.

    The first two token classes are special, followed by interchangeable symbols.
    positions [N,4] are shared geometry and travel with a position permutation.
    A raw checkpoint that lacks digit equivariance can break it upstream; this
    module commutes with *joint* permutations of its input logits and givens.
    """
    def __init__(self,arm="relation",hidden=12,anchors=3,rank=4):
        super().__init__()
        if arm not in ("relation","unary") or min(hidden,anchors,rank)<=0:
            raise ValueError("Invalid model configuration")
        self.arm,self.hidden,self.anchors,self.rank=arm,hidden,anchors,rank
        self.address=nn.Sequential(nn.Linear(6,hidden),nn.Tanh(),nn.Linear(hidden,anchors))
        self.centers=nn.Parameter(torch.rand(anchors,2))
        self.node=nn.Linear(9+3*hidden+2,hidden)
        self.local_factor=nn.Linear(hidden,rank)
        self.anchor_factor=nn.Linear(hidden,rank)
        self.local_value=nn.Linear(hidden,1)
        self.anchor_value=nn.Linear(hidden,1)
        self.equal_bias=nn.Parameter(torch.tensor(.25))
        self.retention=nn.Parameter(torch.tensor(0.))
        self.readout=nn.Linear(hidden,1,bias=False)
        nn.init.normal_(self.readout.weight,std=.02/math.sqrt(hidden))
        self.rel_scale=nn.Parameter(torch.tensor(.15))

    def addresses(self,original,p,positions):
        entropy=-(p*p.clamp_min(1e-12).log()).sum(-1)/math.log(p.shape[-1])
        g=positions[None].expand(len(p),-1,-1)
        score=self.address(torch.cat((g,original.eq(1).float()[...,None],entropy[...,None]),-1))
        score=score-9*(positions[:,None,:2]-self.centers[None]).square().sum(-1)[None]
        return score.softmax(1)

    def update_memory(self,h,anchors,previous):
        # h [B,N,K,H], anchors [B,M,K,H]. Projecting the bilinear table onto
        # additive row/column components requires only factor means, in O(KR).
        q=self.local_factor(h)
        k=self.anchor_factor(anchors)
        qm=q.mean(-2)
        km=k.mean(-2)
        denom=math.sqrt(self.rank)
        row=torch.einsum("bnar,bmr->bnma",q,km)/denom+self.local_value(h).squeeze(-1)[:,:,None,:]
        column=torch.einsum("bnr,bmcr->bnmc",qm,k-km[:,:,None,:])/denom+self.anchor_value(anchors).squeeze(-1)[:,None]
        # The symbol-equality matrix has equal row and column means, so its
        # additive component is only an uninformative constant.
        keep=self.retention.sigmoid()
        row=keep*previous.row+(1-keep)*row
        column=keep*previous.column+(1-keep)*column
        interaction=None
        if self.arm=="relation":
            size=h.shape[-2]
            centered=torch.einsum("bnar,bmcr->bnmac",q-qm[:,:,None,:],k-km[:,:,None,:])/denom
            centered=centered+self.equal_bias*(torch.eye(size,device=h.device,dtype=h.dtype)-1/size)
            interaction=(1-keep)*centered
            if previous.interaction is not None:
                interaction=interaction+keep*previous.interaction
        return Memory(row,column,interaction)

    def forward(self,logits,x,*,positions=None,intervention="aligned",donor_index=None):
        if logits.ndim!=4 or x.shape!=(logits.shape[0],logits.shape[2]) or logits.shape[1]<2:
            raise ValueError("Expected native scores [B,T>=2,N,K+2] and token IDs [B,N]")
        if intervention not in ("aligned","zero","donor","zero_last") or (intervention=="donor")!=(donor_index is not None):
            raise ValueError("Invalid intervention or donor indices")
        digit=logits.detach()[...,2:].float()
        b,t,n,k=digit.shape
        pos=grid_positions(n,digit.device,digit.dtype) if positions is None else positions.to(digit)
        if pos.shape!=(n,4) or k<2:
            raise ValueError("Expected four position features and at least two digit classes")
        observed=(x[:,:,None]==torch.arange(2,k+2,device=x.device)).float()
        p=digit.softmax(-1)
        address=self.addresses(x,p[:,0],pos)
        # address sums to one over positions for each soft anchor. Read weighting
        # separately sums to one over anchors per recipient position.
        mix=address/address.sum(-1,keepdim=True).clamp_min(1e-12)
        memory=Memory(digit.new_zeros((b,n,self.anchors,k)),digit.new_zeros((b,n,self.anchors,k)),None)
        h=digit.new_zeros((b,n,k,self.hidden))
        geom=pos[None,:,None,:].expand(b,n,k,4)
        blank=x.eq(1).float()[:,:,None].expand_as(observed)
        prev=p[:,0]
        for step in range(t):
            prob=p[:,step]
            beliefs=torch.einsum("bnm,bnk->bmk",address,prob)
            relation=memory.interaction
            if intervention=="zero" or (intervention=="zero_last" and step==t-1):
                relation=None
            if intervention=="donor" and step==t-1 and relation is not None:
                relation=relation.index_select(0,donor_index)
            unary,response=relative_read(memory,beliefs,relation)
            unary=(unary*mix[...,None]).sum(2)
            response=(response*mix[...,None]).sum(2)
            neighborhood=torch.einsum("bnm,bmkh->bnkh",mix,torch.einsum("bnm,bnkh->bmkh",address,h))
            pool=h.mean(-2,keepdim=True).expand_as(h)
            local=torch.stack((((digit[:,step]-digit[:,step].mean(-1,keepdim=True))/8).clamp(-3,3),
                               prob,prob-prev,observed,blank),dim=-1)
            h=torch.tanh(self.node(torch.cat((local,geom,h,pool,neighborhood,unary[...,None],
                                               response[...,None]),-1)))
            prev=prob
            if step<t-1:
                anchors=torch.einsum("bnm,bnkh->bmkh",address,h)
                memory=self.update_memory(h,anchors,memory)
        residual=self.readout(h).squeeze(-1)+self.rel_scale*response
        scores=digit[:,-1]+residual
        return dict(logits=scores,addresses=address,relation_response=response,
                    anchor_beliefs=beliefs,residual=residual)
