"""Fully adapted private TRM recurrence with frozen warm prefix and bounded input routing."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.decision_stability.model import Adapter, State
from .model import ARMS, AdaptedLinear, LearnedExchange, LearnedReasoner


class InputRouter(nn.Module):
    """Softly assign each original input token to two complementary private writes."""
    def __init__(self, hidden, width):
        super().__init__()
        self.scores = nn.Sequential(nn.Linear(3*hidden,width),nn.Tanh(),nn.Linear(width,2))
        nn.init.normal_(self.scores[-1].weight,std=.08/math.sqrt(width))
        nn.init.zeros_(self.scores[-1].bias)

    def forward(self, warm, embeddings):
        tokens = embeddings.shape[1]
        def norm(value):
            return F.layer_norm(value.float(),value.shape[-1:])
        observed = norm(embeddings)
        features = torch.cat((norm(warm.z_H[:,-tokens:]),norm(warm.z_L[:,-tokens:]),observed),dim=-1)
        gates = self.scores(features).softmax(-1).transpose(1,2)
        # Gate centering gives opposite writes at each site. Each coordinate of
        # the added residual is bounded by 0.25. Learned puzzle-prefix tokens and
        # unobserved answers do not supply any content to this channel.
        residual = .25*(2*gates[...,None]-1)*observed.tanh()[:,None]
        prefix = warm.z_L.shape[1]-tokens
        return F.pad(residual,(0,0,prefix,0)), gates


class StrongReasoner(LearnedReasoner):
    """Drop-in forward, warm-state cache and checkpoint interface for train.py.

    The shared two-macro prefix uses an immutable copy of the pretrained model.
    The private copy updates every native L_level and lm_head weight, with no
    low-rank wrapper. Construct the optimizer with parameter_groups(base_lr,new_lr).
    """
    def __init__(self, adapter, arm, warm=2, pre=2, post=2, slots=8, width=64, frozen_adapter=None):
        # The parent initializer installs low-rank wrappers. This variant trains
        # native weights directly and reuses only the execution/checkpoint API.
        nn.Module.__init__(self)
        if arm not in ARMS or min(pre,post,slots,width)<1 or warm<0:
            raise ValueError("Invalid strong reasoner configuration")
        if any(isinstance(m,AdaptedLinear) for m in adapter.model.modules()):
            raise ValueError("Use a fresh native adapter for full backbone training")
        self.arm,self.warm,self.pre,self.post=arm,warm,pre,post
        self.slots,self.width=slots,width
        self.native=adapter.model
        self.native.requires_grad_(False).eval()
        self.frozen_native = (copy.deepcopy(self.native) if frozen_adapter is None else frozen_adapter.model)
        self.frozen_native.requires_grad_(False).eval()
        self.frozen_adapter=Adapter(self.frozen_native)
        self.adapter=adapter
        self.adapter.inner.L_level.requires_grad_(True)
        self.adapter.inner.lm_head.requires_grad_(True)
        hidden=adapter.config.hidden_size
        self.role=nn.Parameter(torch.randn(2,2,hidden)*.05)
        self.router=InputRouter(hidden,width)
        exchange=LearnedExchange(hidden,width,slots)
        selector=nn.Sequential(nn.Linear(2*hidden,width),nn.Tanh(),nn.Linear(width,1,bias=False))
        self.exchange=exchange if arm in ("communicate","disabled") else None
        self.selector=selector if arm!="serial" else None
        self.to(adapter.inner.H_init.device)

    def train(self, mode=True):
        super().train(mode)
        self.frozen_native.eval()
        return self

    def parameter_groups(self,base_lr,new_lr):
        base=list(self.adapter.inner.L_level.parameters())+list(self.adapter.inner.lm_head.parameters())
        base_ids={id(p) for p in base}
        new=[p for p in self.parameters() if p.requires_grad and id(p) not in base_ids]
        return [dict(name="base",params=base,lr=base_lr),dict(name="new",params=new,lr=new_lr)]

    @torch.no_grad()
    def warm_start(self, inputs):
        batch=self._batch(inputs)
        state=self.frozen_adapter.initial(batch)
        for _ in range(self.warm):
            state,_=self.frozen_adapter.step(state,batch)
        return State(state.z_H.detach(),state.z_L.detach())

    def _fork(self,start,route,roles):
        high=start.z_H.float()[:,None]+self.role[roles,0][None,:,None]
        base_low=start.z_L.float()[:,None]+self.role[roles,1][None,:,None]
        low=(base_low+route[:,roles]).to(start.z_L.dtype)
        realized=low.detach().float()-base_low.detach().to(low.dtype).float()
        state=State(high.to(start.z_H.dtype).flatten(0,1),low.flatten(0,1))
        return state,realized

    def forward(self,inputs,intervention="aligned",donor_index=None,warm_state=None):
        if inputs.ndim!=2 or inputs.shape[1]!=self.adapter.config.seq_len:
            raise ValueError("Expected [batch, sequence] native token IDs")
        if intervention not in ("aligned","zero","self","donor"):
            raise ValueError("Unknown intervention")
        if (intervention=="donor")!=(donor_index is not None):
            raise ValueError("Donor exchange requires donor_index and intervention='donor'")
        batch=len(inputs)
        serial=self.arm=="serial"
        lanes=1 if serial else 2
        factor=2 if serial else 1
        warm=self.warm_start(inputs) if warm_state is None else warm_state
        # The token embedding is fixed across all phases/arms. It intentionally
        # excludes puzzle identifiers and labels, and includes visible blanks.
        embeddings=self.adapter.inner.embed_tokens(inputs)
        route,gates=self.router(warm,embeddings)
        data=self._batch(inputs.repeat_interleave(lanes,0))
        state,actual_route=self._fork(warm,route,[0] if serial else [0,1])
        state,before=self._steps(state,data,factor*self.pre)
        high=state.z_H.unflatten(0,(batch,lanes))
        low=state.z_L.unflatten(0,(batch,lanes))
        messages=low.new_empty((batch,lanes,0,self.width),dtype=torch.float32)
        write_norm=low.new_zeros((),dtype=torch.float32)
        if serial:
            # One trajectory executes the same two routes in order, with the
            # second write following its first four private macros.
            state,second_route=self._fork(state,route,[1])
            actual_route=torch.cat((actual_route,second_route),dim=1)
        elif self.exchange is not None:
            mode="self" if self.arm=="disabled" or intervention=="self" else "peer"
            if intervention=="zero":
                mode="zero"
            messages=self.exchange.summarize(high,low)
            delta=self.exchange.write(high,low,messages,mode=mode,donor_index=donor_index)
            changed=(low.float()+delta).to(low.dtype)
            write_norm=(changed.detach().float()-low.detach().float()).norm()
            state=State(state.z_H,changed.flatten(0,1))
        state,after=self._steps(state,data,factor*self.post)
        branches=after.unflatten(0,(batch,lanes)).float()
        if serial:
            scores=branches.new_zeros((batch,1))
            choice=torch.zeros(batch,dtype=torch.long,device=inputs.device)
            logits=branches[:,0]
        else:
            pooled=torch.cat((state.z_H.float().mean(1),state.z_L.float().mean(1)),dim=-1)
            scores=self.selector(pooled).reshape(batch,lanes)
            choice=scores.argmax(-1)
            logits=branches[torch.arange(batch,device=inputs.device),choice]
            if self.training and torch.is_grad_enabled():
                surrogate=(scores.softmax(-1)[:,:,None,None]*branches.detach()).sum(1)
                logits=logits+(surrogate-surrogate.detach())
        return dict(logits=logits,branch_logits=branches,pre_logits=before.unflatten(0,(batch,lanes)).float(),
                    selector_logits=scores,choice=choice,messages=messages,write_norm=write_norm,
                    route_norm=route.detach().norm(),route_realized_norm=actual_route.norm(),
                    route_active_fraction=(actual_route!=0).float().mean(),route_entropy=-(gates.detach()*gates.detach().clamp_min(1e-12).log()).sum(1).mean())
