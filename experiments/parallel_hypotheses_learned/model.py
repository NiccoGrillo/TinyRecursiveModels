"""Native TRM with two learned private roles and one bounded intermediate exchange."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.decision_stability.model import State


ARMS = ("communicate", "selector", "disabled", "serial")


class AdaptedLinear(nn.Module):
    """Frozen native projection plus a rank-r update evaluated in activation precision."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        rows, cols = base.weight.shape
        self.down = nn.Parameter(torch.empty(rank, cols, device=base.weight.device))
        self.up = nn.Parameter(torch.empty(rows, rank, device=base.weight.device))
        nn.init.normal_(self.down, std=1/math.sqrt(cols))
        nn.init.normal_(self.up, std=.02/math.sqrt(rank))
        self.enabled = True

    def forward(self, x):
        base = self.base(x)
        if not self.enabled:
            return base
        projected = F.linear(x, self.down.to(x.dtype))
        update = F.linear(projected, self.up.to(x.dtype))
        return base + update


class LearnedExchange(nn.Module):
    """Compress each private state into S learned messages and write to low memory.

    high and low have shape [parent,role,token,hidden]. Each receiver attends to
    its own S slots plus the other lane's S slots. 'self' replaces the latter
    with its own slots. The write contains no original-input or target shortcut.
    """
    def __init__(self, hidden_size, width=32, slots=4):
        super().__init__()
        if min(hidden_size, width, slots) < 1:
            raise ValueError("Invalid exchange dimensions")
        self.width = width
        self.pool_queries = nn.Parameter(torch.randn(2, slots, width))
        self.keys = nn.Linear(2*hidden_size, width, bias=False)
        self.values = nn.Linear(2*hidden_size, width, bias=False)
        self.read_query = nn.Linear(2*hidden_size, width, bias=False)
        self.write_out = nn.Linear(width, hidden_size, bias=False)
        nn.init.normal_(self.write_out.weight, std=.08/math.sqrt(width))

    @staticmethod
    def _features(high, low):
        if high.ndim != 4 or high.shape != low.shape or high.shape[1] != 2:
            raise ValueError("Expected matching [B,2,T,D] high and low states")
        return torch.cat((F.layer_norm(high.float(),high.shape[-1:]),
                          F.layer_norm(low.float(),low.shape[-1:])), dim=-1)

    def summarize(self, high, low):
        f = self._features(high, low)
        scores = torch.einsum("ksw,bktw->bkst", self.pool_queries, self.keys(f))
        assignment = (scores / math.sqrt(self.width)).softmax(-1)
        return assignment @ self.values(f)

    def write(self, high, low, messages, *, mode="peer", donor_index=None):
        if mode not in ("peer","self","zero"):
            raise ValueError("Unknown exchange mode")
        if mode == "zero":
            return torch.zeros_like(low)
        count = high.shape[0]
        if messages.shape != (count,2,self.pool_queries.shape[1],self.width):
            raise ValueError("Unexpected message tensor shape")
        peer = messages.flip(1)
        if donor_index is not None:
            donors = torch.as_tensor(donor_index, device=high.device)
            if donors.dtype != torch.long or donors.shape not in ((count,),(count,2)):
                raise ValueError("donor_index must be integer [B] or [B,2]")
            if donors.min() < 0 or donors.max() >= count:
                raise ValueError("Donor index outside current batch")
            if donors.ndim == 1:
                donors = donors[:,None].expand(-1,2)
            roles = torch.arange(2, device=high.device)[None,:]
            peer = peer[donors,roles]
        context = torch.cat((messages, messages if mode == "self" else peer),dim=2)
        q = self.read_query(self._features(high,low))
        weights = (q @ context.transpose(-1,-2) / math.sqrt(self.width)).softmax(-1)
        # Float32 residual is added before the final carry-precision cast.
        return self.write_out(weights @ context)

    def forward(self, high, low, *, mode="peer", donor_index=None):
        return self.write(high,low,self.summarize(high,low),mode=mode,donor_index=donor_index)


class LearnedReasoner(nn.Module):
    """Pass a fresh native adapter per model; the constructor wraps its recurrent MLP.

    All arms use the same original input/carry dtype and one learned low-rank
    adaptation per native recurrent block's channel MLP output. The no-grad,
    unadapted warm prefix is computed once, before either private role exists.
    """
    def __init__(self, adapter, arm, pre=1, post=1, rank=4, slots=4, width=32, warm=0):
        super().__init__()
        if arm not in ARMS or min(pre,post,rank,width,slots)<1 or warm<0:
            raise ValueError("Invalid arm or model configuration")
        self.arm, self.pre, self.post, self.warm = arm, pre, post, warm
        self.slots,self.width = slots,width
        self.native = adapter.model
        self.native.requires_grad_(False)
        self.native.eval()
        self.adapter = adapter
        self._adaptations = []
        for layer in adapter.inner.L_level.layers:
            if isinstance(layer.mlp.down_proj,AdaptedLinear):
                raise ValueError("Construct each arm with a fresh adapter")
            projection = AdaptedLinear(layer.mlp.down_proj,rank)
            layer.mlp.down_proj = projection
            self._adaptations.append(projection)
        hidden = adapter.config.hidden_size
        # The same initial tensors are sampled for all arms under a paired seed.
        self.role = nn.Parameter(torch.randn(2,2,hidden)*.05)
        exchange = LearnedExchange(hidden,width,slots)
        selector = nn.Sequential(nn.Linear(2*hidden,width),nn.Tanh(),nn.Linear(width,1,bias=False))
        self.exchange = exchange if arm in ("communicate","disabled") else None
        self.selector = selector if arm!="serial" else None
        self.to(adapter.inner.H_init.device)

    def train(self, mode=True):
        super().train(mode)
        # Frozen native buffers (notably sparse identifiers) always use inference semantics.
        self.native.eval()
        return self

    @property
    def macro_work(self):
        return self.warm + 2*(self.pre+self.post)

    @property
    def serial_depth(self):
        return self.warm + (2 if self.arm=="serial" else 1)*(self.pre+self.post)

    @staticmethod
    def _batch(inputs):
        return {"inputs":inputs,"puzzle_identifiers":inputs.new_zeros(len(inputs))}

    def warm_start(self,inputs):
        batch = self._batch(inputs)
        state = self.adapter.initial(batch)
        if self.warm:
            for module in self._adaptations:
                module.enabled = False
            try:
                with torch.no_grad():
                    for _ in range(self.warm):
                        state,_ = self.adapter.step(state,batch)
            finally:
                for module in self._adaptations:
                    module.enabled = True
        return State(state.z_H.detach(),state.z_L.detach())

    def _steps(self,state,batch,n):
        for _ in range(n):
            state,logits = self.adapter.step(state,batch,differentiable=torch.is_grad_enabled())
        return state,logits

    def trainable_state(self):
        return {k:p.detach().cpu().clone() for k,p in self.named_parameters() if p.requires_grad}

    def load_trainable(self,state):
        expected = {k:p for k,p in self.named_parameters() if p.requires_grad}
        if set(state)!=set(expected):
            raise ValueError("Trainable checkpoint keys differ from the model arm")
        with torch.no_grad():
            for name,p in expected.items():
                if state[name].shape!=p.shape:
                    raise ValueError("Trainable parameter shape mismatch: "+name)
                p.copy_(state[name])

    def forward(self, inputs, intervention="aligned", donor_index=None, warm_state=None):
        if inputs.ndim!=2 or inputs.shape[1]!=self.adapter.config.seq_len:
            raise ValueError("Expected native token IDs [batch,sequence]")
        if intervention not in ("aligned","zero","donor","self"):
            raise ValueError("Unknown intervention")
        if (intervention=="donor") != (donor_index is not None):
            raise ValueError("Donor exchange requires donor_index and intervention='donor'")
        batch = len(inputs)
        lanes = 1 if self.arm=="serial" else 2
        start = self.warm_start(inputs) if warm_state is None else warm_state
        def private(tensor,offset):
            combined = tensor.detach().float()[:,None] + self.role[:lanes,offset][None,:,None,:]
            return combined.to(tensor.dtype).flatten(0,1)
        state = State(private(start.z_H,0), private(start.z_L,1))
        data = self._batch(inputs.repeat_interleave(lanes,dim=0))
        factor = 2 if self.arm=="serial" else 1
        state,before = self._steps(state,data,factor*self.pre)
        before = before.unflatten(0,(batch,lanes))
        high = state.z_H.unflatten(0,(batch,lanes))
        low = state.z_L.unflatten(0,(batch,lanes))
        # Empty messages mark arms that do not execute the intermediate pooling module.
        messages = low.new_empty((batch,lanes,0,self.width),dtype=torch.float32)
        write_norm = low.new_zeros((),dtype=torch.float32)
        if self.exchange is not None:
            mode = "self" if self.arm=="disabled" or intervention=="self" else "peer"
            if intervention=="zero":
                mode="zero"
            messages = self.exchange.summarize(high,low)
            delta = self.exchange.write(high,low,messages,mode=mode,donor_index=donor_index)
            changed = (low.float()+delta).to(low.dtype)
            write_norm = (changed.detach().float()-low.detach().float()).norm()
            state = State(state.z_H,changed.flatten(0,1))
        state,after = self._steps(state,data,factor*self.post)
        branch = after.unflatten(0,(batch,lanes)).float()
        if lanes==1:
            gate = branch.new_zeros((batch,1))
            choice = torch.zeros(batch,dtype=torch.long,device=inputs.device)
            answer = branch[:,0]
        else:
            # A single decision selects one complete terminal candidate, never cellwise fusion.
            pooled = torch.cat((state.z_H.float().mean(1),state.z_L.float().mean(1)),dim=-1)
            gate = self.selector(pooled).reshape(batch,lanes)
            choice = gate.argmax(-1)
            # Use the gathered branch exactly. Soft gate gradients train the decision
            # without blending logits on the observable forward path.
            answer = branch[torch.arange(batch,device=inputs.device),choice]
            if self.training and torch.is_grad_enabled():
                p = gate.softmax(-1)
                surrogate = (p[:,:,None,None]*branch.detach()).sum(1)
                answer = answer + (surrogate-surrogate.detach())
        return dict(logits=answer,branch_logits=branch,pre_logits=before.float(),choice=choice,
                    selector_logits=gate,messages=messages,write_norm=write_norm)
