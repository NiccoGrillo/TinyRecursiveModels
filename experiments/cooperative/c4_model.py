"""One-read C4 writer. History tensors are ordered early, middle, late.

Supply recipient readings at steps 2,4,6. The caller retains clean x and
applies the selected field only at steps 7–18. This module owns no solver.
"""
import math
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention as attend

if __package__:
    from .controller import K, ROLES, sparse_strength, unit
    from .utility import choose
else:
    from controller import K, ROLES, sparse_strength, unit
    from utility import choose


class Writer(nn.Module):
    worker_dim = 32
    bank_dim = 8 * 32 + 6

    def __init__(self, d, v, shape):
        super().__init__()
        if len(shape) != 2 or min(shape) < 1 or math.prod(shape) < 2:
            raise ValueError("expected rectangular grid of at least two sites")
        self.length = math.prod(shape)
        self.site = nn.Parameter(torch.randn(self.length, 32) * .02)
        self.time = nn.Parameter(torch.randn(3, 32) * .02)
        self.worker = nn.Linear(3*d + 3*v + ROLES, 32)
        self.focus = nn.Linear(32, 8)
        self.query = nn.Parameter(torch.randn(8, 32) * .1)
        self.source = nn.Linear(v, 32)
        self.kv = nn.Linear(32, 64)
        self.code = nn.Linear(ROLES//K, 32, bias=False)
        self.aligned = nn.Linear(3*v, 32, bias=False)
        self.fuse = nn.Sequential(nn.Linear(96, 32), nn.SiLU())
        self.strength = nn.Linear(32, 2)
        self.field = nn.Linear(32, d, bias=False)

    def _read(self, observations, queries):
        tokens = self.source(observations.float()) + self.site[:, None] + self.time
        key, value = self.kv(tokens.tanh().flatten(-3, -2)).chunk(2, -1)
        return attend(queries.contiguous(), key.contiguous(), value.contiguous())

    def _encode(self, x, lag, z, own, donors, edges, roles, arm):
        b, k, length, _ = z.shape
        if k != K or length != self.length:
            raise ValueError("invalid worker count or grid length")
        context = torch.cat((unit(x.float())[:, None].expand_as(z), unit(z.float()),
                             unit(z.float())-unit(lag.float()), own.float().flatten(-2),
                             roles.float()[:, :, None].expand(-1,-1,length,-1)), -1)
        cells = (self.worker(context) + self.site).tanh()
        q = self.query + self.focus(cells).transpose(-1,-2).softmax(-1) @ cells
        private = self._read(own, q)
        if arm == "private":
            records = own[:, :, None].expand(-1,-1,K,-1,-1,-1)
            peer = private[:, :, None].expand(-1,-1,K,-1,-1)
        elif arm in ("linked", "single", "endpoint"):
            records = donors if arm != "endpoint" else donors[..., -1:, :].expand_as(donors)
            # All worker queries for one donor share the same source keys/values.
            queries = q.flatten(1,2)[:,None].expand(-1,K,-1,-1)
            peer = self._read(records, queries).reshape(b,K,K,8,32).transpose(1,2)
            if arm == "single":
                rows = torch.arange(b, device=z.device)[:, None]
                records = records[rows, edges[..., 0]][:, :, None].expand(-1,-1,K,-1,-1,-1)
                idx = edges[...,0,None,None,None].expand(b,K,1,8,32)
                peer = peer.gather(2,idx).expand(-1,-1,K,-1,-1)
            else:
                records = records[:, None].expand(-1,K,-1,-1,-1,-1)
        else:
            raise ValueError("unknown evidence arm")
        # Assign exchangeable codes in the supplied cycle order. Relabeling
        # donors must also relabel edges, just as in the C3 caller.
        order = edges[...,0].argsort(1)
        codes = self.code(roles.float().reshape(b,K,K,-1))
        codes = codes.gather(2,order[:,None,:,None].expand_as(codes))
        banks = torch.cat((torch.zeros_like(private[:,:,None]),private[:,:,None],
                           peer + .05*codes.tanh()[:,:,:,None]),2)
        return cells, q.mean(-2), banks, records

    @staticmethod
    def _router_banks(banks, records, own):
        # Mean and maximum site total variation for each of the three snapshots.
        distance = (.5*(records.float()-own.float()[:,:,None]).abs().sum(-1)).clamp_max(1)
        stats = torch.cat((distance.mean(-2), distance.amax(-2)), -1)
        zeros = torch.zeros_like(stats[:,:,:2])
        return torch.cat((banks.flatten(-2), torch.cat((zeros,stats),2)), -1)

    def summaries(self, x, lag, z, own, donors, edges, roles, arm="linked"):
        _, worker, banks, records = self._encode(x,lag,z,own,donors,edges,roles,arm)
        return worker,self._router_banks(banks,records,own)

    def _write(self,x,cells,banks,records,own,actions):
        if actions.dtype != torch.long or actions.shape != cells.shape[:2]:
            raise ValueError("expected a long action per worker")
        selected = banks.gather(2,actions[...,None,None,None].expand(*actions.shape,1,8,32)).squeeze(2)
        index = (actions-2).clamp_min(0)[...,None,None,None,None]
        history = records.gather(2,index.expand(*actions.shape,1,*own.shape[2:])).squeeze(2)
        diff = (history.float()-own.float()) * (actions>=2)[...,None,None,None]
        early, middle, late = diff.unbind(-2)
        aligned = self.aligned(torch.cat((late, middle-early, late-middle), -1))
        local = self.fuse(torch.cat((cells,attend(cells,selected,selected),aligned), -1))
        priority,amp = self.strength(local).float().unbind(-1)
        weight = sparse_strength(priority,amp) * actions.ne(0)[...,None]
        rms = x.float().square().mean(-1).sqrt()[:,None]
        return unit(self.field(local).float())*(weight*rms)[...,None]

    def forward(self,x,lag,z,own,donors,edges,roles,actions,arm="linked"):
        cells,_,banks,records = self._encode(x,lag,z,own,donors,edges,roles,arm)
        return self._write(x,cells,banks,records,own,actions)

    def deploy(self,router,x,lag,z,own,donors,edges,roles,arm="linked"):
        cells,worker,banks,records = self._encode(x,lag,z,own,donors,edges,roles,arm)
        scores = router(worker.flatten(0,1),self._router_banks(banks,records,own).flatten(0,1))
        actions = choose(scores).reshape(worker.shape[:2])
        return self._write(x,cells,banks,records,own,actions),actions
