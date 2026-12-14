"""A common policy network and explicit, pre-network information controls."""
from itertools import combinations

import torch
from torch import nn
import torch.nn.functional as F

ARMS = ("parent","leader","runner","add","unordered","impact","joint")
KEYS = ("hist","blank","sites","symbols","oldsite","stage")
# The 8 queries are indexed by site rank, then candidate rank within site.
ACTIONS = [[(2*i,2*i),(2*i+1,2*i+1)] for i in range(4)]
for i,j in combinations(range(4),2):
    for cross in range(2):
        ACTIONS.append([(2*i,2*j+cross),(2*i+1,2*j+1-cross)])


def views(a,b,arm,index):
    # One row per position and digit. Two equally weighted presentations per example.
    if arm=="parent":
        a,b = torch.zeros_like(a),torch.zeros_like(b)
    if arm=="leader":
        b = a
    if arm=="runner":
        a = b
    if arm=="add":
        return [(a,a),(b,b)]
    if arm=="unordered":
        a,b = torch.minimum(a,b),torch.maximum(a,b)
    if arm=="impact":
        u,v = a.abs().sum(-1,keepdim=True)*.5,b.abs().sum(-1,keepdim=True)*.5
        a,b = (u+v).expand_as(a),(4*u*v).expand_as(a)
    if arm=="cross":
        # Swap the association between different positions, preserving the unordered pair at each.
        j = torch.arange(81,device=a.device)
        flip = ((index[:,None]*214013+j*2531011+j.square()*13007)%65537<32768)[:,:,None]
        a,b = torch.where(flip,a,b),torch.where(flip,b,a)
    assert arm in (*ARMS,"cross")
    return [(a,b),(b,a)]


def encode(obs,arm,index=None):
    """Whitelist inputs. No archive, labels, solution counts or later candidates."""
    assert set(obs)==set(KEYS)
    h = obs["hist"].float()
    old,mid,now,l,r = h.unbind(1)
    n = len(h)
    rows = torch.arange(n,device=h.device)
    s = obs["sites"].long()
    d = obs["symbols"].flatten(1).long()
    site = s.repeat_interleave(2,dim=1)
    prev = obs["oldsite"][:,None]
    p = torch.arange(81,device=h.device)[None]
    selected = (p[:,:,None]==s[:,None,:]).any(2)
    marker = torch.stack((obs["blank"].float(),(p==prev).float(),selected.float(),
                          obs["stage"].float()[:,None].expand(-1,81)/3),-1)
    order = now.argsort(-1,descending=True)
    tag = F.one_hot(torch.arange(8,device=h.device),num_classes=8).float().expand(n,-1,-1)
    shared = (d[:,:,None]==d[:,None,:]).float()
    targets = []
    for a,b in views(l-mid,r-mid,arm,index):
        signed = torch.stack((old,mid,now,a,b),-1)
        local = signed.gather(2,order.unsqueeze(-1).expand(-1,-1,-1,5)).flatten(2)
        cells = torch.cat((local,marker),-1)
        specific = signed[rows[:,None],site,d]
        query = torch.cat((cells[rows[:,None],site],specific,tag,shared),-1)
        targets.append(torch.cat((F.pad(cells,(0,21)),query),1))
    return torch.stack(targets,1).contiguous()


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width,3*width)
        self.out = nn.Linear(width,width)
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*width),nn.GELU(),
                                nn.Linear(3*width,width))

    def forward(self,x):
        n,t,d = x.shape
        q,k,v = self.qkv(self.norm(x)).view(n,t,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        value = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,d)
        x = x+self.out(value)
        return x+self.ff(x)


class Chooser(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.input = nn.Linear(70,width)
        self.trunk = nn.Sequential(*[Block(width) for _ in range(3)],nn.LayerNorm(width))
        self.digit = nn.Linear(width,1)
        self.copy = nn.Sequential(nn.Linear(4*width,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.action = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,3))
        self.register_buffer("slots",torch.tensor(ACTIONS))

    def forward(self,features):
        n = len(features)
        state = self.trunk(self.input(features.flatten(0,1)))[:,81:]
        digit = self.digit(state).squeeze(-1)
        i,j = self.slots.flatten(0,1).unbind(1)
        left,right = state.index_select(1,i),state.index_select(1,j)
        lane = self.copy(torch.cat((left,right,left*right,(left-right).abs()),-1))
        a,b = lane.view(n*2,16,2,-1).unbind(2)
        score = self.action(torch.cat(((a+b)*.5,(a-b).abs()),-1))
        # Late additive control uses this same average, having seen just one probe per view.
        return score.float().view(n,2,16,3).mean(1),digit.float().view(n,2,8).mean(1)


def objective(output,y,truth):
    z,digit = output
    value = z.sigmoid()
    centered = value-value.mean(1,keepdim=True)-(y-y.mean(1,keepdim=True))
    orient = centered[:,4::2]-centered[:,5::2]
    calibrated = F.binary_cross_entropy_with_logits(z,y)
    auxiliary = F.binary_cross_entropy_with_logits(digit,truth)
    return centered.square().mean()+.25*orient.square().mean()+.1*calibrated+.10*auxiliary
