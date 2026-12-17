"""Frozen readers and matched private edits. This interface has no labels."""
import json
import os
from pathlib import Path
import numpy as np
import torch

from experiments.decision_stability.model import sha256
from experiments.clocked_trials.trial import shortlist
from experiments.symbol_pairing.model import KEYS, PAIRS, Reader, cheap
from experiments.symbol_pairing.train import inputs, predict
from experiments.symbol_pairing.affinity import observe, view, locked

HERE = Path(__file__).parent
PREVIOUS = HERE.parent/"symbol_pairing"
SEEDS = (17,47,83)
FITTED = ("add","first","parent","local_parent")
SITES = ("left","right","split","opposite","products","capped")
TIMED = ("repeat","single",*(f"add-{s}" for s in SEEDS))
CONTROL = ("repeat","current","mixture",*(f"{k}-{s}" for k in (*FITTED,*SITES) for s in SEEDS))


def models():
    ledger = json.loads((PREVIOUS/"evidence/shared-cluster.json").read_text())
    root = Path(os.environ["PH_TRAIN"])
    result = {}
    for seed,(path,name) in zip(SEEDS,ledger["raw"].items(),strict=True):
        assert sha256(root/path)==ledger["hashes"][name]
        meta = json.loads((root/path).read_text())
        assert meta["seed"]==seed and meta["sources"]==locked()
        for arm in FITTED:
            f = (root/path).parent/(arm+".pt")
            assert sha256(f)==meta["models"][arm]["sha"]
            net = Reader().cuda().eval()
            net.load_state_dict(torch.load(f,map_location="cuda",weights_only=True))
            result[f"{arm}-{seed}"] = net
    return result


def short(x,p):
    sites,order = shortlist(x,p)
    rows = torch.arange(len(x),device=x.device)
    return sites,order[rows[:,None],sites,:2]


def ordinary(x,p,lane):
    sites,digits = short(x,p)
    q = digits[:,0] if lane is None else digits[:,0,lane:lane+1]
    result = x[:,None].expand(-1,q.shape[1],-1).clone()
    result.scatter_(2,sites[:,0,None,None].expand(-1,q.shape[1],1),(q[:,:,None]+2).to(x.dtype))
    return result,sites[:,0]


def products(obs,k):
    """Scores, ordered by pair then orientation. Two-site action IDs start at four."""
    loc,d = obs["sites"],obs["symbols"]
    idx = torch.arange(len(loc),device=loc.device)
    vals = obs["hist"][:,k].float()[idx[:,None],loc].gather(-1,d)
    return torch.stack([torch.stack(((vals[:,i]*vals[:,j]).sum(1),
                      (vals[:,i]*vals[:,j].flip(1)).sum(1)),1) for i,j in PAIRS],1)


def learned(logits):
    hit,positive = logits.sigmoid().unbind(-1)
    scores = torch.stack((hit*positive,hit*(1-positive)),2)
    return scores.flatten(1).argmax(1)+4


def ablate(action,kind,mix):
    j = (action-4)//2
    ij = torch.as_tensor(PAIRS,device=action.device)[j]
    if kind=="left":
        return ij[:,0]
    if kind=="right":
        return ij[:,1]
    if kind=="split":
        return 16+j
    if kind=="opposite":
        return action^1
    if kind=="products":
        selected = mix[torch.arange(len(action),device=j.device),j]
        return 4+2*j+(selected<0).long()
    assert kind=="capped"
    return action


def edit(x,sites,digits,a):
    # 0..3 one site, 4..15 two sites, 16..21 one distinct leader per copy.
    row = torch.arange(len(x),device=x.device)
    j = torch.where(a>=16,a-16,((a-4)//2).clamp(min=0))
    i,k = torch.as_tensor(PAIRS,device=x.device)[j].unbind(1)
    i = torch.where(a<4,a,i)
    first,second = x.clone(),x.clone()
    left,right = sites[row,i],sites[row,k]
    first[row,left] = (2+digits[row,i,0]).to(x.dtype)
    cross = a%2
    # In a split the second copy only supplies the leader at the right site.
    two = (a>=4)&(a<16)
    first[row,right] = torch.where(two,(2+digits[row,k,cross]).to(x.dtype),first[row,right])
    second[row,left] = torch.where(a<16,(2+digits[row,i,1]).to(x.dtype),second[row,left])
    b = torch.where(a>=16,0,1-cross)
    second[row,right] = torch.where(a>=4,(2+digits[row,k,b]).to(x.dtype),second[row,right])
    return torch.stack((first,second),1)


def choose(x,p,history,pivot,arms,nets):
    sites,digits = short(x,p)
    obs = dict(hist=history.half(),blank=x==1,sites=sites,symbols=digits,
               oldsite=pivot,stage=torch.ones_like(pivot))
    assert set(obs)==set(KEYS)
    decisions = {}
    if "repeat" in arms:
        decisions["repeat"] = torch.zeros_like(pivot)
    if "current" in arms:
        decisions["current"] = 4+products(obs,2).flatten(1).argmax(1)
    if "mixture" in arms:
        mix = .5*(products(obs,3)+products(obs,4))
        decisions["mixture"] = 4+mix.flatten(1).argmax(1)
        signs = cheap(obs)["mixture"]
    for name in arms:
        if name in decisions:
            continue
        arm,seed = name.split("-")
        if arm in SITES:
            decisions[name] = ablate(decisions["add-"+seed],arm,signs)
        else:
            features,_ = inputs(observe(obs,arm),view(arm),15123)
            logits,_ = predict(nets[name],features)
            assert torch.isfinite(logits).all()
            decisions[name] = learned(logits)
    return sites,digits,torch.stack([decisions[name] for name in arms])
