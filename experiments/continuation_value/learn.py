"""Full-information training of a shared continuation-value estimator."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.decision_stability.model import sha256
from .roll import HERE, sources

SEEDS = (17,43,107)
ARMS = ("joint","independent","prefix","incumbent")
OBSERVATIONS = ("x","pivot","pair","p4","p6","p7","p8")


def load(cache, name):
    record = json.loads((cache/(name+"-roll.json")).read_text())
    path = cache/(name+"-roll.npz")
    if record["cache"] != sha256(path) or record["sources"] != sources():
        raise ValueError("Unrecognized rollout or protocol")
    with np.load(path,allow_pickle=False) as t:
        ids = t["ids"].tolist()
        arrays = {k:torch.from_numpy(t[k]) for k in t.files if k!="ids"}
    return record,ids,arrays


def records(data, arm, cross=False):
    """Features receive neither grid labels nor future confidence, rewards or IDs."""
    x,pivot,pair,p4,p6,p7,p8 = (data[k] for k in OBSERVATIONS)
    n = len(x)
    row = torch.arange(n)
    pos = torch.arange(x.shape[-1])[None,:] == pivot[:,None]
    allowed = (x==1)
    original = torch.tensor([1.,0.,0.])[None,:,None].expand(n,-1,81)
    p = p6[:,None].expand(-1,3,-1,-1)
    prev = p4[:,None].expand_as(p)
    # The unmodified lane has no assigned digit. Its value features use the
    # parent's top candidate at the pivot, with a separate indicator for identity.
    parent_digit = p6[row,pivot].argmax(-1, keepdim=True)
    proposed = torch.cat((parent_digit,pair-2),1)
    if arm=="prefix":
        p7,p8 = prev,p
    elif cross:
        p7,p8 = (torch.where(pos[:,None,:,None], q, q[:,[0,2,1]]) for q in (p7,p8))

    def gather(q,index):
        return q.gather(-1,index[...,None]).squeeze(-1)
    def candidate(q):
        return gather(q,proposed[:,:,None].expand(-1,-1,81))
    def distance(a,b):
        return (a-b).abs().sum(-1)
    def compare(a,b):
        return (a.argmax(-1)!=b.argmax(-1)).float()
    def summary(q):
        top = q.topk(2,-1).values
        return [top[...,0], top[...,1], top[...,0]-top[...,1],
                (q*q).sum(-1), candidate(q), -(q*q.clamp_min(1.e-7).log()).sum(-1)]
    def interaction(q,base):
        return [distance(q,base),compare(q,base), (q*base).sum(-1),
                gather(base,q.argmax(-1)), gather(q,base.argmax(-1))]
    if arm == "joint":
        a,b = (p7.mean(1,keepdim=True).expand_as(p), p8.mean(1,keepdim=True).expand_as(p))
    else:
        a,b = prev,p7
    # Independent state summaries and prediction of the incumbent threshold
    # are distinct controls. Preserve capacity and chronological availability.
    conf = (p8.amax(-1)*allowed[:,None]).sum(-1)/allowed.sum(1,keepdim=True)
    if arm in ("joint","incumbent"):
        winner = conf.argmax(1)
        saved = p8[row,winner][:,None].expand_as(p)
        threshold = conf.amax(1,keepdim=True).expand_as(conf)
        won = torch.arange(3)[None,:] == winner[:,None]
    else:
        saved,threshold,won = p8,conf,torch.ones_like(conf,dtype=torch.bool)
    values = [original, pos[:,None].expand_as(original).float(),
              *summary(prev),*summary(p),*summary(p7),*summary(p8),
              *interaction(p,prev),*interaction(p7,p),*interaction(p8,p),
              *interaction(p8,p7),*interaction(p7,a),*interaction(p8,b),
              *interaction(p8,saved),threshold[:,:,None].expand_as(original),
              won[:,:,None].float().expand_as(original)]
    features = torch.stack(values,-1)
    # Whole-record permutations move the pivot flag and the private record together.
    return features, allowed


class Allocator(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("center",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.encoder = nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.value = nn.Sequential(nn.Linear(32*3,32),nn.SiLU(),nn.Linear(32,2))

    def normalize(self,features,allowed):
        v = features[allowed[:,None,:].expand_as(features[...,0])]
        self.center.copy_(v.mean(0))
        self.scale.copy_(v.std(0).clamp_min(.02))

    def forward(self,features,allowed):
        v = self.encoder(((features-self.center)/self.scale).clamp(-8,8))
        mask = allowed[:,None,:,None]
        mean = (v*mask).sum(2)/mask.sum(2)
        maximum = v.masked_fill(~mask,-torch.inf).amax(2)
        pivot = (v*features[...,1,None]).sum(2)
        out = self.value(torch.cat((mean,maximum,pivot),-1))
        return out[...,0], out[...,1]


def objective(scores,aux,counts):
    solved = (counts==81).float()
    gap = scores[:,:,None]-scores[:,None,:]
    decisive = solved[:,:,None]*(1-solved[:,None,:])
    rank = (F.softplus(-gap)*decisive).sum()/decisive.sum().clamp_min(1)
    return F.binary_cross_entropy_with_logits(scores,solved)+rank+\
        .2*F.mse_loss(aux.sigmoid(),counts.float()/81)


def fit(train,cal,seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+1312)
    net = Allocator(train[0].shape[-1])
    net.normalize(*train[:2])
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    best = None
    curve = []
    for step in range(1,513):
        i = torch.randint(len(train[0]),(32,),generator=gen)
        values = net(train[0][i], train[1][i])
        loss = objective(*values,train[2][i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if step==1:
            initial_grad = norm.item()
        opt.step()
        if step%64==0:
            with torch.no_grad():
                scores,aux = net(*cal[:2])
                solves = int((cal[2].gather(1,scores.argmax(1,keepdim=True))==81).sum())
                error = float(objective(scores,aux,cal[2]))
                curve.append(dict(step=step,solves=solves,loss=error))
                rank = (solves,-error)
                if best is None or rank>best:
                    best = rank
                    chosen = step
                    weights = {k:v.clone() for k,v in net.state_dict().items()}
    report = dict(step=chosen,curve=curve,initial_grad=initial_grad,seed=seed,
                  parameters=sum(p.numel() for p in net.parameters()))
    return weights,report


def restore(cache):
    saved = json.loads((cache/"fit.json").read_text())
    assert saved["weights"] == sha256(cache/"policy.pt") and saved["learn"] == sha256(__file__)
    models = {}
    for key,state in torch.load(cache/"policy.pt",map_location="cpu",weights_only=True).items():
        model = Allocator(len(state["center"]))
        model.load_state_dict(state)
        models[key] = model.eval()
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    origin, train_ids, train = load(args.cache,"train")
    check, cal_ids, cal = load(args.cache,"cal")
    test_ids = json.loads((HERE/"cohort.json").read_text())["ids"]
    assert len(set(train_ids+cal_ids+test_ids)) == 4096+256+1024
    start = perf_counter()
    reports,weights = {},{}
    for arm in ARMS:
        a = (*records(train,arm),train["options"])
        b = (*records(cal,arm),cal["options"])
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            weights[key],reports[key] = fit(a,b,seed)
            print(key,reports[key]["step"],flush=True)
    file = args.cache/"policy.pt"
    torch.save(weights,file)
    result = dict(fits=reports, sources=sources(), learn=sha256(__file__),weights=sha256(file),
                  train=origin, cal=check, seconds=perf_counter()-start,device="cpu",
                  informative_parents={k:int(((v["options"]==81).sum(-1).remainder(3)!=0).sum())
                                       for k,v in (("train",train),("cal",cal))})
    (args.cache/"fit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("locked",result["informative_parents"],flush=True)


if __name__=="__main__":
    main()
