"""Training-label co-occurrence as a frozen prior, with no board geometry."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch

from .model import ARMS, PAIRS
from .train import HERE, PREV, sources, sha256

EXTRA = (*ARMS,"misaligned","local_parent")


def locked():
    return dict(sources(),**{k:sha256(HERE/k) for k in ("SHARED.md","affinity.py","shared.py","shared.slurm")})


def read_prior():
    """Only original, stage-one training solutions enter the fixed position maps."""
    meta = json.loads((PREV/"bank-cluster.json").read_text())
    indices,boards = [],[]
    root = Path(os.environ["PH_OLD"])
    for name,p in meta["raw"].items():
        assert sha256(root/name)==meta["hashes"][p]
        spec = json.loads((root/name).read_text())["parts"]["train"]
        path = (root/name).parent/"train.npz"
        assert sha256(path)==spec["sha"]
        with np.load(path,allow_pickle=False) as io:
            idx = io["index"]
            used = io["stage"]==1
            assert np.array_equal(np.sort(idx[used]),np.unique(idx))
            indices.append(idx[used])
            boards.append(io["answer"][used])
    ids = np.concatenate(indices).astype("<i8")
    assert len(np.unique(ids))==len(ids)==7279
    f,k = affinity(np.concatenate(boards))
    return f,k,dict(n=len(ids),indices=hashlib.sha256(ids.tobytes()).hexdigest(),
                    frequency=hashlib.sha256(f.tobytes()).hexdigest(),
                    maps=hashlib.sha256(k.tobytes()).hexdigest())


def affinity(answers):
    """For every pair estimate a common-digit rate using one neutral pseudo-observation."""
    n,m = answers.shape
    assert n>0 and m>1 and answers.min()>=0 and answers.max()<9
    counts = np.zeros((m,m),np.int64)
    for start in range(0,n,512):
        y = answers[start:start+512]
        counts += (y[:,:,None]==y[:,None,:]).sum(0)
    freq = (counts+1/9)/(n+1)
    off = 1.-np.eye(m)
    def norm(a,center=True):
        a = a*off
        if center:
            a = a-off*a.sum(1,keepdims=True)/(m-1)
        return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-10)
    lift = np.log(9*freq)
    centered = norm(lift)
    two = np.einsum("ij,jk->ik",centered,centered)
    maps = np.stack((norm(lift,False),centered,norm(two),off/(m-1)))
    return freq.astype("<f4"),maps.astype("<f4")


def position_maps(maps,arm):
    if arm!="misaligned":
        return maps
    indices = np.random.default_rng(15124).permutation(maps.shape[1])
    return maps[:,indices][:,:,indices].copy()


def view(arm):
    if arm=="misaligned":
        return "joint"
    if arm=="local_parent":
        return "local"
    return arm


def observe(data,arm):
    if arm!="local_parent":
        return data
    h = data["hist"].clone()
    h[:,3:] = h[:,1:2].expand(-1,2,-1,-1).clone()
    return dict(data,hist=h)


def frequency_rule(obs,rate):
    """Static reweighting of the two product scores using training frequencies."""
    sites = obs["sites"].long()
    d = obs["symbols"].long()
    r = torch.arange(len(d),device=d.device)[:,None,None]
    mass = obs["hist"][:,2].float()[r,sites[:,:,None],d]
    scores = []
    for i,j in PAIRS:
        f = rate[sites[:,i],sites[:,j]][:,None,None]
        same = d[:,i,:,None]==d[:,j,None,:]
        w = torch.where(same,9*f,9*(1-f)/8)
        x = w*mass[:,i,:,None]*mass[:,j,None,:]
        scores.append((x[:,0,0]+x[:,1,1])-(x[:,0,1]+x[:,1,0]))
    return torch.stack(scores,1)
