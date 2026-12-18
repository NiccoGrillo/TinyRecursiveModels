"""Matched one-snapshot controls. Only use the existing training and calibration banks."""
import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import atomic
from experiments.symbol_pairing.affinity import affinity
from .bank import flags, sources
from .model import observations, SEEDS
from .train import fit, read_banks, signature, tensors, TRAIN_FILES

ARMS = ("repeat","power")
FILES = (*TRAIN_FILES,"CONTROL.md","snapshot.py","control.slurm")


def snapshot(p,kind):
    """Provide one observation only. The last two slots are unread by parent."""
    if kind=="repeat":
        return p[:,None].expand(-1,5,-1,-1)
    if kind!="power":
        raise ValueError(kind)
    mass = p.sum(-1,keepdim=True)
    def scaled(v):
        return v/v.sum(-1,keepdim=True).clamp_min(1.e-30)*mass
    root = p.sqrt()
    return torch.stack((scaled(root),scaled(p*root),p,p,p),1)


def transform(data,kind):
    x,h,y = data
    safe = snapshot(h[:,2],kind)
    poison = torch.full_like(h[:32],torch.nan)
    poison[:,2] = h[:32,2]
    a = observations(x[:32],safe[:32],"parent")
    b = observations(x[:32],snapshot(poison[:,2],kind),"parent")
    assert torch.equal(a,b) and torch.isfinite(a).all()
    assert torch.equal(a[:,0],a[:,1])==(kind=="repeat")
    return x,safe,y


def main():
    a = arguments()
    seed = SEEDS[a.mode]
    train = read_banks(a.out.parent,"train")
    cal = read_banks(a.out.parent,"cal")
    freq,maps = affinity(train["y"]-2)
    mask = tuple(torch.as_tensor(v,device="cuda")
                 for v in (flags(cal)[0],cal["confidence"]<.98))
    tr,va = tensors(train),tensors(cal)
    report = dict(seed=seed,mode=a.mode,models={},sources=sources(FILES),
                  frequency=signature(freq),maps=signature(maps),
                  indices=signature(train["index"]),device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__))
    for k in np.random.default_rng(seed+86).permutation(ARMS).tolist():
        report["models"][k] = fit(a,transform(tr,k),transform(va,k),mask,maps,seed,"parent")
        (a.out/"parent.pt").rename(a.out/(k+".pt"))
        report.update(peak_cuda=torch.cuda.max_memory_allocated())
        atomic(a.out/"snapshot.json",report)
        print(k,report["models"][k]["selected"],flush=True)


if __name__=="__main__":
    main()
