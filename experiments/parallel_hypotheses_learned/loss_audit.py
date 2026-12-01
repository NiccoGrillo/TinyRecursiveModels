"""Compare adaptation and pretraining gradients on fixed calibration logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, sha
from models.losses import stablemax_cross_entropy


def main():
    p = argparse.ArgumentParser()
    for key in ("weights","config","data","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    model = load_adapter(a.weights,a.config,torch.device("cpu"))
    with np.load(a.data) as data:
        x = torch.as_tensor(data["cal_x"][:32],dtype=torch.long)
        y = torch.as_tensor(data["cal_y"][:32],dtype=torch.long)
    logits = []
    with torch.no_grad():
        for block in x.split(4):
            b = batch_for(block)
            s = model.initial(b)
            for _ in range(10):
                s,z = model.step(s,b)
            logits.append(z.float())
    z = torch.cat(logits)[x==1].requires_grad_()
    gold = y[x==1]
    soft = F.cross_entropy(z,gold)
    stable = stablemax_cross_entropy(z,gold).mean()
    g1,g2 = [torch.autograd.grad(v,z)[0].flatten() for v in (soft,stable)]
    record = dict(calibration_parents=len(x), blanks=len(gold),native_steps=10,device="cpu",
                  weights_sha=sha(a.weights),config_sha=sha(a.config),data_sha=sha(a.data),
                  blank_accuracy=float((z.argmax(-1)==gold).float().mean()),
                  softmax_ce=soft.item(),stablemax_ce=stable.item(),
                  logit_gradient_cosine=F.cosine_similarity(g1,g2,dim=0).item(),
                  soft_to_stable_logit_gradient_norm=float(g1.norm()/g2.norm()))
    a.out.write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    main()
