"""Fixed-row intervention at the second funded decision, separate from deployment."""
import numpy as np
import torch

from experiments.adaptive_depth.roll import prefix,observe,N
from experiments.adaptive_depth.schedule import choose_pool
from .trial import hypotheses,shortlist,choice,difference


@torch.inference_mode()
def audit(model,x,y):
    b,_,_,s,p,c,g,stopped = prefix(model,x)
    inputs = b["inputs"]
    best,grid = c.clone(),g.clone()
    seen = [g]
    budget = np.array([640])
    active = ~stopped.cpu().numpy()
    def funded():
        return choose_pool(active,c.cpu().numpy(),budget,4)
    def accept(z):
        nonlocal best,grid
        pp,score,out = observe(z,inputs)
        grid = torch.where((score>best)[:,None],out,grid)
        best = torch.maximum(best,score)
        seen.append(out)
        return pp,score

    # Every candidate is evaluated at full width. Only the baseline trajectory
    # determines eligibility. No candidate accuracy is known at this point.
    got = funded()
    edit,pivot,_ = hypotheses(inputs,p,None,None,"pair",0,None)
    children = []
    for lane in range(2):
        child,_ = model.step(s,dict(b,inputs=edit[:,lane]))
        _,z = model.step(child,b)
        children.append(accept(z)[0])
    active = got & (best.cpu().numpy()<.98)
    got = funded()
    for i in range(4):
        s,z = model.step(s,b)
        p,c = accept(z)
        if i==1:
            before = p
    active = got & (best.cpu().numpy()<.98)
    eligible = funded()
    sites,_ = shortlist(inputs,p,pivot)
    response = choice(sites,difference(*children))
    motion = choice(sites,difference(p,before))
    possible = []
    for rank in range(4):
        edit,_,_ = hypotheses(inputs,p,pivot,None,"avoid",1,None,rank_override=rank)
        value,answer = best.clone(),grid.clone()
        for lane in range(2):
            child,_ = model.step(s,dict(b,inputs=edit[:,lane]))
            _,z = model.step(child,b)
            _,score,out = observe(z,inputs)
            answer = torch.where((score>value)[:,None],out,answer)
            value = torch.maximum(value,score)
        possible.append(answer)
    # Label-defined diagnostic, never used for allocation or timing.
    truth = torch.as_tensor(y,device="cuda")
    prior = (torch.stack(seen,1)==truth[:,None]).all(-1).any(1)
    results = (torch.stack(possible,1)==truth[:,None]).sum(-1)
    return dict(funded=eligible.tolist(),prior=prior.cpu().tolist(),result=results.cpu().tolist(),
               response=response.cpu().tolist(),motion=motion.cpu().tolist())
