"""Full-information counterfactual targets and matched GPU value fits."""
import json
from time import perf_counter
import numpy as np
import torch
from torch import nn

from experiments.decision_stability.model import sha256
from .roll import HERE, DEPTHS, atomic, metadata, parse

SEEDS = (17,43,107)
CUTS = np.array([.50,.60,.70,.80,.90,.95,.98])
EXIT = .98


def targets(data):
    """Eligible no-detour parent states. Future outputs are target-only."""
    c,pc = data["c"],data["pc"]
    solved = data["counts"]==81
    child = data["pcounts"]==81
    active = ~data["exit"]
    y = np.zeros((len(c),len(DEPTHS),2))
    valid = np.zeros(y.shape[:2],dtype=bool)
    ids = np.arange(len(c))
    for j in range(len(DEPTHS)):
        first = 4*j
        idx = c[:,:first+1].argmax(1)
        conf = c[ids,idx]
        good = solved[ids,idx]
        if j:
            active = active & (conf<EXIT)
        valid[:,j] = active
        length = min(3,len(DEPTHS)-j)
        for option in (0,1):
            score, exact = conf.copy(),good.copy()
            open_ = np.ones(len(c),bool)
            for h in range(length):
                if option==1 and h==0:
                    pool,ok = pc[:,j,:2],child[:,j,:2]
                else:
                    t = first+4*(h-option)+1
                    pool,ok = c[:,t:t+4],solved[:,t:t+4]
                win = pool.argmax(1)
                improves = open_ & (pool[ids,win]>score)
                score = np.where(improves,pool[ids,win],score)
                exact = np.where(improves,ok[ids,win],exact)
                open_ &= score<EXIT
                y[:,j,option] += exact/length
    which = np.nonzero(valid)
    return data["features"][valid],y[valid].astype(np.float32),which[1]


def simple(x,y,stage):
    bins = np.digitize(x[:,0],CUTS)
    depth,groups = [],[]
    for j in range(6):
        current = stage==j
        average = y[current].mean(0) if current.any() else y.mean(0)
        depth.append(average)
        groups.append([(y[current&(bins==b)].sum(0)+10*average)/
                       (int((current&(bins==b)).sum())+10) for b in range(len(CUTS)+1)])
    return np.array(depth).tolist(),np.array(groups).tolist()


class Value(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("center",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x):
        return self.net(((x-self.center)/self.scale).clamp(-8,8)).sigmoid()


def loss(yhat,y):
    err = yhat-y
    return err.square().mean()+(err[:,1]-err[:,0]).square().mean()


def train(data,cal,seed):
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed+1315)
    x,y = data
    model = Value(x.shape[-1]).cuda()
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.01))
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    history, best = [],float("inf")
    for step in range(1,513):
        i = torch.randint(len(x),(128,),device="cuda",generator=gen)
        objective = loss(model(x[i]),y[i])
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if step==1:
            initial_grad = float(norm)
            assert initial_grad>0
        opt.step()
        if step%64==0:
            with torch.no_grad():
                estimate = model(cal[0])
                error = float(loss(estimate,cal[1]))
                history.append(dict(step=step,error=error,train=float(objective.detach()),
                                    probes=int((estimate[:,1]>estimate[:,0]).sum())))
                if error<best:
                    best,chosen = error,step
                    state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
    return state,dict(seed=seed,chosen=chosen,curve=history,initial_gradient=initial_grad,
                      trainable=sum(p.numel() for p in model.parameters()))


def restore(folder):
    meta = json.loads((folder/"fit.json").read_text())
    path = folder/"weights.pt"
    assert sha256(path)==meta["checkpoint"] and sha256(__file__)==meta["fit"]
    states = torch.load(path,weights_only=True,map_location="cpu")
    models = {}
    for seed,values in states.items():
        net = Value(len(values["center"]))
        net.load_state_dict(values)
        models[seed] = net.eval()
    return meta,models


@torch.no_grad()
def estimates(features,meta,models):
    """Only observed features enter the controller."""
    stage = np.rint((30*features[...,-1]-6)/4).astype(int).clip(0,5)
    bins = np.digitize(features[...,0],CUTS)
    x = torch.tensor(features)
    out = {str(seed):v(x).numpy() for seed,v in models.items()}
    out["depth"] = np.asarray(meta["depth"])[stage]
    out["bin"] = np.asarray(meta["bins"])[stage,bins]
    return out


def main():
    args = parse()
    record = json.loads((args.fit/"bank.json").read_text())
    assert all(record[k]==v for k,v in metadata(args).items())
    begin = perf_counter()
    sets,stats = {},{}
    for key in ("train","cal"):
        path = args.fit/(key+".npz")
        assert sha256(path)==record[key]["sha"]
        with np.load(path,allow_pickle=False) as data:
            x,y,j = targets(data)
        sets[key] = tuple(torch.tensor(a,device="cuda") for a in (x,y))
        stats[key] = dict(rows=len(x),by_stage=np.bincount(j,minlength=6).tolist(),
                          differing=int((abs(y[:,0]-y[:,1])>1.e-6).sum()))
        if key=="train":
            depth,bins = simple(x,y,j)
    states,report = {},{}
    for seed in SEEDS:
        states[seed],report[seed] = train(sets["train"],sets["cal"],seed)
        print("fit",seed,report[seed]["chosen"],flush=True)
    file = args.out/"weights.pt"
    torch.save(states,file)
    atomic(args.out/"fit.json",dict(bank=sha256(args.fit/"bank.json"),data=record,
         fit=sha256(__file__),stats=stats,depth=depth,bins=bins,seeds=report,checkpoint=sha256(file),
         seconds=perf_counter()-begin,peak_cuda=torch.cuda.max_memory_allocated()))
    print("locked",stats)


if __name__=="__main__":
    main()
