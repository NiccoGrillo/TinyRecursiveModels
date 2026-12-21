"""Frozen-team complementary training signal, exclusively for fitting."""
import math
import torch

if __package__:
    from .c5_bank import GROUPS
else:
    from c5_bank import GROUPS

STEPS = 3600
BATCH = 8
ARMS = ("private","full","standard")


def rate(t):
    if not 1<=t<=STEPS:
        raise ValueError("outside the frozen schedule")
    return .00035*min(1.,t/200)*(.55+.45*math.cos(math.pi*max(t-200,0)/(STEPS-200)))


def plan():
    rng=torch.Generator().manual_seed(317151)
    for step in range(1,STEPS+1):
        ids=torch.cat([sum(GROUPS[:i])+torch.randint(GROUPS[i],(n,),generator=rng)
                       for i,n in enumerate((4,2,2))])
        yield step,ids,torch.randint(2,(BATCH,),generator=rng),320000000+20*step


def sample(bank,ids,trial):
    device=bank["x"].device
    ix=ids.to(device)
    def take(name):
        a,b=[bank[name+str(j)][ix] for j in (0,1)]
        mask=trial.to(device).bool().reshape(len(ix),*([1]*(a.ndim-1)))
        return torch.where(mask,b,a)
    valid=take("valid")
    draws=torch.stack([bank["valid"+str(j)][ix].any(1) for j in (0,1)],1)
    return dict(x=bank["x"][ix],y=bank["y"][ix],grid=take("grid"),valid=valid,p=take("p"),
                miss=~valid.any(1),other_miss=~draws.gather(1,(1-trial.to(device))[:,None])[:,0])


@torch.no_grad()
def target(batch,pred,release,hit,reference_hit):
    grid=batch["grid"]
    choices=torch.cat((batch["y"][:,None],pred[:,None],release[:,None],grid),1).long()
    valid=torch.cat((torch.ones_like(hit[:,None]),hit[:,None],reference_hit[:,None],batch["valid"]),1)
    distance=(pred[:,None]!=choices).sum(-1)
    nearest=distance.masked_fill(~valid,grid.shape[-1]+1).argmin(1)
    return choices[torch.arange(len(grid),device=grid.device),nearest]


def weights(batch,arm):
    if arm not in ARMS:
        raise ValueError("unknown fitting condition")
    now=batch["miss"].float()
    if arm=="standard":
        return torch.ones_like(now)
    return 1.+12.*now+4.*batch["other_miss"].float()


def objective(out,goal,batch,arm):
    def nll(logp):
        return -logp.gather(-1,goal[...,None]).squeeze(-1).sum(-1)
    w=weights(batch,arm)
    end=nll(out.logp)
    loss=((end+.1*nll(out.intermediate))*w).sum()/w.sum()
    return loss,end.detach().mean()
