"""Frozen-feature C4 router training and sampling. No models are fitted at import."""
import math
import torch
from torch import nn

if __package__:
    from . import utility, joint_credit
else:
    import utility, joint_credit


SEED = 17
STEPS = 3200
RESERVED = 8192
BATCH = 4
BLOCK = 8
EPOCHS = 24


def rate(t):
    if not 1 <= t <= STEPS:
        raise ValueError("outside the writer schedule")
    return .0005 * min(1.,t/200) * (.55+.45*math.cos(math.pi*max(0,t-200)/(STEPS-200)))


def split(valid):
    """Cache indices are relative to training layout 16,384. No sibling crosses a split."""
    empty = ~valid.cpu().any(-1)
    mixed = ~empty & ~valid.cpu().all(-1)
    masks = (empty,mixed,~(empty|mixed))
    gen = torch.Generator().manual_seed(401700)
    def pick(mask, n, fitting):
        ids = torch.where(mask)[0]
        ids = ids[ids>=RESERVED] if fitting else ids[ids<RESERVED]
        if len(ids)<n:
            raise ValueError("not enough layouts for the fixed C4 sample")
        return ids[torch.randperm(len(ids),generator=gen)[:n]]
    # Writer and router learn on the same fit split, under disjoint noise.
    rows = torch.cat([pick(m,n,True) for m,n in zip(masks,(1024,512,512),strict=True)])
    train = rows[torch.randperm(len(rows),generator=gen)]
    return dict(train=train,failed=pick(empty,280,False),mixed=pick(mixed,280,False),
                natural=torch.arange(256))


def warm_actions(step, device):
    gen = torch.Generator().manual_seed(402000+step)
    actions = torch.randint(0,6,(BATCH,4),generator=gen)
    # Off is legitimate, but each batch must exercise a donor and private field.
    flat = actions.view(-1)
    ids = torch.randperm(flat.numel(),generator=gen)
    flat[ids[0]],flat[ids[1]] = 1,2+step%4
    return actions.to(device)


def warm_loss(out, goal, valid, actions):
    """End-task credit for a randomly chosen write, with a step-18 gradient."""
    def nll(logp):
        return -logp.gather(-1,goal.long().unsqueeze(-1)).squeeze(-1).sum(-1)
    terminal = nll(out.logp)
    weights = (actions!=0).float()*torch.where(valid,.25,1.)
    loss = ((terminal+.15*nll(out.intermediate))*weights).sum()/weights.sum().clamp_min(1.)
    return loss, terminal.detach().mean()


class Policy(utility.UtilityRouter):
    """The third output is a training-only worker success auxiliary."""
    def __init__(self, worker, bank):
        super().__init__(worker,bank,width=96)
        self.score[-1] = nn.Linear(96,3)
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        for key,d in (("x",worker),("a",bank)):
            self.register_buffer(key+"_mean",torch.zeros(d))
            self.register_buffer(key+"_scale",torch.ones(d))

    @torch.no_grad()
    def calibrate(self,x,a):
        for v,mean,scale in ((x,self.x_mean,self.x_scale),(a,self.a_mean,self.a_scale)):
            flat = v.reshape(-1,v.size(-1)).float()
            mean.copy_(flat.mean(0))
            scale.copy_(flat.std(0,unbiased=False).clamp_min(.02))

    def predict_all(self,x,a):
        return super().forward(((x-self.x_mean)/self.x_scale).clamp(-8,8),
                               ((a-self.a_mean)/self.a_scale).clamp(-8,8))

    def forward(self,x,a):
        return self.predict_all(x,a)[...,:2]


def labels(tables,workers,peers=None):
    """[B,D,6,6,6,6,2] and [B,D,4,6]. Keep independent noise tied to its layout."""
    values = []
    for t in tables.unbind(1):
        gain,_ = joint_credit.contrasts(t)
        if peers is not None:
            gain = .5*(gain+joint_credit.conditional(t,peers))
        values.append(gain)
    delta = (workers.float()-workers[:,:,:,1:2].float()).mean(1)
    return torch.cat((torch.stack(values,1).mean(1),delta[...,None]),-1)


def fit(x,a,target,indices,epochs=EPOCHS):
    """One feature-only fit. Uniform layout weights retain the prevalence of ties."""
    if not x.is_cuda or not torch.cuda.is_available():
        raise RuntimeError("C4 fits are restricted to Isambard")
    import os
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("need a Slurm allocation")
    torch.manual_seed(405017)
    net = Policy(x.size(-1),a.size(-1)).to(x.device)
    net.calibrate(x[indices],a[indices])
    opt = torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01,fused=True)
    coef = x.new_tensor([1.,.5,.15])
    trace = []
    rng = torch.Generator(device=x.device).manual_seed(406017)
    for e in range(epochs):
        loss_sum = torch.zeros(3,device=x.device)
        opt.param_groups[0]["lr"] = .001*(.55+.45*math.cos(math.pi*e/(epochs-1)))
        order = indices[torch.randperm(len(indices),generator=rng,device=x.device)]
        for idx in order.split(64):
            opt.zero_grad(set_to_none=True)
            out = net.predict_all(x[idx].flatten(0,1),a[idx].flatten(0,1))
            err = (out-target[idx].flatten(0,1)).square().mean((0,1))
            (err*coef).sum().backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss_sum += len(idx)*err.detach()
        trace.append((loss_sum/len(indices)).tolist())
    return net.eval().requires_grad_(False),trace


def learn(data):
    x,a,t,w = (data[k] for k in ("x","a","table","worker"))
    ids = torch.arange(len(x),device=x.device)
    target = labels(t,w)
    peers = torch.empty(x.shape[:2],dtype=torch.long,device=x.device)
    folds = []
    for i in range(2):
        test = ids[ids%2==i]
        net,history = fit(x,a,target,ids[ids%2!=i])
        peers[test] = utility.choose(net(x[test].flatten(0,1),a[test].flatten(0,1))).view(-1,4)
        folds.append(history)
    updated = labels(t,w,peers)
    router,trace = fit(x,a,updated,ids)
    return router,dict(folds=folds,trace=trace,distinct_layouts=len(x),
                       visible_target_changes=int((updated[...,0]!=target[...,0]).any(-1).any(-1).sum()))
