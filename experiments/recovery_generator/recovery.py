"""Sparse, persistent input conditioning on a frozen EBR.

Flat Isambard package. No model in this module takes accuracy flags as input.
An observed terminal grid is graded only after the complete recovery interval.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

from backbone import step, fresh, energy
from budget import visible
from feedback import strict, verify
from io_utils import sources, save_json, start, digest
from models.losses import log_stablemax
from pg_cache import embeddings, load_bank, signature, key, source_bank, RANGES
from pg_model import cycle
from pg_rollout import models, READERS
from prior import (Prior, ARMS, K, ROLES, ACTIONS, OBSERVE, RELEASE, DEPTH, BATCH, STEPS,
                   RESERVED, LR, WARM, EMA, CHECKS, subsets, plan, rate,
                   assignments, portfolios, policy)
from proposal import replay_value


@dataclass
class Start:
    x: torch.Tensor   # lane-major [K*B,L,D]
    z: torch.Tensor   # lane-major [K*B,L,D]
    lag: torch.Tensor
    own: torch.Tensor
    edges: torch.Tensor
    roles: torch.Tensor
    draw: int


@dataclass
class Outcome:
    grid: torch.Tensor
    energy: torch.Tensor
    tape: list


def build(data, seed):
    base, reader, old = models(data, seed)
    del old
    c = base.config
    torch.manual_seed(456002+seed)
    return base, reader, Prior(c.hidden_size, c.vocab_size, (c.board_height,c.board_width)).cuda()


def unpack(t):
    return t.unflatten(0,(K,-1)).transpose(0,1).contiguous()


def packed(t):
    return t.transpose(0,1).flatten(0,1).contiguous()


def logits(base, z):
    return unpack(log_stablemax(base.decode(z).double(),-1).float())


@torch.no_grad()
def observe(base, tokens, draw):
    """Uniform fresh draws through step six, before the first intervention."""
    torch.cuda.manual_seed(draw)
    x = embeddings(base, tokens, K)
    z = fresh(base, x)
    edges = cycle(torch.rand(len(tokens),K,device=x.device).argsort(1))
    roles = torch.randn(len(tokens),K,ROLES,device=x.device)
    torch.cuda.manual_seed(draw+7)
    records = []
    for t in range(1,OBSERVE+1):
        z = step(base,z,x)
        if t in (2,4,6):
            records.append(logits(base,z).exp())
        if t == 4:
            lag = unpack(z)
    return Start(x,z,lag,torch.stack(records,-2),edges,roles,draw)


def propose(net, initial, record, arm, mode="policy", dropout=False):
    """The first wave is observable only through its categorical recordings."""
    n = len(record)
    mask = None
    if dropout:
        torch.cuda.manual_seed(initial.draw+9)
        mask = torch.rand(n,K,device=record.device)
    return net(initial.x[:n], initial.lag, unpack(initial.z), initial.own,
               record, initial.edges, initial.roles, arm, mode, mask)


def condition(x, delta):
    if delta is None:
        return x
    return (x.float()+packed(delta)).to(x.dtype)


@torch.no_grad()
def finish(base, initial, delta, tape=False):
    """Execute a single actual policy. The untreated replay accepts delta=None."""
    torch.cuda.manual_seed(initial.draw+8)
    x,z = initial.x,initial.z
    temporary = condition(x,delta)
    states = []
    for t in range(OBSERVE+1,DEPTH+1):
        z = step(base,z,temporary if t<=RELEASE else x)
        if tape:
            states.append(z)
    return Outcome(unpack(base.decode(z).argmax(-1).byte()),unpack(energy(base,z,x)),states)


@torch.no_grad()
def panel(reader, x, source_grid, source_energy, result):
    y = torch.cat((source_grid,result.grid),1)
    e = torch.cat((source_energy,result.energy),1)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        d = visible(reader,x,y,e,2*K,42)
    if not torch.isfinite(d.score).all():
        raise FloatingPointError("nonfinite reader")
    return d


@torch.no_grad()
def deploy(base, reader, net, x, source, draw, arm, mode="policy"):
    """Production path. One action and one tail per new worker, no oracle."""
    initial = observe(base,x,draw)
    op = propose(net,initial,source["p"],arm,mode)
    result = finish(base,initial,op.select())
    d = panel(reader,x,source["grid"],source["energy"],result)
    return result, d, op, initial.edges


@dataclass
class Credit:
    reward: torch.Tensor
    chosen: torch.Tensor
    available: torch.Tensor
    winner: torch.Tensor
    valid: torch.Tensor
    plans: torch.Tensor
    decision: torch.Tensor
    target: torch.Tensor
    persistent: torch.Tensor


@torch.no_grad()
def grade(reader, batch, initial, op, outcomes):
    """The private reader sees only one full panel at a time.

    It does not depend on other candidates before duplicate removal, so raw
    scores can be reused. Duplicate removal is recalculated for each plan.
    """
    x = batch["x"]
    scores = [panel(reader,x,batch["grid"],batch["energy"],o).score for o in outcomes]
    if not all(torch.equal(s[:,:K],scores[0][:,:K]) for s in scores[1:]):
        raise RuntimeError("non-private scorer")
    all_scores = torch.cat((scores[0][:,:K],*[s[:,K:] for s in scores]),1)
    g = torch.stack([o.grid for o in outcomes],1)
    answers = torch.cat((batch["grid"],g.flatten(1,2)),1)
    energies = torch.cat((batch["energy"],*[o.energy for o in outcomes]),1)
    plans = assignments(K,x.device)
    ids = op.logits.argmax(-1)
    powers = ACTIONS**torch.arange(K-1,-1,-1,device=x.device)
    decision = (ids*powers).sum(1)
    # Training or off-policy diagnostics only. Inputs to the policy above
    # contain neither these bits nor any simulated future outcome.
    hit = strict(x,batch["y"],g.permute(1,2,0,3)).permute(2,0,1).contiguous()
    valid = torch.cat((batch["valid"],hit.flatten(1,2)),1)
    reward,picked,have,winner = portfolios(answers,energies,all_scores,valid,plans)
    # One complete target per worker. No tokenwise oracle splicing.
    pool = torch.cat((batch["y"][:,None],answers.long()),1)
    allowed = torch.cat((torch.ones_like(valid[:,:1]),valid),1)
    distance = (g[:,0,:,None] != pool[:,None]).sum(-1)
    nearest = distance.masked_fill(~allowed[:,None],g.size(-1)+1).argmin(2)
    target = pool[torch.arange(len(x),device=x.device)[:,None],nearest]
    persistent = (initial.own[:,:,:,-1].argmax(-1)!=target) & (g[:,0]!=target) & ~hit[:,0,:,None]
    y = torch.where(hit[:,1:,:,None],g[:,1:].long(),target[:,None])
    return Credit(reward,picked,have,winner,hit,plans,decision,y,persistent)


def nll(logp, y):
    return -logp.gather(-1,y[...,None]).squeeze(-1).sum(-1)


def replay_gradient(base, initial, field, tape, target, weights, endpoint_only=False):
    """Exact chain-rule split at one spatial field, with fixed inference values.

    Save the actual native trajectory, then build only one 36-step Jacobian
    graph at once. The field receives twelve paths into the same recurrence.
    No stop-gradient is inserted between any two graded steps.
    """
    if len(tape)!=DEPTH-OBSERVE or not base.training:
        raise ValueError("need a complete native tape and differentiable kernel")
    d = field.detach().requires_grad_()
    x,z = initial.x,initial.z
    temporary = condition(x,d)
    torch.cuda.manual_seed(initial.draw+8)
    ramp = d.new_zeros(())
    for t,ref in enumerate(tape,OBSERVE+1):
        graded = step(base,z,temporary if t<=RELEASE else x)
        if not graded.requires_grad:
            raise RuntimeError(f"missing prior derivative at step {t}")
        z = replay_value(ref,graded)
        if not endpoint_only and t in (12,18,30):
            ramp = ramp + (1,2,3)[(12,18,30).index(t)]*nll(logits(base,z),target).mean()/6
    loss = ((nll(logits(base,z),target)*weights).sum(1).mean() + .15*ramp)/target.size(-1)
    derivative, = torch.autograd.grad(loss,d)
    return derivative, ramp.detach()/target.size(-1)


@torch.no_grad()
def endpoint_weights(base, outcomes, target):
    costs = torch.stack([nll(logits(base,o.tape[-1]),target[:,i])
                         for i,o in enumerate(outcomes[1:])],1)
    flat = costs.flatten(1)
    # Derivative of a mixture of a lane mean and soft minimum over both
    # complete hypotheses of every recipient, in units of summed token NLL.
    weights = .25/flat.size(1)+.75*(-flat/4.).softmax(1)
    soft = 4.*(math.log(flat.size(1))-torch.logsumexp(-flat/4.,1))
    value = (.25*flat.mean(1)+.75*soft).mean()/target.size(-1)
    return weights.view_as(costs), value


def localization(priority, persistent):
    """Ask either query to find persistent mistakes. Do not prescribe locations."""
    merged = torch.logsumexp(priority,2)-math.log(2.)
    loss = F.binary_cross_entropy_with_logits(merged,persistent.float(),reduction="none")
    pos, neg = persistent.sum(), (~persistent).sum()
    good = (loss*persistent).sum()/pos.clamp_min(1)
    bad = (loss*~persistent).sum()/neg.clamp_min(1)
    return (good+bad)/((pos>0).float()+(neg>0).float())


def objective(base, initial, op, outcomes, credit):
    weights, terminal = endpoint_weights(base,outcomes,credit.target)
    grads, ramps = [], []
    for i, out in enumerate(outcomes[1:]):
        g,r = replay_gradient(base,initial,op.fields[:,:,i],out.tape,
                              credit.target[:,i],weights[:,i])
        grads.append(g)
        ramps.append(r)
    # Preserve the measured loss value and attach the complete field gradient.
    g = torch.stack(grads,2)
    path = (g*(op.fields-op.fields.detach())).sum()
    route,entropy = policy(op.logits,credit.reward,credit.plans)
    sites = localization(op.priority,credit.persistent)
    ramp = torch.stack(ramps).mean()
    loss = terminal+.30*ramp+path+.15*route+.015*sites-.001*entropy
    metric = torch.stack((loss,terminal,ramp,route,sites,entropy,g.norm(),
                          (op.gate>0).float().mean(),op.gate.mean())).detach()
    return loss,metric


EVENTS = ("layouts","source_available","base_available","available","base_selected",
          "selected","rescued","harmed","added","lost","oracle_available","oracle_selected",
          "oracle_additions","oracle_rescues","selected_if_all_a","selected_if_all_b",
          "identity","action_a","action_b","active_wins","active_losses",
          "different_fields","challengers_repaired","challengers_spoiled",
          "source_empty","failed_base_available","failed_available","failed_base_selected",
          "failed_selected","failed_oracle_available","failed_oracle_selected",
          "failed_rescued","failed_harmed","failed_added","failed_lost")
METRICS = ("loss","endpoint","ramp","routing","localization","entropy","field_grad",
           "support_fraction","mean_strength","parameter_grad")


def take(bank, ids):
    return {k:v[ids] for k,v in bank.items()}


@torch.no_grad()
def count(batch, outcomes, credit):
    ix = torch.arange(len(credit.decision),device=credit.decision.device)
    chosen = credit.chosen[ix,credit.decision]
    valid = credit.available[ix,credit.decision]
    base, have = credit.chosen[:,0], credit.available[:,0]
    oracle, any_hit = credit.chosen.any(1), credit.available.any(1)
    ids = credit.plans[credit.decision]
    h0 = credit.valid[:,0]
    now = credit.valid.gather(1,ids[:,None]).squeeze(1)
    failed = ~batch["valid"].any(1)
    events = [torch.ones_like(have),batch["valid"].any(1),have,valid,base,chosen,
              chosen & ~base,base & ~chosen,valid & ~have,have & ~valid,
              any_hit,oracle,any_hit & ~have,oracle & ~base,credit.chosen[:,len(credit.plans)//2],
              credit.chosen[:,-1],ids==0,ids==1,ids==2,now & ~h0,h0 & ~now,
              (outcomes[1].grid!=outcomes[2].grid).any(-1),
              ~h0 & credit.valid[:,1:].any(1), h0 & ~credit.valid[:,1:].all(1),
              failed,failed & have,failed & valid,failed & base,failed & chosen,
              failed & any_hit,failed & oracle,failed & chosen & ~base,
              failed & base & ~chosen,failed & valid & ~have,failed & have & ~valid]
    return torch.stack([x.sum() for x in events])


def totals(row):
    return dict(zip(EVENTS,row.tolist(),strict=True))


def exercise(base, reader, net, batch, draw, arm, fitting):
    initial = observe(base,batch["x"],draw)
    op = propose(net,initial,batch["p"],arm,dropout=fitting)
    outcomes = [finish(base,initial,None)]
    for i in range(ACTIONS-1):
        outcomes.append(finish(base,initial,op.fields[:,:,i],tape=fitting))
    credit = grade(reader,batch,initial,op,outcomes)
    return initial,op,outcomes,credit


def update(base, reader, net, batch, draw, arm):
    initial,op,outcomes,credit = exercise(base,reader,net,batch,draw,arm,True)
    loss, stats = objective(base,initial,op,outcomes,credit)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    return torch.cat((stats,norm[None])), count(batch,outcomes,credit)


def positive(g):
    n = 0. if g is None else float(g.float().norm())
    if not 0 < n < float("inf"):
        raise FloatingPointError(f"missing or nonfinite derivative {n}")
    return n


@torch.no_grad()
def replay(base, reader, net, batch, draw, initial, op, outcomes, credit):
    """Directly verify all 81 selections, action independence and release."""
    base.eval()
    net.eval()
    check = {}
    reader_input = batch["x"],batch["grid"],batch["energy"]
    def apply(ids):
        idx = ids[None,...,None,None].expand(len(batch["x"]),-1,1,outcomes[0].grid.size(-1))
        y = torch.stack([o.grid for o in outcomes],2).gather(2,idx).squeeze(2)
        e = torch.stack([o.energy for o in outcomes],2).gather(2,idx[...,0]).squeeze(2)
        return Outcome(y,e,[])
    for j, ids in enumerate(credit.plans):
        ref = apply(ids)
        d = panel(reader,*reader_input,ref)
        if not torch.equal(d.choose(),credit.winner[:,j]):
            raise RuntimeError(f"selection mismatch for plan {j}")
    for ids in ((0,1,2,0),(2,0,1,2)):
        which = torch.tensor(ids,device=initial.x.device)
        direct = finish(base,initial,op.select(which[None].expand(len(batch["x"]),-1)))
        ref = apply(which)
        if not torch.equal(direct.grid,ref.grid) or not torch.equal(direct.energy,ref.energy):
            raise RuntimeError("joint action did not reproduce the individual outcomes")
    deployed,decision,chosen,edges = deploy(base,reader,net,batch["x"],batch,draw,"paired")
    ix = torch.arange(len(batch["x"]),device=initial.x.device)
    if not (torch.equal(chosen.fields,op.fields) and torch.equal(edges,initial.edges)
            and torch.equal(decision.choose(),credit.winner[ix,credit.decision])):
        raise RuntimeError("deployment differs from paired training")
    field = op.fields[:,:,0]
    moved = unpack(condition(initial.x,field).float()-initial.x.float())
    mask = op.gate[:,:,0] > 0
    active = moved.abs().sum(-1)>0
    if not active.any() or (active & ~mask).any() or (mask.sum(-1)>math.ceil(.08*mask.shape[-1])).any():
        raise RuntimeError("support or casting mismatch")
    check["support"] = int(mask.sum())
    check["moved"] = int(active.sum())
    check["changed_tokens"] = [int((v.grid!=outcomes[0].grid).sum()) for v in outcomes[1:]]
    check["action_rms"] = float(moved.square().mean().sqrt())
    check["plans"] = len(credit.plans)
    for mode in ("left","right","private","reverse","displace"):
        alt = propose(net,initial,batch["p"],"paired",mode)
        changed = not torch.equal(alt.fields,op.fields)
        if changed != (mode != "reverse"):
            raise RuntimeError(f"unexpected {mode} effect")
        check[mode] = float((alt.fields-op.fields).square().mean().sqrt())
    own = propose(net,initial,batch["p"],"private")
    hidden = propose(net,initial,torch.zeros_like(batch["p"]),"private")
    if not torch.equal(own.fields,hidden.fields) or not torch.equal(own.logits,hidden.logits):
        raise RuntimeError("private arm accessed donor information")
    net.train()
    base.train()
    return check


def identity(cache, seed):
    return dict(cache=cache.name,cache_sha=digest(cache/"done.json"),code=sources(),
                reader=READERS[seed],source=signature(seed))


def audit(data,run,cache,seed):
    verify()
    ident = identity(cache,seed)
    bank = load_bank(data,cache,seed)["train"]
    groups, diagnostics = subsets(bank["valid"])
    base,reader,net = build(data,seed)
    # Verify an actual non-reserved batch and its layout offset.
    i = RESERVED
    ref = source_bank(base,bank["x"][i:i+16],key(seed,"train",RANGES["train"][0]+i))
    if not all(torch.equal(v,bank[k][i:i+16]) for k,v in ref.items()):
        raise RuntimeError("source replay failed")
    batch = take(bank,groups[0][:BATCH].cuda())
    base.train()
    net.train()
    draw = 3377827
    initial,op,outcomes,credit = exercise(base,reader,net,batch,draw,"paired",False)
    # This first check is a deployment-mode intervention without dropout.
    check = replay(base,reader,net,batch,draw,initial,op,outcomes,credit)
    print("verified portfolios and changes",check)
    dz = []
    for i in range(2):
        act = finish(base,initial,op.fields[:,:,i],tape=True)
        w = torch.full((BATCH,K),1./K,device=initial.x.device)
        g,_ = replay_gradient(base,initial,op.fields[:,:,i],act.tape,credit.target[:,i],w,True)
        dz.append(g)
    op.fields.backward(torch.stack(dz,2))
    grads = dict(fields=[positive(g) for g in dz],write=positive(net.write.weight.grad),
                 attention=positive(net.blocks[0].qkv[1].weight.grad),
                 history=positive(net.record[0].weight.grad),focus=positive(net.focus.weight.grad))
    if any(p.grad is not None for p in list(base.parameters())+list(reader.parameters())):
        raise RuntimeError("solver or reader received gradients")
    print("endpoint-only gradients",grads)
    del initial,op,outcomes,credit,act
    torch.cuda.reset_peak_memory_stats()
    steps = []
    for i, arm in enumerate((*ARMS,*ARMS)):
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start_time = time.monotonic()
        stats, events = update(base,reader,net,batch,draw+10*(i+1),arm)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start_time
        if not torch.isfinite(stats).all():
            raise FloatingPointError("invalid training statistics")
        positive(net.router[-1].weight.grad)
        row = dict(arm=arm,seconds=elapsed,metrics=dict(zip(METRICS,stats.tolist(),strict=True)),
                   counts=totals(events))
        steps.append(row)
        print("preflight",row)
    mean = sum(t["seconds"] for t in steps[-3:])/3.
    report = dict(status="pass",identity=ident,grads=grads,replay=check,
                  parameters=sum(p.numel() for p in net.parameters()),checks=steps,
                  counts=[int(len(g)) for g in groups],diagnostics=len(diagnostics),
                  peak_bytes=torch.cuda.max_memory_allocated(),seconds=mean,
                  estimated_update_hours=mean*STEPS/3600)
    save_json(run/"audit.json",report)
    print("accepted",mean,report["estimated_update_hours"],report["peak_bytes"])


@torch.no_grad()
def development(base, reader, net, bank, diagnostic, arm, ema):
    saved = {k:p.detach().clone() for k,p in net.named_parameters()}
    net.load_state_dict(ema,strict=True)
    net.eval()
    base.eval()
    result = {}
    for j,(name, subset) in enumerate((("dev",bank["dev"]),
                                       ("reserved",take(bank["train"],diagnostic)))):
        events = []
        for i in range(0,len(subset["x"]),16):
            b = take(subset,slice(i,i+16))
            _,op,outcomes,credit = exercise(base,reader,net,b,48140000+10000*j+10*i,arm,False)
            events.append(count(b,outcomes,credit))
        result[name] = totals(torch.stack(events).sum(0))
    net.load_state_dict(saved,strict=True)
    net.train()
    base.train()
    return result


def train(data,run,cache,seed,audit_dir,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    verify()
    ident = identity(cache,seed)
    audit_file = audit_dir/"audit.json"
    accepted = json.loads(audit_file.read_text())
    if accepted["status"]!="pass" or accepted["identity"]!=ident:
        raise ValueError("different preflight or cache")
    bank = load_bank(data,cache,seed)
    groups, diagnostic = subsets(bank["train"]["valid"])
    base,reader,net = build(data,seed)
    net.train()
    base.train()
    params = list(net.parameters())
    ema = {k:p.detach().clone() for k,p in net.named_parameters()}
    if set(net.state_dict()) != set(ema):
        raise RuntimeError("unexpected persistent buffer")
    opt = torch.optim.AdamW(params,lr=LR,betas=(.9,.95),weight_decay=.01,fused=True)
    config = dict(identity=ident,seed=seed,arm=arm,steps=STEPS,batch=BATCH,ema=EMA,
                  warmup=WARM,peak_lr=LR,actions=ACTIONS,parameters=sum(p.numel() for p in params),
                  audit=audit_dir.name,audit_sha=digest(audit_file),reserved=RESERVED,
                  train_groups=[len(g) for g in groups],diagnostic_ids=diagnostic.tolist())
    save_json(run/"config.json",config)
    trace = hashlib.sha256()
    seen = torch.zeros(len(bank["train"]["x"]),dtype=torch.long)
    diagnostic = diagnostic.cuda()
    stats,counts,history = [],[],{}
    torch.cuda.reset_peak_memory_stats()
    timer = time.monotonic()
    for t,ids in plan(groups,seed):
        draw = 46100000+seed*100000+10*t
        trace.update(ids.numpy().tobytes()+draw.to_bytes(8,"little"))
        seen.index_add_(0,ids,torch.ones_like(ids))
        batch = take(bank["train"],ids.cuda())
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(t)
        metric,events = update(base,reader,net,batch,draw,arm)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()),params,1.-EMA)
        stats.append(metric)
        counts.append(events)
        if t in (1,10,250) or t%100==0:
            row = dict(step=t,updates=len(stats),draws=t*BATCH,unique=int((seen>0).sum()),
                       max_reuse=int(seen.max()),counts=totals(torch.stack(counts).sum(0)),
                       native_forward=t*BATCH*K*(OBSERVE+ACTIONS*(DEPTH-OBSERVE)),
                       derivative_replays=t*BATCH*K*(ACTIONS-1)*(DEPTH-OBSERVE),
                       **dict(zip(METRICS,torch.stack(stats).mean(0).tolist(),strict=True)))
            if t in CHECKS:
                history[t] = development(base,reader,net,bank,diagnostic,arm,ema)
                row.update(history[t])
            row.update(seconds=round(time.monotonic()-timer,3),peak_bytes=torch.cuda.max_memory_allocated())
            text = json.dumps(row,allow_nan=False)
            with (run/"train.jsonl").open("a") as f:
                print(text,file=f)
            print(text)
            stats.clear()
            counts.clear()
        if t in CHECKS or t%1000==0:
            path = run/f"ema_{t}.pt"
            torch.save(dict(ema=ema,step=t,seed=seed,arm=arm,config=config,
                            schedule_sha=trace.hexdigest()),run/"saving.tmp")
            (run/"saving.tmp").replace(path)
    done = dict(arm=arm,seed=seed,config=config,steps=STEPS,schedule_sha=trace.hexdigest(),
                unique=int((seen>0).sum()),ema_sha=digest(path),seconds=time.monotonic()-timer,
                development=history)
    save_json(run/"done.json",done)
    print("complete",done["ema_sha"])


def main(data,run,cache,task,seed,*args):
    if (data/"test.csv").exists() or seed not in READERS or not cache.name.isdecimal():
        raise ValueError("registered training bank only")
    start(run,seed)
    if task=="audit" and not args:
        audit(data,run,cache,seed)
    elif task=="train" and len(args)==2 and args[0].isdecimal():
        train(data,run,cache,seed,run.parent/args[0],args[1])
    else:
        raise ValueError("expected audit SEED or train SEED AUDIT_ID ARM")


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]),*sys.argv[6:])
