"""Isambard only. Check final-loss gradients, common noise, observed edits and cost."""
import json
from pathlib import Path
import sys
import time

import torch

from branches import Branches, load_base, prime, SEEDS, ARMS
from feedback import grade, verify
from io_utils import sources, start, table, save_json
from objective import objective, nll
from schedule import PACK, STEPS


def positive(name,g):
    if g is None or not 0 < float(g.norm()) < float("inf"):
        raise ValueError(f"{name} gradient missing or nonfinite")
    return float(g.norm())


@torch.no_grad()
def replay(model,tokens,state,trained,seed):
    # Check actual inference, without shadow access, also for the untouched A's.
    model.eval()
    def infer(mode):
        torch.cuda.manual_seed(seed)
        return model(tokens,state,mode=mode)
    plain = infer("never")
    forced = infer("always")
    live = infer("policy")
    assert plain.shadow is None and live.shadow is None
    assert torch.equal(plain.state.z[0],forced.state.z[0])
    assert torch.equal(plain.native.energy,live.native.energy)
    assert torch.equal(plain.native.energy,trained.native.energy)
    assert torch.equal(plain.acted.energy,trained.shadow.energy)
    assert torch.equal(plain.acted.grid(),trained.shadow.grid())
    assert torch.equal(live.take,trained.take)
    print("compare", {name: [int((lhs!=rhs).sum()), float((lhs.float()-rhs.float()).abs().max())]
                      for name,lhs,rhs in [
                          ("edit logits",forced.proposal.edit,trained.proposal.edit),
                          ("replacement logits",forced.proposal.replace,trained.proposal.replace),
                          ("decision",forced.proposal.use,trained.proposal.use),
                          ("energy",forced.acted.energy,trained.acted.energy),
                          ("grid",forced.acted.grid(),trained.acted.grid()),
                          ("carry",live.state.z,trained.state.z)]})
    assert torch.equal(forced.proposal.edit,trained.proposal.edit)
    assert torch.equal(forced.proposal.replace,trained.proposal.replace)
    assert torch.equal(forced.proposal.use,trained.proposal.use)
    assert torch.equal(forced.acted.grid(),trained.acted.grid())
    assert torch.equal(forced.acted.energy,trained.acted.energy)
    assert torch.equal(live.state.z,trained.state.z)
    assert torch.equal(live.state.history,trained.state.history)
    assert torch.equal(live.acted.logp,torch.where(live.take[...,None,None],
                                                forced.acted.logp,plain.acted.logp))
    model.train()
    return dict(native_identity=True,same_noise_replay=True,decisions=int(live.take.numel()),
                chosen=int(live.take.sum()),forced_different=int((forced.acted.grid()!=plain.acted.grid()).sum()))


def test(model,train,seed):
    result = {}
    x,y = train
    w = model.update.w.double()
    reverse = model.update.reverse.double()
    result["rank"] = int(torch.linalg.matrix_rank(w))
    result["condition"] = float(torch.linalg.cond(w))
    result["inverse_error"] = float((w@reverse.T-torch.eye(len(w),device=w.device)).abs().max())
    assert result["inverse_error"]<1.e-3
    c = model.controller
    result.update(parameters=sum(p.numel() for p in c.parameters()))
    # Backpropagate from the actual full recovery only, no auxiliary loss.
    n = PACK//8
    tokens,label = x[:n],y[:n]
    torch.cuda.manual_seed(881)
    state = model.start(tokens,8)
    torch.cuda.manual_seed(882)
    out = model(tokens,state,paired=True,inspect=True)
    for value in (out.proposal.edit,out.proposal.replace):
        value.retain_grad()
    endpoint = nll(out.acted.logp,label[None].expand(4,-1,-1)).mean()
    endpoint.backward()
    result["grad"] = {name:positive(name,g) for name,g in (
        ("edit",out.proposal.edit.grad), ("proposal",out.proposal.replace.grad),
        ("context",c.context.weight.grad), ("attention",c.blocks[0].qkv[1].weight.grad))}
    assert all(p.grad is None for p in model.base.parameters())
    print("endpoint",result)
    result["parity"] = replay(model,tokens,state,out,882)
    del out,endpoint
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for k in (8,4,2):
        m = PACK//k
        tokens,label = x[:m],y[:m]
        torch.cuda.manual_seed(seed*837+k)
        state = model.start(tokens,k)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        for i in range(2):
            c.zero_grad(set_to_none=True)
            out = model(tokens,state,paired=True)
            hits = grade(tokens,label,out)
            loss,stats,credit = objective(out,label,hits,.1)
            loss.backward()
            state = out.state
            g = torch.nn.utils.clip_grad_norm_(c.parameters(),1.,error_if_nonfinite=True)
            assert not state.z.requires_grad and not state.history.requires_grad
            assert bool(stats.isfinite().all())
            if i==1:
                result[f"carry_{k}"] = replay(model,tokens,previous,out,tail_seed)
            previous = state
            tail_seed = seed*421+k
            torch.cuda.manual_seed(tail_seed)
            del out,loss
        torch.cuda.synchronize()
        # Combined time includes a full three-way replay in every pair of updates.
        measurements.append(dict(width=k,checks_s=time.perf_counter()-tic,grad=float(g)))
    result.update(peak_bytes=torch.cuda.max_memory_allocated(),measurements=measurements)
    return result


@torch.no_grad()
def effect_panel(model,x):
    model.eval()
    changes = torch.zeros(4,dtype=torch.long,device=x.device)
    # Fixed training rows 24:216. No search for positive panels.
    for i in range(24,216,6):
        tokens = x[i:i+6]
        torch.cuda.manual_seed(9711+i)
        state = model.start(tokens,8)
        torch.cuda.manual_seed(39971+i)
        forced = model(tokens,state,mode="always",inspect=True)
        torch.cuda.manual_seed(39971+i)
        untouched = model(tokens,state,mode="never")
        assert torch.equal(forced.state.z[0],untouched.state.z[0])
        changes += torch.stack([forced.change.count_nonzero(),
                                (forced.immediate!=forced.before).sum(),
                                (forced.state.z[1]!=untouched.state.z[1]).sum(),
                                (forced.acted.grid()!=untouched.acted.grid()).sum()])
    result = dict(zip(("after_cast","immediate_tokens","released_coordinates","released_tokens"),
                      changes.tolist()))
    print("post_cast_and_recovery", result)
    # A weak random proposal can leave the winning symbol unchanged even if the
    # state and decoder moved. Record token changes separately from these checks.
    assert result["after_cast"]>0 and result["released_coordinates"]>0
    return result


def estimate(model,x,y):
    model.train()
    torch.cuda.manual_seed(8812)
    torch.cuda.synchronize()
    start_t = time.perf_counter()
    for i,k in enumerate((2,4,4,8,8,8)):
        m = PACK//k
        tokens,label = x[:m],y[:m]
        state = model.start(tokens,k)
        model.zero_grad(set_to_none=True)
        out = model(tokens,state,paired=True)
        loss,stats,_ = objective(out,label,grade(tokens,label,out),.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.controller.parameters(),1.,error_if_nonfinite=True)
        del out,loss
    torch.cuda.synchronize()
    return (time.perf_counter()-start_t)/6


def main(data,run):
    start(run,74445)
    verify()
    train = tuple(table(data,"train",key)[:256] for key in ("question","answer"))
    result = {}
    for arm,seed in zip(ARMS,SEEDS,strict=True):
        torch.manual_seed(seed)
        model = Branches(load_base(data,seed),arm).cuda().train()
        prime(model)
        report = test(model,train,seed)
        report["seconds_per_training_step"] = estimate(model,*train)
        report["nominal_hours"] = report["seconds_per_training_step"]*STEPS/3600
        if arm=="peer":
            report["panel"] = effect_panel(model,train[0])
        print(arm,report)
        result[arm] = report
        del model
    save_json(run/"audit.json",dict(code=sources(),status="pass",reports=result))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
