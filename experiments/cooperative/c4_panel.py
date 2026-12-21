"""Frozen C4 action collection and same-noise panel replay.

The score and validity functions are outside the writer. Deployment stops at
a single field. For training, six calls supply every action at each worker.
"""
import torch
if __package__:
    from . import c4_roll, joint_credit, c4_analysis, utility, credit
else:
    import c4_roll, joint_credit, c4_analysis, utility, credit

MASKS = ("private","single","endpoint")


def decision(reader,x,grids):
    blank = torch.zeros(grids.shape[:2],device=grids.device)
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        d = reader(x,grids,blank,clocks=1)
    if not torch.isfinite(d.score).all():
        raise ValueError("nonfinite reader scores")
    return d


def gather(a,action):
    """Select one of six outcomes per worker with any trailing dimensions."""
    rows = torch.arange(len(action),device=a.device)[:,None]
    lanes = torch.arange(4,device=a.device)
    return a[rows,lanes,action]


def select(panel,worker,action):
    rows = torch.arange(len(action),device=action.device)
    return torch.cat((panel[(rows,*action.unbind(1))],gather(worker,action)),1)


def fixed(bank,router,x,a,draw):
    """Decide without outcomes, fixed across the two continuation draws."""
    rng = torch.Generator(device=x.device).manual_seed(draw+3)
    pred = router(x.flatten(0,1),a.flatten(0,1))
    main = utility.choose(pred).reshape(-1,4)
    shifted = torch.randint(1,4,(len(pred),1),device=x.device,generator=rng)
    shifts = (torch.arange(4,device=x.device)+shifted)%4
    ids = dict(router=main,off=torch.zeros_like(main),self=torch.ones_like(main),
               scrambled=utility.choose(pred,shifts).reshape(-1,4),
               uniform=torch.randint(6,main.shape,device=x.device,generator=rng))
    # Additional same-weight interventions keep all six slots and all codes.
    for arm,(u,v) in bank.items():
        ids[arm] = utility.choose(router(u.flatten(0,1),v.flatten(0,1))).reshape(-1,4)
    return ids


def combine(reader,x,donors,original,grids,valid):
    """Evaluate every candidate in a normal 4+4 reader batch at its native slot."""
    scores = []
    for arm in grids.unbind(2):
        s = decision(reader,x,torch.cat((donors,arm),1)).score.float()
        if scores and not torch.equal(s[:,:4],scores[0][:,:4]):
            raise ValueError("protected scores changed across action sets")
        scores.append(s)
    score = torch.stack(scores,2)
    raw = torch.cat((score[:,:4,0],score[:,4:].flatten(1)),1)
    all_grids = torch.cat((donors,grids.flatten(1,2)),1)
    all_valid = torch.cat((original,valid.flatten(1,2)),1)
    table = joint_credit.replay(all_grids,all_valid,raw)
    # Independently recompute an eight-grid decision with distinct lane actions.
    action = torch.arange(4,device=x.device).expand(len(x),4)+2
    merged = torch.cat((donors,gather(grids,action)),1)
    check = decision(reader,x,merged)
    actual = torch.cat((score[:,:4,0],gather(score[:,4:],action)),1)
    if not torch.equal(actual,check.score):
        raise ValueError("mixed panel changed cached scores")
    flags = torch.cat((original,gather(valid,action)),1)
    result = select(table,valid,action)
    if (not torch.equal(result[:,0],flags.gather(1,check.choose()[:,None]).squeeze(1)) or
            not torch.equal(result[:,1],flags.any(1))):
        raise ValueError("joint replay failure")
    return table


def hits(strict,batch,grid):
    return strict(batch["x"],batch["y"],grid.transpose(0,1)[None])[0].T


@torch.no_grad()
def collect(base,writer,reader,strict,batch,draw,router=None,audit=False):
    """For each layout keep recipient state, all actions and both continuation seeds."""
    tokens,p = batch["x"],batch["p"]
    state = c4_roll.prefix(base,tokens,p,draw)
    args = state.args
    codes = torch.arange(6,device=p.device)[:,None,None].expand(-1,len(p),4)
    x,a = writer.summaries(*args)
    if not torch.isfinite(x).all() or not torch.isfinite(a).all():
        raise ValueError("nonfinite observable summary")
    decisions = {}
    if router is not None:
        ablate = {arm:writer.summaries(*args,arm) for arm in MASKS}
        decisions = fixed(ablate,router,x,a,draw)
    # Materialize only the selected update on each of six separate training calls.
    fields = [writer(*args,actions) for actions in codes]
    if fields[0].count_nonzero() or not all(torch.isfinite(f).all() for f in fields):
        raise ValueError("incorrect action fields")
    if audit and router is not None:
        deployed,chosen = writer.deploy(router,*args)
        if not torch.equal(chosen,decisions["router"]):
            raise ValueError("router replay failed")
    outcomes = []
    for eps in (draw+8,draw+9):
        records = [c4_roll.suffix(base,state,f,eps) for f in fields]
        grids = torch.stack([o.grid for o in records],2)
        valid = torch.stack([hits(strict,batch,o.grid) for o in records],2)
        panel = combine(reader,tokens,batch["grid"],batch["valid"],grids,valid)
        support = torch.stack([o.support for o in records],2)
        rms = torch.stack([o.rms for o in records],2)
        if not torch.isfinite(rms).all() or support.max()>72 or support[:,:,0].any():
            raise ValueError("post-cast support")
        rec = dict(table=panel,worker=valid,support=support.byte(),rms=rms,
                   delta=(grids!=grids[:,:,:1]).any(-1))
        if audit:
            action = decisions.get("router",codes[0]+torch.arange(4,device=p.device)+2)
            f = writer(*args,action) if router is None else deployed
            rerun = c4_roll.suffix(base,state,f,eps)
            if not torch.equal(rerun.grid,gather(grids,action)):
                raise ValueError("independent suffix recomposition failed")
        for arm,action in decisions.items():
            if arm not in MASKS:
                rec["result_"+arm] = select(panel,valid,action)
                continue
            o = c4_roll.suffix(base,state,writer(*args,action,arm),eps)
            flags = hits(strict,batch,o.grid)
            full = torch.cat((batch["valid"],flags),1)
            grids8 = torch.cat((batch["grid"],o.grid),1)
            pick = decision(reader,tokens,grids8).choose()
            rec["result_"+arm] = torch.cat((full.gather(1,pick[:,None]),full.any(1,keepdim=True),flags),1)
        outcomes.append(rec)
        del records
    return dict(x=x,a=a,protected=batch["valid"],**{"action_"+k:v for k,v in decisions.items()},
                **{k:torch.stack([o[k] for o in outcomes],1) for k in outcomes[0]})


def diagnostics(data):
    t = data["table"]
    values = t.flatten(2,5)
    changes = values.any(2) & ~values.all(2)
    worker = data["worker"]
    different = worker.any(-1) & ~worker.all(-1)
    # Even if the best hindsight combination works, advice can fail to transfer.
    pair = joint_credit.cross_draw(t[:,0],t[:,1])
    effect = {}
    for key in ("same","fresh","private","off"):
        effect[key] = torch.stack([r[key] for r in pair]).sum((0,1)).tolist()
    def per_option(key):
        return data[key].float().mean((0,1,2)).tolist()
    result = dict(layouts=len(t), varied_layouts=changes.any(1).sum(0).tolist(),
                  varied_both=changes.all(1).sum(0).tolist(),
                  oracle_success=values.any(2).sum((0,1)).tolist(),
                  worker_status_varies=int(different.sum()),
                  worker_layouts=int(different.any(2).any(1).sum()),
                  mean_changed_cells=per_option("support"),mean_rms=per_option("rms"),
                  grid_diff_vs_off=per_option("delta"),cross_draw=effect)
    return result


def describe(data):
    """The first two entries are reader return and availability. Next four are worker hits."""
    choices = {k[7:]:v for k,v in data.items() if k.startswith("action_")}
    policies = {k[7:]:v.cpu().numpy() for k,v in data.items() if k.startswith("result_")}
    summary = c4_analysis.summarize(*[{k:v[...,i] for k,v in policies.items()}
                                    for i in (0,1,slice(2,None))])
    summary["actions"] = {name:torch.bincount(a.flatten(),minlength=6).tolist()
                          for name,a in choices.items()}
    summary["replay"] = diagnostics(data)
    return summary
