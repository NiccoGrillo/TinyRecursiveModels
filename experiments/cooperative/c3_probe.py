"""Exploratory C3 donor substitution on development layouts only.

A and B are fresh, exchangeable sets of four trajectories for the same input.
An AA panel protects A's endpoints and adds recipients reading A. An AB panel
keeps those same endpoints but gives the recipients B's histories. A paired
comparison helps distinguish donor dependence from useful complementarity.
"""
from collections import Counter

import torch

if __package__:
    from . import rollout
else:
    import rollout


N, BATCH, K = 128, 8, 4
FIRST_DRAW = 271700000
ARMS = ("A","B","off","repeat","permuted","first_B","second_B")
PANELS = {"AA":("A","A"), "AB":("A","B"), "BA":("B","A"), "BB":("B","B"),
          "Aoff":("A","off"), "Boff":("B","off"), "repeat":("A","repeat"),
          "permuted":("A","permuted"), "joint_permutation":("P","permuted")}


def _tools():
    from pg_cache import source_bank
    from feedback import strict
    return source_bank, strict


def _worker_changes(counts, a, b):
    """Track precise effective field differences, including changes on shared support."""
    original = rollout.unpack(a.x)
    if not torch.equal(a.x,b.x):
        raise ValueError("input changed between recipient runs")
    for i,(before,after) in enumerate(zip(a.fields,b.fields,strict=True),1):
        left = (original.float()+before).to(original.dtype)
        right = (original.float()+after).to(original.dtype)
        changed = (left != right).any(-1)
        left_on = (left != original).any(-1)
        right_on = (right != original).any(-1)
        counts[f"write_{i}_active_A"] += left_on.sum()
        counts[f"write_{i}_active_other"] += right_on.sum()
        counts[f"write_{i}_changed_cells"] += changed.sum()
        counts[f"write_{i}_changed_support"] += (left_on != right_on).sum()
        counts[f"write_{i}_changed_workers"] += changed.any(-1).sum()
        counts[f"write_{i}_changed_layouts"] += changed.any((1,2)).sum()
        counts[f"write_{i}_mse"] += (left.float()-right.float()).square().mean()
    for t,p,q in zip((18,30,42),(*a.intermediate,a.logp),(*b.intermediate,b.logp),strict=True):
        counts[f"step_{t}_mean_cell_tv"] += .5*(p.exp()-q.exp()).abs().sum(-1).mean()
        counts[f"step_{t}_changed_workers"] += (p!=q).any((-1,-2)).sum()


def _decide(reader,x,protected,recipient):
    """Deduplicate and rank each actual combination using the frozen C3 reader."""
    grids = torch.cat((protected,recipient),1)
    zeros = grids.new_zeros(grids.shape[:2],dtype=torch.float32)
    with torch.autocast(x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
        decision = reader(x,grids,zeros,clocks=1)
    choice = decision.choose()
    if not torch.isfinite(decision.score).all():
        raise ValueError("invalid C3 reader scores")
    return choice


def _predict(linked, controller, source, reader, x, source_bank):
    """Questions only. Keep the compact predictions, discard latent trajectories."""
    effects = {k:Counter() for k in ARMS[1:]}
    protected = {k:[] for k in ("A","B")}
    workers = {k:[] for k in ARMS}
    choices = {k:[] for k in PANELS}
    history_changes = []
    for batch,tokens in enumerate(x.split(BATCH)):
        draw = FIRST_DRAW+100*batch
        donors = {name:source_bank(source,tokens,draw+offset) for name,offset in (("A",0),("B",20))}
        a,b = donors["A"]["p"],donors["B"]["p"]
        history_changes.append((a!=b).any((-1,-2,-3)))
        endpoints = {k:v["grid"] for k,v in donors.items()}
        for k,g in endpoints.items():
            protected[k].append(g)
        endpoints["P"] = endpoints["A"].roll(1,1)
        def intervene(which):
            def read(inp,lag,z,own,history,edges,roles,arm,round_id):
                record = b if round_id == which else history
                return controller(inp,lag,z,own,record,edges,roles,arm,round_id)
            return read
        # Reuse the same draws for initial states, roles and all future noise.
        # first_B also changes the state subsequently seen by the second call.
        for name in ARMS:
            histories = b if name == "B" else a.roll(1,1) if name == "permuted" else a
            guide = (intervene(0) if name == "first_B" else
                     intervene(1) if name == "second_B" else controller)
            outcome = rollout.deploy(linked,guide,tokens,histories,draw+40,
                                     "off" if name == "off" else "linked")
            workers[name].append(outcome.grid)
            if name == "A":
                reference = outcome
            else:
                _worker_changes(effects[name],reference,outcome)
        for panel,(fixed,advice) in PANELS.items():
            choices[panel].append(_decide(reader,tokens,endpoints[fixed],workers[advice][-1]))
        del reference,outcome
    def join(groups):
        return {k:torch.cat(v) for k,v in groups.items()}
    return join(protected),join(workers),join(choices),effects,torch.cat(history_changes)


def _paired(before,after):
    return dict(gains=int((~before & after).sum()),losses=int((before & ~after).sum()))


def _comparison(panels, baseline):
    """Two comparisons per layout, always holding protected grids fixed."""
    same = ("AA","BB")
    def pair(keys,metric):
        return torch.stack([panels[k][metric] for k in keys],1)
    result = {}
    for metric in ("available","selected"):
        a,b = pair(same,metric),pair(baseline,metric)
        net = a.sum(1)-b.sum(1)
        result[metric] = dict(matched=int(a.sum()),baseline=int(b.sum()),**_paired(b,a),
            layouts_improved=int((net>0).sum()),layouts_harmed=int((net<0).sum()),
            delta_pp=100.*int(net.sum())/a.numel())
    for metric in ("choice","answer"):
        changed = pair(same,metric)!=pair(baseline,metric)
        if metric == "answer":
            changed = changed.any(-1)
        result[metric+"_changes"] = int(changed.sum())
    return result


def _grade(x,y,predictions,strict):
    protected,workers,choices,effects,histories = predictions
    groups = {**{"donor_"+k:g for k,g in protected.items()},**workers}
    grids = torch.stack([v.transpose(0,1) for v in groups.values()])
    valid = dict(zip(groups,strict(x,y,grids).transpose(1,2),strict=True))
    sensitivity = {}
    for name,counters in effects.items():
        changed = (workers["A"] != workers[name]).any(-1)
        row = dict(changed_grids=int(changed.sum()),changed_layouts=int(changed.any(1).sum()),
                   strict_A=int(valid["A"].sum()),strict_other=int(valid[name].sum()),
                   **_paired(valid["A"],valid[name]))
        for key,v in counters.items():
            if key.endswith("_mse"):
                row[key[:-4]+"_rms_difference"] = (float(v)/(N//BATCH))**.5
            elif key.endswith("_tv"):
                row[key] = float(v)/(N//BATCH)
            else:
                row[key] = int(v)
        sensitivity[name] = row
    protected["P"] = protected["A"].roll(1,1)
    valid["donor_P"] = valid["donor_A"].roll(1,1)
    panels,counts = {},{}
    rows = torch.arange(len(x),device=x.device)
    for key,(fixed,advice) in PANELS.items():
        ok = torch.cat((valid["donor_"+fixed],valid[advice]),1)
        panel = torch.cat((protected[fixed],workers[advice]),1)
        index = choices[key]
        selected = ok[rows,index]
        have = ok.any(1)
        empty = ~ok[:,:K].any(1)
        panels[key] = dict(available=have,selected=selected,choice=index,answer=panel[rows,index])
        counts[key] = dict(protected_empty=int(empty.sum()),new_coverage=int((empty & have).sum()),
                           rescues=int((empty & selected).sum()),available=int(have.sum()),
                           selected=int(selected.sum()),recipient_chosen=int((index>=K).sum()))
        if key in ("repeat","permuted","joint_permutation"):
            counts[key]["answers_changed_vs_AA"] = int((panels[key]["answer"]!=panels["AA"]["answer"]).any(-1).sum())
    endpoints = (protected["A"]!=protected["B"]).any(-1)
    return dict(donors=dict(changed_histories=int(histories.sum()),changed_grids=int(endpoints.sum()),
                            layouts_changed_history=int(histories.any(1).sum()),
                            layouts_changed_grid=int(endpoints.any(1).sum())),
                sensitivity=sensitivity,panels=counts,
                matched_vs_crossed=_comparison(panels,("AB","BA")),
                matched_vs_off=_comparison(panels,("Aoff","Boff")))


@torch.no_grad()
def probe(linked, controller, source, reader, bank):
    """A seed-17 diagnostic. The caller supplies verified C3 models and dev inputs."""
    if (reader.kind != "no_energy" or any(m.training for m in (linked,controller,source,reader))
            or any(p.requires_grad for m in (linked,source) for p in m.parameters())):
        raise ValueError("expected frozen recipient and source with C3 evaluation modules")
    x = bank["dev"]["x"][:N]
    if len(x) != N or N % BATCH:
        raise ValueError("incomplete diagnostic inputs")
    source_bank, strict = _tools()
    with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
        predictions = _predict(linked,controller,source,reader,x,source_bank)
    # First access to labels. All candidate grids and reader choices are final.
    results = _grade(x,bank["dev"]["y"][:N],predictions,strict)
    return dict(seed=17,split="dev",file_start=768,file_stop_exclusive=768+N,layouts=N,batch=BATCH,
        workers=N*K,paired_panels=2*N,solver_steps_per_layout=(2+len(ARMS))*K*rollout.DEPTH,
        first_draw=FIRST_DRAW,batch_stride=100,offsets=dict(A=0,B=20,recipient=40),
        notes=["Panel names give protected set then visible history. Off disables both writes.",
               "Sensitivity counts compare A with each other condition. Gains favor the other condition.",
               "Repeat replays A. Permuted rotates all A histories. Joint permutation also rotates protected grids.",
               "first_B and second_B substitute B at one call. Only second_B holds the first write fixed.",
               "TV is total variation of the digit probabilities per cell. RMS covers all cast embedding components.",
               "Matched contrasts favor same-set advice. Two panels per layout share recipient noise.",
               "Exploratory development counts only."],**results)
