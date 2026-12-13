"""Evaluate the frozen, full-input intervention and all predeclared controls."""
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for, parser, setup
from experiments.decision_stability.model import sha256
from .forecast import fields, potential_fields, reload_heads, tensor_products
from .reader import assigned, decisions, predicted, reset_answer, solve
from .trajectories import HERE, macro, prepare, probability, read_public, release


def selectors(model, branches, original, x):
    state, _ = macro(model, branches, original, 2)
    state, logits = model.outer_step(state, original)
    p = probability(logits).cpu().unflatten(0,(len(x),2))
    predictions = logits.argmax(-1).cpu().unflatten(0,(len(x),2))
    blank = (x == 1)[:,None,:]
    value = (p.amax(-1)*blank).sum(-1) / blank.sum(-1)
    select = predictions[torch.arange(len(x)), value.argmax(1)]
    return dict(selector=select, first_lane=predictions[:,0], second_lane=predictions[:,1])


def labels_at_three(model, state4, x, features, device):
    pivot = features["pivot"]
    order = features["p4"].argsort(dim=-1, descending=True, stable=True)
    third = order[torch.arange(len(x)), pivot, 2]+2
    private = x.copy()
    private[np.arange(len(x)),pivot.numpy()] = third.numpy()
    t = batch_for(private,device)
    s, z1 = model.outer_step(state4,t)
    for _ in range(2):
        s, _ = model.outer_step(s,t)
    _, z6 = model.step(s,batch_for(x,device))
    return third, probability(z1).cpu(), probability(z6).cpu()


def forecast_suite(batch, heads, controls):
    context, signed = fields(batch)
    direct = fields(batch, probes=False)
    potentials = potential_fields(batch)
    result = dict(scalar=controls["scalar"]*signed[...,0],
                  ridge=signed @ controls["ridge"],
                  interaction=tensor_products(context,signed) @ controls["interaction"])
    for key,head in heads.items():
        family = key.split("-")[0]
        inp = {"probe":(context,signed), "potential":potentials, "direct":direct}[family]
        result[key] = head(*inp)
    return result


def error_ledger(features, third, heads, controls):
    candidate, first, deep = third
    choices = torch.cat((features["pair"], candidate[:, None]),1)
    short = torch.cat((features["first"], first[:,None]),1)
    full = torch.cat((features["deep"], deep[:,None]),1)
    pos = torch.arange(81)[None,:]
    pivot = features["pivot"][:,None]
    allowed = (features["x"] == 1) & (pos != pivot)
    different = (pos//9 != pivot//9) & (pos%9 != pivot%9)
    outside_box = (pos//27 != pivot//27) | ((pos%9)//3 != (pivot%9)//3)
    remote = allowed & different & outside_box
    cycle = {}
    report = {}
    for i,j,tag in ((0,1,"ab"),(1,2,"bc"),(2,0,"ca")):
        pair = choices[:,[i,j]]
        data = dict(features, pair=pair, first=short[:,[i,j]])
        estimates = forecast_suite(data, heads, controls)
        outcome = full[:,i] - full[:,j]
        estimates["zero"] = torch.zeros_like(outcome)
        for key,v in {**estimates, "measured":outcome}.items():
            cycle[key] = cycle.get(key, 0) + v
        masks = {tag:allowed[...,None]}
        if tag == "ab":
            digit = torch.arange(2,11)[None,None,:]
            contrast = (digit!=pair[:,0,None,None]) & (digit!=pair[:,1,None,None])
            masks["other_digits"] = allowed[...,None] & contrast
            masks["remote"] = remote[...,None]
            masks["remote_other"] = remote[...,None] & contrast
        for group,mask in masks.items():
            report[group] = {k:((v-outcome).double().square()*mask).sum((1,2)).tolist()
                             for k,v in estimates.items()}
    report["closure"] = {k:(v.double().square()*allowed[...,None]).sum((1,2)).tolist()
                         for k,v in cycle.items()}
    if not all(torch.isfinite(v).all() for v in cycle.values()):
        raise RuntimeError("Nonfinite predictions")
    return report


def run_batch(model, x, heads, controls, selected, device):
    state4, original, first, private, core = prepare(model, x, device)
    core["x"] = torch.from_numpy(x)
    branches, score, repeated = release(model, first, private, original)
    deep = probability(score).cpu().unflatten(0,(len(x),2))
    raw = score.argmax(-1).cpu().unflatten(0,(len(x),2))
    directions = {kind:predicted(core, heads[key], kind) for kind,key in selected.items()}
    swapped = assigned(core, [1,0])
    reverse = predicted(swapped, heads[selected["probe"]], "probe")
    if not torch.equal(reverse, -directions["probe"]):
        raise AssertionError("Joint branch permutation failed")
    directions.update(raw=core["first"][:,0]-core["first"][:,1], deep=deep[:,0]-deep[:,1],
                      history=core["p4"]-core["p3"])
    state6, z6 = macro(model, state4, original, 2)
    p6 = probability(z6).cpu()
    masks, abstain = decisions(core, p6, directions)
    placebo,_ = decisions(swapped, p6, {"probe":reverse})
    if not torch.equal(masks["probe"], placebo["probe"]):
        raise AssertionError("Joint permutation changed a write")
    pred = dict(parent6=z6.argmax(-1).cpu(), shadow_a=raw[:,0], shadow_b=raw[:,1])
    pred.update(selectors(model,branches,repeated,core["x"]))
    parent = state6
    for t in range(7,17):
        parent, logits = model.step(parent,original)
        if t in (12,13,16):
            pred["native"+str(t)] = logits.argmax(-1).cpu()
    for name, mask in masks.items():
        edited = reset_answer(model, state6, mask)
        _, after = macro(model,edited,original,6)
        pred[name] = after.argmax(-1).cpu()
    third = labels_at_three(model, state4, x, core, device)
    report = error_ledger(dict(core, deep=deep),third,heads,controls)
    return pred, report, masks, abstain, core["pivot"]


def rows_for_batch(ids, pred, errors, masks, abstain, pivot, y):
    """Solutions enter only after every model prediction has been generated."""
    labels = torch.as_tensor(y)
    ok = {k:v == labels for k,v in pred.items()}
    rows = []
    for i,uid in enumerate(ids):
        selected = masks["probe"][i]
        remote = ~selected
        remote[pivot[i]] = False
        row = dict(id=str(uid), abstain=bool(abstain[i]), pivot=int(pivot[i]),
                   selected=selected.nonzero().flatten().tolist(),
                   count={k:int(v[i].sum()) for k,v in ok.items()},
                   masks={k:int((v[i]!=selected).sum()) for k,v in masks.items()},
                   stitch=bool((ok["first_lane"][i]|ok["second_lane"][i]).all()),
                   pre_stitch=bool((ok["shadow_a"][i]|ok["shadow_b"][i]).all()),
                   remote_gain=int((ok["probe"][i] & ~ok["native12"][i] & remote).sum()),
                   remote_loss=int((~ok["probe"][i] & ok["native12"][i] & remote).sum()),
                   errors={g:{k:v[i] for k,v in item.items()} for g,item in errors.items()})
        rows.append(row)
    return rows


@torch.inference_mode()
def main():
    args = parser().parse_args()
    torch.set_num_threads(2)
    lock = json.loads((args.out/"frozen.json").read_text())
    assert sha256(args.out/"heads.pt") == lock["checkpoint"]
    assert sha256(HERE/"PROTOCOL.md") == lock["protocol"]
    assert sha256(HERE/"forecast.py") == lock["forecast"]
    heads, controls = reload_heads(args.out)
    model, base = setup(args)
    x, ids = read_public(args, "fresh", base)
    y = np.load(args.out/"fresh.npz")["y"]
    start = perf_counter()
    rows = []
    for i in range(0,len(ids),args.batch):
        part = slice(i,i+args.batch)
        batch = run_batch(model, x[part], heads, controls, lock["selected"], args.device)
        if i == 0:
            live, mask = solve(model, heads[lock["selected"]["probe"]], x[part], args.device)
            assert torch.equal(live,batch[0]["probe"]) and torch.equal(mask,batch[2]["probe"])
        rows.extend(rows_for_batch(ids[part], *batch, y[part]))
        if len(rows) % 64 == 0:
            print("parents", len(rows), round(perf_counter()-start,1), flush=True)
    files = ("evaluate.py","forecast.py","trajectories.py","reader.py","frozen.json","cohort.json")
    result = dict(rows=rows, sources={f:sha256(HERE/f) for f in files}, device=args.device,
                  torch=torch.__version__, batch=args.batch, elapsed=perf_counter()-start,
                  device_path_parity=True, joint_swap_parents=len(rows))
    content = json.dumps(result, allow_nan=False, separators=(",",":")).encode()
    (args.out/"evaluation.json.gz").write_bytes(gzip.compress(content,mtime=0))
    print("complete",len(rows),flush=True)


if __name__ == "__main__":
    main()
