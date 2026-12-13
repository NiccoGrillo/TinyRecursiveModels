"""Offline complete potential outcomes, plus isolated live inference primitives."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for, parser, setup
from experiments.conditional_response.trajectories import choose, macro, probability
from experiments.conditional_response.reader import reset_answer, top_set
from experiments.decision_stability.model import State, sha256

HERE = Path(__file__).parent
LOCK = ("roll.py", "PROTOCOL.md", "cohort.json")


def gather_state(state, i):
    return State(state.z_H[i], state.z_L[i])


def prefix(model, x, device):
    b = batch_for(x, device)
    state, z4 = macro(model, model.initial(b), b, 4)
    state, z6 = macro(model, state, b, 2)
    p4, p6 = probability(z4).cpu(), probability(z6).cpu()
    blank = torch.as_tensor(x) == 1
    stable = ~((p6.argmax(-1) != p4.argmax(-1)) & blank).any(1)
    ready = stable & (p6.amax(-1).masked_fill(~blank, 1).amin(1) > .90)
    return state, z6, p4, p6, ready


def view(logits, x):
    """Keep the original eleven-way answer. Score only the nine digit masses on blanks."""
    p = probability(logits).cpu()
    blank = torch.as_tensor(x) == 1
    confidence = (p.amax(-1)*blank).sum(-1)/blank.sum(-1)
    return p, confidence, logits.argmax(-1).cpu()


def fork(model, x, s6, p4, p6, device, resets=False):
    n = len(x)
    pivot, pair = choose(torch.as_tensor(x), p6)
    repeated = np.repeat(x, 3, 0)
    original = batch_for(repeated, device)
    state = gather_state(s6, torch.arange(n, device=device).repeat_interleave(3))
    if resets:
        allowed = torch.tensor(x) == 1
        skip = torch.zeros(n, dtype=torch.bool)
        cold = top_set(-p6.amax(-1), allowed, skip)
        moved = top_set((p6-p4).abs().sum(-1), allowed, skip)
        mask = torch.stack((torch.zeros_like(cold), cold, moved), 1)
        state = reset_answer(model, state, mask.flatten(0, 1))
        private = original
    else:
        test = repeated.copy()
        idx = np.arange(n)*3
        for j in (0, 1):
            test[idx+j+1, pivot.numpy()] = pair[:, j].numpy()
        private = batch_for(test, device)
    state, z7 = model.step(state, private)
    state, z8 = model.step(state, original)
    p8, conf, pred = view(z8, repeated)
    features = dict(x=torch.as_tensor(x), pivot=pivot, pair=pair, p4=p4, p6=p6,
                    p7=probability(z7).cpu().unflatten(0,(n,3)), p8=p8.unflatten(0,(n,3)))
    return state, features, conf.view(n,3), pred.view(n,3,-1)


def best(conf, pred):
    """Stable earlier-entry tie breaking. Candidate axis 1, any trailing dimensions."""
    index = conf.argmax(1)
    i = torch.arange(len(pred))
    return conf[i,index], pred[i,index]


def history(model, state, x, device, steps):
    b = batch_for(x, device)
    c, preds = [], []
    for _ in range(steps):
        state, z = model.step(state, b)
        _, conf, pred = view(z, x)
        c.append(conf)
        preds.append(pred)
    return torch.stack(c,1), torch.stack(preds,1)


def alternatives(model, x, state8, c8, y8, device, length=6):
    n = len(x)
    c, pred = history(model, state8, np.repeat(x,3,0), device, length)
    c, pred = c.view(n,3,length), pred.view(n,3,length,81)
    incumbent, prior = best(c8, y8)
    candidates = torch.cat((prior[:,None,None].expand(-1,3,1,-1), pred), 2)
    scores = torch.cat((incumbent[:,None,None].expand(-1,3,1), c), 2)
    _, extended = best(scores.flatten(0,1), candidates.flatten(0,1))
    # Common chronological order, then canonical lane order.
    ranks = torch.cat((c8[:,None], c[:,:,:2].transpose(1,2)), 1).flatten(1,2)
    grids = torch.cat((y8[:,None], pred[:,:,:2].transpose(1,2)), 1).flatten(1,2)
    _, equal = best(ranks, grids)
    return extended.view(n,3,-1), equal


def active_prefix(model, x, state, p4, p6, ready, device):
    i = (~ready).nonzero().flatten()
    return x[i.numpy()], gather_state(state,i.to(device)), p4[i], p6[i]


def collect(model, x, device, do_controls):
    state, z, p4, p6, ready = prefix(model,x,device)
    y6 = z.argmax(-1).cpu()
    data = dict(ready=ready, six=y6)
    if do_controls:
        c6 = view(z,x)[1]
        cs, ys = history(model,state,x,device,12)
        _, serial = best(torch.cat((c6[:,None],cs),1), torch.cat((y6[:,None],ys),1))
        data.update(serial=serial, end=ys[:,-1], native16=ys[:,9])
    if ready.all():
        return data, None, None
    ax, s6, a4, a6 = active_prefix(model,x,state,p4,p6,ready,device)
    s8, features, conf, pred = fork(model,ax,s6,a4,a6,device)
    options, equal = alternatives(model, ax, s8, conf, pred, device)
    choices = dict(options=options, equal=equal, at8=pred, conf=conf)
    if do_controls:
        sr, _, cr, yr = fork(model,ax,s6,a4,a6,device,resets=True)
        _, reset = alternatives(model,ax,sr,cr,yr,device,length=2)
        choices["reset"] = reset
    return data, features, choices


def sources():
    return {f:sha256(HERE/f) for f in LOCK}


@torch.inference_mode()
def extract(args, model, base, name):
    test = name == "fresh"
    path = args.out/(name+"-roll.npz")
    if test:
        source = args.out/"fresh.npz"
        assert sha256(source) == json.loads((HERE/"cohort.json").read_text())["held_sha"]
        lock = json.loads((args.out/"fit.json").read_text())
        assert lock["sources"] == sources() and lock["weights"] == sha256(args.out/"policy.pt")
        assert lock["learn"] == sha256(HERE/"learn.py")
        with np.load(source, allow_pickle=False) as fresh:
            x,y,ids = (fresh[k] for k in ("x","y","ids"))
    else:
        source = args.data
        x,y,ids = (base[name+"_"+k] for k in ("x","y","ids"))
    assert len(set(ids)) == {"train":4096,"cal":256,"fresh":1024}[name]
    start = perf_counter()
    saved = {}
    def add(key, data):
        saved.setdefault(key, []).append(data.cpu().numpy())
    for i in range(0,len(ids),args.batch):
        part = slice(i,i+args.batch)
        full, features, choices = collect(model,x[part],args.device,test)
        # Reference solutions enter scoring here after every counterfactual path.
        labels = torch.tensor(y[part])
        for k,v in full.items():
            add(k, v if k=="ready" else (v==labels).sum(-1))
        if features is not None:
            active = ~full["ready"]
            for k,v in features.items():
                add(k,v)
            for k,v in choices.items():
                if k == "conf":
                    add(k,v)
                else:
                    ref = labels[active]
                    add(k,(v == (ref[:,None] if v.ndim==3 else ref)).sum(-1))
            if test:
                add("option_grids",choices["options"])
        if (i+args.batch)%256 == 0:
            print(name, i+args.batch, round(perf_counter()-start,1), flush=True)
    data = {k:np.concatenate(v) for k,v in saved.items()}
    assert len(data["options"]) == (~data["ready"]).sum()
    np.savez_compressed(path, ids=ids, **data)
    record = dict(n=len(ids),active=len(data["options"]), sources=sources(), inputs=sha256(source),
                  weights=sha256(args.weights), config=sha256(args.config), batch=args.batch,
                  device=args.device, torch=torch.__version__, seconds=perf_counter()-start, cache=sha256(path))
    (args.out/(name+"-roll.json")).write_text(json.dumps(record,indent=2)+"\n")
    print(name, record, flush=True)


def main():
    arg = parser()
    arg.add_argument("--split",nargs="+",choices=("train","cal","fresh"),required=True)
    args = arg.parse_args()
    torch.set_num_threads(2)
    model, base = setup(args)
    for name in args.split:
        extract(args,model,base,name)


if __name__=="__main__":
    main()
