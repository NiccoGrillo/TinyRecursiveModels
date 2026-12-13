"""Run one arm, with all fits selected before the fresh population is read."""
import json
from time import perf_counter

import torch

from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256
from .bank import options, atomic, HERE
from .model import WorkspaceWrite, ARMS, batch, blank_loss, inject, read, train_pass

SEEDS = (17,43,107)


def subset(data,i):
    return {k:v[i] for k,v in data.items()}


def load(args,meta,split):
    file = args.bank/(split+".pt")
    path = args.bank/(split+"-index.json")
    assert sha256(file)==meta[split]["sha"] and sha256(path)==meta[split]["index"]
    data = torch.load(file,weights_only=True,map_location="cuda")
    return data,json.loads(path.read_text())


@torch.no_grad()
def evaluate(model,writer,source,mode="aligned"):
    all_rows = []
    total = 0.
    for off in range(0,len(source["x"]),32):
        data = subset(source,slice(off,off+32))
        x,y = data["x"],data["y"]
        st,delta = writer(data,mode)
        if mode=="aligned":
            _,swapped = writer(data,"swap")
            assert torch.equal(swapped,delta)
            if writer.arm=="unordered":
                assert torch.equal(writer(data,"cross")[1],delta)
        b = batch(x)
        state,z,dose = inject(model,st,b,delta)
        if mode=="zero":
            actual,output = model.step(st,b)
            for p,q in ((actual.z_H,state.z_H),(actual.z_L,state.z_L),(z,output)):
                if not torch.equal(p,q):
                    raise ValueError("Zero dose forward mismatch")
        if writer.arm=="bound" and mode=="aligned":
            changed = (writer(data,"cross")[1]!=delta).flatten(1).any(1)
        else:
            changed = torch.zeros(len(x),dtype=torch.bool,device=x.device)
        conf,i = data["c8"].max(1)
        idx = torch.arange(len(x),device=x.device)
        pred = data["y8"][idx,i]
        saved = (pred==y).all(1)
        ever = torch.zeros_like(saved)
        selected = torch.full_like(i,8)
        blank = x==1
        for t in range(9,15):
            if t>9:
                state,z = model.step(state,b)
            current = z.argmax(-1)
            ever |= (current==y).all(1)
            confidence = (read(z)[...,2:].amax(-1)*blank).sum(-1)/blank.sum(-1)
            better = confidence>conf
            pred = torch.where(better[:,None],current,pred)
            selected = torch.where(better,t,selected)
            conf = torch.maximum(conf,confidence)
        total += float(blank_loss(z,x,y))*len(x)
        all_rows.append(torch.stack(((pred==y).sum(1),(current==y).sum(1),ever.long(),
                                     saved.long(),selected,changed.long()),-1).cpu())
    rows = torch.cat(all_rows)
    return dict(exact=int((rows[:,0]==81).sum()),loss=total/len(rows),rows=rows.tolist())


def fit(args,model,train,cal,seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+1313)
    writer = WorkspaceWrite(model.config.hidden_size,args.arm).cuda()
    opt = torch.optim.AdamW(writer.parameters(),lr=.001,weight_decay=.01)
    bad = (~train["any8"]).nonzero().flatten().cpu()
    good = train["any8"].nonzero().flatten().cpu()
    assert len(bad) and len(good)
    if seed==17:
        evaluate(model,writer,cal,"zero")
    best = None
    curve = []
    running = []
    norm = torch.tensor(0.)
    start = perf_counter()
    for step in range(513):
        if step:
            i = torch.cat([pool[torch.randint(len(pool),(k,),generator=gen)]
                           for pool,k in ((bad,12),(good,4))]).cuda()
            d = subset(train,i)
            first,second,norm = train_pass(model,writer,d)
            loss = (first+2*second)/3
            if step==1:
                grad = torch.autograd.grad(second,writer.decode[-1].weight,retain_graph=True)[0]
                downstream = float(grad.norm())
                if not torch.isfinite(grad).all() or downstream==0:
                    raise ValueError("No gradient from the second complete macro")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(writer.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            running.append(loss.detach())
            if step in (1,32,64):
                print(args.arm,seed,step,float(loss),float(norm),float(g),flush=True)
        if step%128==0:
            with torch.no_grad():
                result = evaluate(model,writer,cal)
            if step and norm.item()==0:
                raise ValueError("Write vanished in BF16")
            entry = dict(step=step,cal_exact=result["exact"],cal_loss=result["loss"],
                         train_loss=float(torch.stack(running).mean()) if running else None,
                         dose=float(norm),seconds=perf_counter()-start)
            running.clear()
            print(args.arm,seed,entry,flush=True)
            curve.append(entry)
            quality = (result["exact"],-result["loss"])
            if best is None or quality>best:
                best = quality
                chosen = step
                state = {k:v.cpu().clone() for k,v in writer.state_dict().items()}
    file = args.out/f"seed-{seed}.pt"
    torch.save(state,file)
    record = dict(seed=seed,arm=args.arm,chosen=chosen,curve=curve,macro10_gradient=downstream,
                  trainable=sum(p.numel() for p in writer.parameters()),available=[len(bad),len(good)],
                  checkpoint=sha256(file),seconds=perf_counter()-start)
    atomic(args.out/f"seed-{seed}.json",record)
    return state


def main():
    args = options()
    if args.arm not in ARMS:
        raise ValueError(args.arm)
    model,_ = setup(args)
    meta = json.loads((args.bank/"bank.json").read_text())
    assert meta["protocol"]==sha256(HERE/"PROTOCOL.md") and meta["source"]==sha256(HERE/"bank.py")
    assert meta["weights"]==sha256(args.weights) and meta["config"]==sha256(args.config)
    train,_ = load(args,meta,"train")
    cal,_ = load(args,meta,"cal")
    states = {seed:fit(args,model,train,cal,seed) for seed in SEEDS}
    del train,cal
    fresh,index = load(args,meta,"fresh")
    modes = ["aligned"]
    if args.arm=="bound":
        modes += ["zero","cross","left","right","donor"]
    results = {}
    for seed,values in states.items():
        w = WorkspaceWrite(model.config.hidden_size,args.arm).cuda()
        w.load_state_dict(values)
        results[seed] = {m:evaluate(model,w,fresh,m) for m in modes}
        print(seed,{m:s["exact"] for m,s in results[seed].items()},flush=True)
    data = dict(arm=args.arm,results=results,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                peak_cuda=torch.cuda.max_memory_allocated(),bank=sha256(args.bank/"bank.json"),
                sources={f:sha256(HERE/f) for f in ("train.py","model.py","PROTOCOL.md","run.slurm")},
                columns=["saved_count","last_count","ever_correct","initial_saved_exact","chosen_step","cross_changed"])
    if args.arm=="bound":
        data["index"] = index
        data["controls"] = {k:fresh[k].tolist() for k in ("serial","parent","confidence","equal","any_lane","any8")}
    atomic(args.out/"result.json",data)


if __name__=="__main__":
    main()
