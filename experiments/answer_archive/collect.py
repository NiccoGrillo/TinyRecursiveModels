"""Generate immutable ordinary candidates for learning the comparison, GH200 only."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from backbone import step, fresh, energy
from branches import load_base, prime, Branches
from feedback import verify, SCORER
from io_utils import sources, start, table, manifest, save_json, digest
from metrics import score

SEEDS = (17,53)
TIMES = (42,84,168)
K = 8
BATCH = 16


@torch.no_grad()
def simulate(base,tokens,seed,archive=True):
    """Same draws and B packing as the control, omitting all unused controller work."""
    n = len(tokens)
    x = base.input_embeddings(tokens).repeat(K,1,1)
    first = x[:K*n//2]
    torch.cuda.manual_seed(seed)
    z = fresh(base,x)
    log = []
    for seg in range(1,5):
        torch.cuda.manual_seed(seed+seg)
        for t in range(30):
            z = step(base,z,x)
        a,b = z.chunk(2)
        for t in range(12):
            ea,eb = [.4*torch.randn_like(v.unflatten(0,(K//2,n))).flatten(0,1) for v in (a,b)]
            a,b = step(base,a,first,ea),step(base,b,first,eb)
        z = torch.cat((a,b))
        if seg==4 or (archive and seg*42 in TIMES):
            # Preserve the endpoint arithmetic and tie order of the conditional evaluator.
            def proposal(w):
                e = energy(base,w,first).reshape(K//2,n)
                grid = base.decode(w).argmax(-1).unflatten(0,(K//2,n)).byte()
                return e,grid
            def stack(u,v):
                return torch.stack((u,v),dim=1).flatten(0,1).transpose(0,1).contiguous()
            (ea,ga),(eb,gb) = proposal(a),proposal(b)
            log.append((stack(ea,eb),stack(ga,gb)))
    e,g = (torch.cat(parts,1) for parts in zip(*log))
    winner = e.argmin(1)
    answer = g[torch.arange(n,device=g.device),winner]
    return e,g,answer


@torch.no_grad()
def parity(model,tokens,seed):
    native = simulate(model.base,tokens,seed)
    torch.cuda.manual_seed(seed)
    state = model.start(tokens,K)
    for t in range(1,5):
        torch.cuda.manual_seed(seed+t)
        out = model(tokens,state,mode="never")
        state = out.state
        if t*42 in TIMES:
            j = TIMES.index(t*42)*K
            for source,ref in ((out.native,0),(out.acted,1)):
                assert torch.equal(native[0][:,j+ref:j+K:2],source.energy.T)
                assert torch.equal(native[1][:,j+ref:j+K:2],source.grid().transpose(0,1))
    direct = simulate(model.base,tokens,seed,False)
    for x,y in zip(native[:2],direct[:2],strict=True):
        assert torch.equal(x[:,-K:],y)


def latency(base,dev,seed):
    torch.cuda.synchronize()
    stats = []
    for j in range(12):
        pair = {}
        for archive in ((False,True) if j%2==0 else (True,False)):
            tick = time.perf_counter()
            simulate(base,dev[j*BATCH:(j+1)*BATCH],seed+j*100,archive)
            torch.cuda.synchronize()
            pair["archive" if archive else "terminal"] = time.perf_counter()-tick
        stats.append(pair)
    return stats


def generate(data,run):
    start(run,77137)
    verify()
    from evaluators import maze_path
    train,dev = [table(data,k,"question") for k in ("train","dev")]
    results = []
    for i,seed in enumerate(SEEDS):
        base = load_base(data,seed).cuda().eval()
        prime(base)
        model = Branches(base,"peer").cuda().eval()
        parity(model,dev[:16],77138+seed)
        print("parity",seed)
        times = latency(base,dev,1771200+seed)
        print("timing",seed,np.mean([p["archive"] for p in times])/BATCH)
        for split,board,beg,n in (("dev",dev,256+256*i,256),("train",train,8192*i,8192)):
            x = board[beg:beg+n]
            root = 8100000+seed*10000+(0 if split=="train" else 60000)
            grids,energies = [],[]
            tick = time.monotonic()
            for j in range(0,n,BATCH):
                e,g,_ = simulate(base,x[j:j+BATCH],root+100*(j//BATCH))
                grids.append(g.cpu().numpy())
                energies.append(e.cpu().numpy())
                if (j+BATCH)%512==0:
                    print("pool",seed,split,j+BATCH,round(time.monotonic()-tick,2))
            seconds = time.monotonic()-tick
            g,e = np.concatenate(grids),np.concatenate(energies)
            assert np.isfinite(e).all()
            x_np = x.cpu().numpy().astype("uint8")
            y_np = table(data,split,"answer")[beg:beg+n].cpu().numpy()
            scores = score(g[None],x_np,y_np,maze_path)
            labels = scores["strict"][0]
            filename = run/f"{split}_{seed}.npz"
            np.savez_compressed(filename,grids=g,energy=e,x=x_np,strict=labels)
            info = dict(seed=seed,split=split,first=beg,n=n,root=root,sha=digest(filename),
                        data=manifest(split)["sha256"],seconds=seconds,positives=int(labels.sum()),
                        any=int(labels.any(1).sum()),mixed=int((labels.any(1)&~labels.all(1)).sum()),
                        layouts_per_call=BATCH,terminal=int(labels[np.arange(n),16+e[:,16:].argmin(1)].sum()),
                        archive=int(labels[np.arange(n),e.argmin(1)].sum()))
            if split=="dev":
                info["clock"]=times
            results.append(info)
            print("record",seed,split,info["terminal"],info["archive"],info["mixed"])
        del base,model
    save_json(run/"summary.json",dict(code=sources(),scorer=SCORER,rows=results,times=TIMES))
    print("complete",run.name)


if __name__=="__main__":
    generate(Path(sys.argv[1]),Path(sys.argv[2]))
