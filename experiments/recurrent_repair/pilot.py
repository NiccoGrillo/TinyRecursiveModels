"""Calibration only, with the completed pooled seed 17. All scores follow proposal."""
import json
from time import perf_counter
import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import atomic
from experiments.decision_stability.model import sha256
from experiments.live_pairing.execute import dispatch, SIZE
from .bank import init, sources, read
from .model import Repair
from .proposals import propose, digit_mass, OPTIONS
from .tail import live, predict
from .train import TRAIN_FILES, read_banks

EXTRA = ("PILOT.md","proposals.py","proposal.slurm","tail.py","pilot.py")


def select(model,x,net):
    b,s,rows,h,prior,grid,current = live(model,x,at_fork=True)
    inputs = b["inputs"][rows]
    z,_ = predict(net,inputs,h,"pooled")
    estimates = dict(pooled=z[:,-1].softmax(-1),mean=digit_mass(h[:,2:].mean(1)),parent=digit_mass(h[:,2]))
    answers = {"current":current}
    for key,q in estimates.items():
        for option in OPTIONS:
            answers[key+"/"+option] = propose(inputs,h[:,2],q,option)
    chosen = torch.stack(list(answers.values()))
    assert ((chosen==inputs[None,:,None])|(inputs[None,:,None]==1)).all()
    assert ((chosen[:, :,0]!=chosen[:,:,1]).any(-1)).all()
    released = []
    ids = rows.repeat_interleave(2)
    for block in chosen.split(6):
        _,_,score,g,_ = dispatch(model,b,s,ids.repeat(len(block)),block.reshape(-1,81))
        score,g = score.reshape(len(block),len(rows),2),g.reshape(len(block),len(rows),2,81)
        best = prior[None]
        out = grid[None]
        for k in range(2):
            better = score[:,:,k]>best
            out = torch.where(better[:,:,None],g[:,:,k],out)
            best = torch.maximum(best,score[:,:,k])
        released.append(out)
    return rows.cpu().numpy(),list(answers),torch.cat(released).cpu().numpy()


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    model,base,meta = init(a)
    x,y = read(a,"cal",base)
    check = read_banks(a.out.parent,"cal")
    folder = a.out.parent/"9545346"
    info = json.loads((folder/"train.json").read_text())
    assert info["seed"]==17 and info["sources"]==sources(TRAIN_FILES)
    path = folder/"pooled.pt"
    assert sha256(path)==info["models"]["pooled"]["sha"]
    net = Repair(np.zeros((4,81,81),np.float32))
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    net.cuda().eval()
    meta.update(sources=sources((*TRAIN_FILES,*EXTRA)),model=sha256(path),waves=[])
    for j in range(len(x)//SIZE):
        sl = slice(j*SIZE,(j+1)*SIZE)
        rows,names,outputs = select(model,x[sl],net)
        idx = rows+sl.start
        expected = np.searchsorted(check["index"],idx)
        assert np.array_equal(check["index"][expected],idx)
        assert np.array_equal(check["post"][expected],outputs[0])
        ok = (outputs==y[idx]).all(2)
        meta["waves"].append(dict(wave=j,index=idx.tolist(),
                                   answers={k:v.astype(int).tolist() for k,v in zip(names,ok,strict=True)}))
        print("verified",j,"seconds",round(perf_counter()-start,1),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    atomic(a.out/"pilot.json",meta)


if __name__=="__main__":
    main()
