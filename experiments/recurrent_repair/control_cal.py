"""Pick equal-clue controls by the complete calibration search, with no test inputs."""
from time import perf_counter
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import atomic
from experiments.live_pairing.execute import SIZE
from .bank import init, sources, read
from .evaluate import fits, binary, signature
from .replicate import FILES as ORIGINAL
from .control import solve, PLAIN, PRIOR
from .snapshot import FILES

LOCK = (*ORIGINAL,*FILES,"control.py","control_cal.py")
NAMES = (*PLAIN,*PRIOR)


def select(waves):
    assert [r["wave"] for r in waves]==list(range(16))
    total = {k:sum(sum(w["answers"][k]) for w in waves) for k in NAMES}
    return total,tuple(max(family,key=total.get) for family in (PLAIN,PRIOR))


@torch.inference_mode()
def main():
    a = arguments()
    assert a.mode in (0,1)
    start = perf_counter()
    model,base,meta = init(a)
    nets = fits(a.out.parent)
    cal,y = read(a,"cal",base)
    meta.update(sources=sources(LOCK),waves=[])
    for j in range(8*a.mode,8*(a.mode+1)):
        sl = slice(j*SIZE,(j+1)*SIZE)
        q = solve(model,cal[sl],nets,NAMES)
        for t,f in q["info"].items():
            trial = f["trial"]
            x = torch.as_tensor(cal[sl][f["ids"]],device=trial.device)
            changed = trial!=x[None,:,None]
            assert ((x[None,:,None]==1)|~changed).all() and (changed.sum(-1)==5).all()
            assert ((trial[:,:,0]!=trial[:,:,1]).sum(-1)==1).all()
        group = dict(wave=j,grid=signature(q["grid"]),answers={},work={})
        for i,k in enumerate(NAMES):
            group["answers"][k] = binary((q["grid"][i]==y[sl]).all(1))
            group["work"][k] = int(q["work"][i].sum())
        meta["waves"].append(group)
        print("cal",j,round(perf_counter()-start,1),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    atomic(a.out/"control_cal.json",meta)


if __name__=="__main__":
    main()
