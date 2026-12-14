"""Evaluate the frozen readers on a bank held away from training and calibration."""
from time import perf_counter
import gzip
import json
import os

import torch
from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from .fit import banks,sources,predict,features,policy,SEEDS
from .chooser import ARMS,Chooser,ACTIONS


def product(scores):
    """Probability proxy for either full assignment under independent sites."""
    a = torch.tensor(ACTIONS,device=scores.device)
    first,second = a.unbind(2)
    x,y = scores[:,first],scores[:,second]
    return torch.where(first==second,x,x*y).sum(2)


def decisions(scores):
    return dict(action=scores.argmax(1).tolist(),
                orientation=scores[:,4:].reshape(-1,6,2).argmax(2).tolist())


def choices(data,root,ids):
    output = {}
    timings = {}
    model = Chooser().cuda()
    rows = torch.arange(len(data["index"]),device="cuda")
    rank = data["symbols"].flatten(1).long()
    mass = data["hist"][rows[:,None],2,data["sites"].repeat_interleave(2,dim=1),rank].float()
    output["mass"] = [decisions(product(mass))]
    for n,job in enumerate(ids.split(",")):
        base = root/job
        meta = json.loads((base/"fit.json").read_text())
        assert meta["seed"]==SEEDS[n] and meta["sources"]==sources()
        for arm in ARMS:
            path = base/(arm+".pt")
            assert meta["models"][arm]["sha"]==sha256(path)
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
            for k in ([arm,"cross","parent"] if arm=="joint" else [arm]):
                name = ("zero" if k=="parent" else k) if arm=="joint" else arm
                torch.cuda.synchronize()
                start = perf_counter()
                x = features(data,k)
                logits,aux = predict(model,x)
                assert torch.isfinite(logits).all() and torch.isfinite(aux).all()
                choice = decisions(policy(logits))
                torch.cuda.synchronize()
                timings.setdefault(name,[]).append(perf_counter()-start)
                output.setdefault(name,[]).append(choice)
                if arm=="parent":
                    output.setdefault("predicted",[]).append(decisions(product(aux.sigmoid())))
                if arm in ("parent","joint"):
                    output.setdefault(arm+"_early",[]).append(decisions(logits[:,:,0]))
    assert n==2
    return output,timings


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    fitted = os.environ["NINE_FITS"]
    table = os.environ["NINE_BANKS"]
    part = banks(a.out.parent,table,"test")
    inputs = {k:v for k,v in part.items() if k not in ("prior","truth","outcome","covered")}
    moves,timing = choices(inputs,a.out.parent,fitted)
    # First use of reference information on these frozen decisions.
    inc = (part["symbols"]==part["truth"].long()[:,:,None]).any(-1)
    summary = dict(bank=table,fits=fitted,check=sources(),moves=moves,read_seconds=timing,
                index=part["index"].tolist(),prior=part["prior"].tolist(),included=inc.tolist(),
                outcome=part["outcome"].byte().tolist(),covered=part["covered"].tolist(),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    result = a.out/"decisions.json.gz"
    result.write_bytes(gzip.compress(json.dumps(summary,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print("verified",sha256(result),flush=True)


if __name__=="__main__":
    main()
