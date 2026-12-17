"""Fresh, fixed-shape counterfactuals using the previously verified generator."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from experiments.adaptive_depth.replicate import arguments
from experiments.anchor_revision.trm_data import setup
from experiments.released_digits.bank import build, torch
from experiments.decision_stability.model import sha256

HERE = Path(__file__).parent
FILES = ("DESIGN.md","generate.py","cohort.py","cohort.json","ids.json.gz",
         "run.slurm","../released_digits/bank.py","../released_digits/audit.py")
WIDTH = 12288


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    meta = json.loads((HERE/"cohort.json").read_text())
    assert sha256(a.fresh)==meta["sha"] and sha256(HERE/"ids.json.gz")==meta["ids"]
    assert sha256(a.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    model,base = setup(a)
    expected = json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))
    with np.load(a.fresh,allow_pickle=False) as io:
        assert len(expected)==WIDTH*4 and io["ids"].tolist()==expected
        assert not set(expected)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        first = a.mode*WIDTH
        sl = slice(first,first+WIDTH)
        x,y = io["x"][sl],io["y"][sl]
    table,paid = build(model,x,y,first,False)
    assert (table["stage"]==1).all()
    assert len(set(table["index"]))==len(table["index"])
    target = a.out/"fresh.npz"
    np.savez(target,**table)
    record = dict(shard=a.mode,first=first,n=WIDTH,paid=paid,histories=len(table["index"]),
          source=sha256(a.fresh),sha=sha256(target),checkpoint=sha256(a.weights),
          sources={k:sha256(HERE/k) for k in FILES},seconds=perf_counter()-start,
          peak_cuda=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
          torch=str(torch.__version__))
    (a.out/"fresh.json").write_text(json.dumps(record,indent=2)+"\n")
    print("verified",record,flush=True)


if __name__=="__main__":
    main()
