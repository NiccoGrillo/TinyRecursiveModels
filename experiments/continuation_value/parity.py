"""Recheck only the two flagged Apple GPU batches, never train or update a model."""
import json
import numpy as np
import torch

from experiments.anchor_revision.trm_data import parser, setup
from experiments.decision_stability.model import sha256
from .learn import load, restore, records
from .deploy import run
from .roll import HERE,collect


@torch.inference_mode()
def main():
    args = parser().parse_args()
    torch.set_num_threads(2)
    model,_ = setup(args)
    net = restore(args.out)["joint-17"]
    _,ids,data = load(args.out,"fresh")
    choices = net(*records(data,"joint"))[0].argmax(1)
    errors = json.loads((HERE/"timing.json").read_text())["parity_errors"]
    cases = []
    with np.load(args.out/"fresh.npz") as f:
        x,y = f["x"],f["y"]
    for uid in errors:
        k = ids.index(uid)
        i = k//args.batch*args.batch
        part = slice(i,i+args.batch)
        out,ready,live = run(model,net,x[part],args.device,"joint")
        _,features,replay = collect(model,x[part],args.device,True)
        j = int((~data["ready"][:k]).sum())
        l = int((~ready[:k-i]).sum())
        before = data["option_grids"][j,choices[j]]
        after = out[k-i]
        full = replay["options"][l,choices[j]]
        answer = torch.as_tensor(y[k])
        cases.append(dict(id=uid,active_batch=int((~ready).sum()),offline_choice=int(choices[j]),
                        live_choice=int(live[l]),changed_cells=int((before!=after).sum()),
                        full_replay_equal=bool(torch.equal(before,full)),
                        same_observations=bool(torch.equal(features["p8"][l],data["p8"][j])),
                        offline_correct=int((before==answer).sum()),live_correct=int((after==answer).sum())))
    audit = dict(source=sha256(__file__),timing=sha256(HERE/"timing.json"),cases=cases)
    (HERE/"parity.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(cases)


if __name__=="__main__":
    main()
