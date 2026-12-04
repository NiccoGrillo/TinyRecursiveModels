"""Fixed 432 high-update observational audit of released TRM on full Sudoku."""
import gzip
import json
import time

import numpy as np
import torch

from experiments.anchor_revision.trm_actions import scores
from experiments.anchor_revision.trm_data import batch_for, parser, setup
from experiments.decision_stability.model import sha256


@torch.inference_mode()
def main():
    args = parser().parse_args()
    adapter, data = setup(args)
    start = time.monotonic()
    rows = []
    for i in range(0, 24, args.batch):
        sl = slice(i, min(i+args.batch, 24))
        x, y, ids = (data["dev_" + k][sl] for k in ("x", "y", "ids"))
        batch = batch_for(x, args.device)
        state = adapter.initial(batch)
        context = adapter.outer_context(batch)
        history = []
        for _ in range(432):
            state, logit = adapter.outer_step(state, batch, context=context)
            history.append(logit.float().cpu().numpy())
        z = np.stack(history, 1)
        prob, soft = scores(z)
        for j, uid in enumerate(ids):
            mask = x[j] == 1
            pred = z[j].argmax(-1)
            ok = pred == y[j]
            # Earliest step after which the cell is correct through the fixed end.
            last_wrong = np.where(ok, 0, np.arange(1,433)[:,None]).max(0)
            cells = []
            for pos in np.flatnonzero(mask):
                p100 = prob[j,99,pos]
                p10 = prob[j,9,pos]
                cells.append(dict(cell=int(pos), correct100=bool(ok[99,pos]), correct432=bool(ok[-1,pos]),
                    persistent81_100=bool((pred[80:100,pos] == pred[99,pos]).all()),
                    p10=float(p10.max()),soft10=float(soft[j,9,pos].max()),
                    entropy10=float(-(p10*np.log(p10)).sum()),
                    correct10=bool(ok[9,pos]),p100=float(p100.max()),soft100=float(soft[j,99,pos].max()),
                    entropy100=float(-(p100*np.log(p100)).sum()),
                    first_sustained=int(last_wrong[pos]+1) if last_wrong[pos]<432 else None))
            rows.append(dict(id=str(uid), cells=cells,exact={str(t):bool(ok[t-1].all())
                for t in (3,9,24,48,99,100,200,300,400,432)}))
    cells = [c for r in rows for c in r["cells"]]
    strict = [c for c in cells if c["persistent81_100"] and c["p100"]>=.9]
    payload = dict(source=sha256(__file__), data=sha256(args.data), weights=sha256(args.weights),
        precision="bfloat16",device=args.device,phase="high-state updates, three per macro, no resets",
        n=24, blanks=len(cells), summary=dict(exact={t:sum(r["exact"][t] for r in rows) for t in rows[0]["exact"]},
        strict_correct=sum(c["correct100"] for c in strict),strict_wrong=sum(not c["correct100"] for c in strict),
        strict_wrong_end_correct=sum(not c["correct100"] and c["correct432"] for c in strict),
        first_sustained_after300=sum(c["first_sustained"] is not None and c["first_sustained"]>300 for c in cells),
        wrong_final=sum(not c["correct432"] for c in cells)),elapsed=time.monotonic()-start, rows=rows)
    with gzip.open(args.out/"trm-long.json.gz","wt") as out:
        json.dump(payload,out,separators=(",",":"))
    print(payload["summary"], flush=True)


if __name__=="__main__":
    main()
