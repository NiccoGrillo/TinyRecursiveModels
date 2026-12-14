"""Reviewer-requested post hoc decompositions of the first fork."""
import json
import numpy as np
from .report import FILES,load,paired,select_serial


def witnesses(raw,ids):
    correct = raw["correct"]
    good = correct==81
    main = raw["active"]&~good[:,0]
    digits = good[:,6:15]
    truth = raw["true_rank"]
    row = np.arange(len(truth))
    serial = select_serial(raw["score"],good,4)
    top = paired(raw["score"],good)[0][:,0]
    right = digits[row,truth]
    true_top = (truth<2)&right
    wrong_required = top&~true_top
    via_true = main&top&true_top
    only_partner = main&wrong_required&(truth<2)
    neither = main&top&(truth>=2)
    assert np.array_equal(via_true|only_partner|neither,main&top)
    assert np.array_equal(serial[main],good[main,4])
    solved_lower = digits[:,2:].any(1)
    first = {}
    conditions = dict(
        lone_wrong_leader=(truth>=2)&digits[:,0]&~digits[:,1:].any(1)&~good[:,:6].any(1),
        wrong_top_unique=wrong_required&~solved_lower&~good[:,:6].any(1),
        lost_to_unedited=~top&good[:,2],lost_to_serial=~top&serial,
        wrong_top_needed_vs_serial=wrong_required&~serial,
        top_unique_vs_serial=wrong_required&~serial&~solved_lower)
    for k,m in conditions.items():
        where = np.flatnonzero(main&m)
        item = dict(n=len(where))
        if len(where):
            i = int(where[0])
            item.update(i=i,id=ids[i][:16],true_rank=int(truth[i])+1,correct=correct[i,:15].tolist(),
                        selected_exact=bool(top[i]),scores=raw["score"][i,:15].tolist())
        first[k] = item
    return dict(n=int(main.sum()),wins_via_true=int(via_true.sum()),wins_only_wrong_partner=int(only_partner.sum()),
                wins_both_wrong=int(neither.sum()),examples=first)


if __name__=="__main__":
    d,_,ids = load()
    report = witnesses(d,ids)
    (FILES/"witness.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print({k:v if k!="examples" else {a:b["n"] for a,b in v.items()} for k,v in report.items()})
