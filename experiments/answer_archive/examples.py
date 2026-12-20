"""First ordinary cases of an earlier-only solution kept and a terminal win lost."""
import json
import numpy as np

from ..conditional_paths.report import EVIDENCE, ledger, one, sources
from .choices import panel


def examples():
    index,_=ledger(EVIDENCE,False)
    job = index["first",17][0]
    raw,_ = one(EVIDENCE,job,"first",17,sources())
    e,h = panel(raw["energy"]),panel(raw["strict"])
    idx = np.arange(len(e))
    final = 16+e[:,16:].argmin(1)
    best = e.argmin(1)
    events = dict(earlier_only=h[idx,best]&~h[:,16:].any(1),displaced=~h[idx,best]&h[idx,final])
    cases = {}
    for name,mask in events.items():
        i = int(np.flatnonzero(mask)[0])
        readings = []
        for j,t in enumerate((42,84,168)):
            sl = slice(8*j,8*j+8)
            lane = int(e[i,sl].argmin())
            readings.append(dict(step=t,right_of_eight=int(h[i,sl].sum()),lane=lane+1,
                             correct=bool(h[i,8*j+lane]),energy=float(e[i,8*j+lane])))
        cases[name] = dict(layout=i,readings=readings)
    return dict(job=job,seed=17,numbering="Zero-based layouts, one-based lanes.",cases=cases)


if __name__=="__main__":
    print(json.dumps(examples(),indent=2,allow_nan=False))
