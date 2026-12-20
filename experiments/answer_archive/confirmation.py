"""Cross-time first minimum. Reuse scored ordinary candidates without model access."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..prefix_memory.metrics import paired


def read(energy, flags):
    """Fixed 42,84,168 ordered observations for [fit, layout, time, path]."""
    if energy.ndim!=4 or energy.shape[-2:]!=(3,8) or flags.shape!=energy.shape:
        raise ValueError("use three readings of eight full candidates")
    if flags.dtype!=np.bool_ or not np.isfinite(energy).all():
        raise ValueError("scores or energies")
    energy = energy.reshape(*energy.shape[:2],-1)
    flags = flags.reshape(energy.shape)
    winner = energy.argmin(-1)
    end = energy[...,16:].argmin(-1)+16
    def select(index):
        return np.take_along_axis(flags,index[...,None],-1)[...,0]
    return (select(winner), select(end), flags.any(-1), flags[...,16:].any(-1),
            winner, end, (energy==energy.min(-1,keepdims=True)).sum(-1)>1)


def summarize(energy, labels):
    out = {}
    for key,v in labels.items():
        best,final,anywhere,at_end,chosen,end,tied = read(energy,v)
        def counts(x):
            return x.sum(1).tolist()
        def rates(x):
            return dict(per_fit=counts(x),pct=float(x.mean()*100))
        info = paired(best,final)
        out[key] = dict(paired=info,archive=rates(best),terminal=rates(final),available=rates(anywhere),
                        terminal_available=rates(at_end),missed=rates(anywhere&~best),
                        wins_no_final_solution=counts(best&~at_end),
                        wins_despite_final_solution=counts(best&~final&at_end),
                        archive_minimum_tied=counts(tied),same_winner=counts(chosen==end),
                        earlier_minimum=counts(chosen<16),chosen_by_depth=[counts(chosen//8==j) for j in range(3)])
    return out


def evaluate(discovery=False):
    if discovery:
        from ..prefix_memory.report import load, EVIDENCE
        _,old = load(EVIDENCE)
        def observations(key):
            return np.stack([old["plain",s][1]["main"][key].transpose(1,0,2) for s in (17,53)])
    else:
        from ..conditional_paths.report import one, ledger, sources, EVIDENCE
        jobs,_ = ledger(EVIDENCE,False)
        code = sources()
        parts = {(part,s):one(EVIDENCE,j,part,s,code)[0] for (part,s),(j,_) in jobs.items()
                 if part in ("first","last")}
        def observations(key):
            return np.stack([np.concatenate([parts[p,s][key][0,[0,1,3]] for p in ("first","last")],
                                             axis=1).transpose(1,0,2) for s in (17,53)])
    results = summarize(observations("energy"),{key:observations(key) for key in ("strict","shortest","exact")})
    p = results["strict"]["paired"]
    return dict(sample="discovery" if discovery else "confirmation",seeds=[17,53],
                times=[42,84,168],paths=8,metrics=results,
                positive=bool(p["low_pp"] is not None and p["low_pp"]>0 and min(p["by_fit_pp"])>0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--discovery",action="store_true")
    args=p.parse_args()
    data=evaluate(args.discovery)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps(data["metrics"]["strict"]))
