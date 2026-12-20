"""Join committed selections to the offline answer flags, by layout and solver fit."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..prefix_memory.metrics import paired
from .audit_records import training, load_choices
from .choices import READERS, PARTS, NAMES, BASES, SEEDS, panel, pick

PAIRS = ([(a,b) for a in READERS for b in BASES]+
         [("joint","private"),("joint","votes"),("votes","private"),
          ("joint","shuffle"),("joint","anchored"),("joint","others")]+
         [(a,a+"_nocount") for a in READERS]+
         [("joint_crossfit","private_crossfit"),("joint_crossfit","votes_crossfit")]+
         [(a+"_crossfit","archive") for a in READERS])


def evaluate(picks,energy,flags):
    if (energy.ndim!=3 or energy.shape[0]!=2 or energy.shape[2]!=24 or not np.isfinite(energy).all()
        or set(picks)!=set(NAMES) or set(flags)!={"strict","shortest","exact"}
        or any(a.shape!=energy.shape for a in flags.values())):
        raise ValueError("require the complete paired experiment")
    if (not np.array_equal(picks["terminal"],energy[:,:,16:].argmin(2)+16) or
            not np.array_equal(picks["archive"],energy.argmin(2))):
        raise ValueError("energy decision order")
    results = {}
    for key,labels in flags.items():
        chosen = {name:pick(labels,index) for name,index in picks.items()}
        available = labels.any(2)
        final = labels[:,:,16:].any(2)
        def counts(x):
            return x.sum(1).tolist()
        def rates(x):
            return dict(per_fit=counts(x),pct=float(x.mean()*100))
        stats = {}
        for name,hit in chosen.items():
            against = chosen["archive"]
            stats[name] = dict(**rates(hit),unselected=counts(~hit&available),
                               recovered_only_at_earlier_clocks=counts(hit&~final),
                               improved_over_archive_earlier_only=counts(hit&~final&~against),
                               choices_by_clock=[counts(picks[name]//8==t) for t in range(3)])
        contrasts = {f"{a}-{b}":paired(chosen[a],chosen[b]) for a,b in PAIRS}
        results[key] = dict(selected=stats,available=rates(available),terminal_available=rates(final),
                            mixed=counts(available&~labels.all(2)),contrasts=contrasts)
    def positive(r):
        return bool(r["low_pp"] is not None and r["low_pp"]>0 and min(r["by_fit_pp"])>0)
    primary = results["strict"]["contrasts"]["joint-private"]
    gates = {rival:positive(results["strict"]["contrasts"]["joint-"+rival])
             for rival in ("private","votes","archive")}
    return dict(results=results,primary=primary,passes=gates,all_three=all(gates.values()),
                population=dict(layouts=energy.shape[1],seeds=list(SEEDS),clocks=[42,84,168],
                                lanes=8,bootstrap="20,000 paired layouts after averaging the two fit differences",
                                limits="Conditional on these fits. Secondary intervals are descriptive."))


def stack(data,key):
    return np.stack([np.concatenate([panel(data[s,p][key]) for p in PARTS]) for s in SEEDS])


def report():
    fitted = training()
    choices,data,inference = load_choices(fitted)
    flags = {key:stack(data,key) for key in ("strict","shortest","exact")}
    result = evaluate(choices,stack(data,"energy"),flags)
    return dict(training=fitted,evaluation=inference,**result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--training",action="store_true")
    args = p.parse_args()
    data = training() if args.training else report()
    args.out.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    if args.training:
        print(data["parameters"],data["gpu_seconds"],data["collection"]["stats"])
    else:
        print({k:round(v["pct"],4) for k,v in data["results"]["strict"]["selected"].items()})
        print(data["primary"],data["passes"])
