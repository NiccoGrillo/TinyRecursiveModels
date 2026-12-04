"""Post hoc calibration dose audit. No confirmation data are read or selected."""
import argparse
import json
from pathlib import Path

import torch

from .relation_fit import HERE,SEEDS,ce
from .relation_replication import log_stable
from .relations import AnchorReviser
import numpy as np


@torch.no_grad()
def inspect(archives,weights):
    with np.load(archives/"cal.npz",allow_pickle=False) as f:
        scores=torch.from_numpy(f["logits"].copy()).float()
        x=torch.from_numpy(f["x"].copy()).long()
        y=torch.from_numpy(f["y"].copy()).long()-2
    raw=scores[:,-1,:,2:]
    misses=raw.argmax(-1).ne(y).any(1)
    gaps=raw.amax(-1)-raw.gather(-1,y[...,None]).squeeze(-1)
    stable=log_stable(raw)
    transformed=stable.amax(-1)-stable.gather(-1,y[...,None]).squeeze(-1)
    def extrema(v):
        t=v[misses].amax(1)
        return dict(min=float(t.min()),median=float(t.quantile(.5)),max=float(t.max()))
    summary=dict(cal_n=len(y),missed=int(misses.sum()),raw_gap=extrema(gaps),log_stable_gap=extrema(transformed),
                 native_blank_softmax_ce=float(ce(raw,y,x)),native_blank_stable_ce=float(ce(stable,y,x)),heads={})
    for arm in ("relation","unary"):
        for seed in SEEDS:
            model=AnchorReviser(arm)
            model.load_state_dict(torch.load(weights/f"{arm}-{seed}.pt",map_location="cpu",weights_only=True))
            residual=torch.cat([model(v,xx)["residual"] for v,xx in zip(scores.split(8),x.split(8))])
            max_range=float((residual.amax(-1)-residual.amin(-1)).max())
            summary["heads"][f"{arm}-{seed}"]=dict(max_empirical_within_cell_range=max_range,
                oracle_cal_misses_reachable_at_global_range=int((misses&(gaps.amax(1)<=max_range)).sum()))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archives","weights","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    a.out.write_text(json.dumps(inspect(a.archives,a.weights),indent=2)+"\n")
