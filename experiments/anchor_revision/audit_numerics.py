"""Audit recorded BF16 doses and compare selector scores with an independent contraction."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from experiments.anchor_revision.trm_actions import describe, risk_head


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    here=Path(__file__).parent
    torch.set_num_threads(2)
    head=risk_head(np.load(args.cache/"fit.npz"))
    dev=np.load(args.cache/"dev.npz")
    rows=json.load(gzip.open(here/"trm-actions-parents.json.gz"))
    valid,f,_,_,_=describe(dev["logits"],dev["x"])
    normed=(f-head["mean"])/head["sd"]
    risk=np.einsum("bpf,f->bp",normed,head["w"])+head["b"]
    assert np.isfinite(risk).all()
    picked=np.where(valid,risk,-np.inf).argmax(1)
    assert [r["sites"]["risk"]["pos"] for r in rows]==picked.tolist()
    assert dev["ids"].tolist()==[r["id"] for r in rows]
    out={}
    for selector in ("risk","oracle","confidence"):
        entries=[r["sites"][selector] for r in rows if r["sites"][selector]["active"]]
        dose=[e for e in entries if e["dampen"]["margin"]>0]
        def summarize(values):
            assert np.isfinite(values).all()
            return dict(zip(("min","median","max"),np.quantile(values,[0,.5,1]).tolist()))
        for e in entries:
            for action in ("dampen","strengthen","null"):
                assert np.isfinite([e[action][k] for k in ("norm","margin","new_margin","max_logit_change")]).all()
        ratios=np.array([e["dampen"]["new_margin"]/e["dampen"]["margin"] for e in dose])
        null_ratio=np.array([e["null"]["norm"]/e["dampen"]["norm"] for e in dose])
        leakage=np.array([e["null"]["max_logit_change"]/e["null"]["margin"] for e in dose])
        out[selector]=dict(active=len(entries),tied=len(entries)-len(dose),damped_fraction=summarize(ratios),
            matched_norm_ratio=summarize(null_ratio),null_leak_over_margin=summarize(leakage),
            damped_outside_20_to_30_percent=int(((ratios<.20)|(ratios>.30)).sum()),
            null_norm_outside_5_percent=int((np.abs(null_ratio-1)>.05).sum()),
            null_leak_exceeds_5_percent=int((leakage>.05).sum()),
            immediate_grid_rejections=sum(e[a]["rejected"] for e in entries for a in ("null","dampen","strengthen")))
    args.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
