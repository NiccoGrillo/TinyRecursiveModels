"""Score only the registered Maze route decisions from saved six-class traces."""
import argparse
import json
from pathlib import Path
import numpy as np


def count(mask):
    return int(np.count_nonzero(mask))


def score(record):
    x, y = record["x"], record["y"]
    route = x == 2
    assert np.isin(y[route],[2,5]).all()
    logits = record["logits"].astype(np.float64)
    tokens = logits.argmax(-1)
    outcome = dict(steps=len(tokens), stopped=bool(record["stopped"]),
                   route_cells=count(route),on_path=count(route & (y==5)),
                   off_path=count(route & (y==2)), walls=count(x==1),
                   endpoints=count(np.isin(x,[3,4])),snapshots={})
    for step in sorted({1,20,80,100,200,len(tokens)}):
        if step > len(tokens):
            continue
        token = tokens[step-1]
        wrong = route & (token != y)
        outcome["snapshots"][step] = dict(route_correct=count(route & ~wrong),
             route_exact=bool(not wrong.any()), board_exact=bool((token==y).all()),
             wrong_by_pred=np.bincount(token[wrong],minlength=6).tolist(),
             residual=float(record["residuals"][step-1]),next_damping=float(record["damping"][step-1]))
    if len(tokens) <= 100:
        return outcome
    p0 = tokens[99]
    last = tokens[-1]
    stable0 = (tokens[80:100]==p0).all(0)
    stable1 = (tokens[-20:]==last).all(0)
    switched = (tokens[100:] != p0).any(0)
    late = np.flatnonzero((tokens[100:] != tokens[99:-1])[:,route].any(axis=1))
    outcome["last_route_switch_step"] = int(late[-1]+101) if len(late) else None
    z = logits[99]
    stablemax = np.where(z<0,1/(1+np.maximum(-z,0)),1+z)
    softmax = np.exp(z-z.max(axis=-1,keepdims=True))
    mask_types = {"all":route, "on_path":route&(y==5),"off_path":route&(y==2),
                  "stable20":route & stable0}
    for name, masses in [("stablemax",stablemax),("softmax",softmax)]:
        confidence = masses.max(-1)/masses.sum(-1)
        mask_types[name+"_stable20_p95"] = route & stable0 & (confidence>=0.95)
    outcome["subsets"]={}
    for name,m in mask_types.items():
        correct = m & (p0==y)
        wrong = m & (p0!=y)
        outcome["subsets"][name] = dict(n=count(m), start_correct=count(correct), start_wrong=count(wrong),
            switched=count(m & switched), switches=count((tokens[100:,m]!=tokens[99:-1,m])),
            returned_to_initial=count(m & switched & (p0==last)),
            correct_ever_wrong=count(correct & switched),
            wrong_ever_correct=count(wrong & (tokens[100:]==y).any(0)),
            correct_to_wrong=count(correct & (last!=y)), wrong_to_correct=count(wrong & (last==y)),
            durable_harm=count(correct & (last!=y) & stable1), durable_rescue=count(wrong & (last==y) & stable1))
    return outcome


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    results={i:score(np.load(args.traces/f"row-{i}.npz")) for i in range(4)}
    summary={}
    for row in results.values():
        for group,counts in row.get("subsets",{}).items():
            d=summary.setdefault(group,{})
            for k,v in counts.items():
                d[k]=d.get(k,0)+v
    artifact=dict(manifest=json.loads((args.traces/"manifest.json").read_text()),
                  analysis={"eligibility_step":100,"argmax_stability_window":20,
                            "steps_per_loop":1,"residual_blocks_per_map":2,
                            "token_ids":["pad","wall","space","start","goal","route"]},
                  subset_totals=summary, rows=results)
    args.output.write_text(json.dumps(artifact,indent=2)+"\n")


if __name__=="__main__":
    main()
