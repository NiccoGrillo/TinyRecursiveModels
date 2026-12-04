"""Evaluate the registered follow-up at three fixed landmarks without post-halt imputation."""
import argparse
import json
from pathlib import Path

import numpy as np

from maze_score import count


def sustained_correction(tokens, target, wrong, landmark):
    """Return first 20-consecutive-correct run's onset, measured in updates after the landmark."""
    streak = np.zeros(len(target), dtype=int)
    onset = np.zeros(len(target), dtype=int)
    for delay, row in enumerate(tokens[landmark:], 1):
        streak = np.where(row == target, streak+1, 0)
        fresh = wrong & (streak == 20) & (onset == 0)
        onset[fresh] = delay-19
    return onset


def summarize(row, landmark):
    tokens, logits, y, x = row
    if len(tokens) <= landmark:
        return None
    initial, final = tokens[landmark-1], tokens[-1]
    after = tokens[landmark:]
    persistent = (tokens[max(0,landmark-20):landmark] == initial).all(0)
    terminal_stable = ((tokens[-20:] == final).all(0) if len(tokens)>=20
                       else np.zeros_like(final, dtype=bool))
    z = logits[landmark-1].astype(np.float64)
    stable_mass = np.where(z<0,1/(1+np.maximum(-z,0)),1+z)
    soft_mass = np.exp(z-z.max(-1,keepdims=True))
    s95 = stable_mass.max(-1)/stable_mass.sum(-1)>=0.95
    e95 = soft_mass.max(-1)/soft_mass.sum(-1)>=0.95
    route = x == 2
    wrong = initial != y
    changed = (after != initial).any(0)
    ever_correct = (after == y).any(0)
    onset = sustained_correction(tokens, y, wrong & route, landmark)
    groups = {"all": route, "on_path": route & (y==5), "off_path": route & (y==2),
              "stable": route & persistent, "stable_stablemax95": route & persistent & s95,
              "stable_softmax95": route & persistent & e95,"stable_both95": route & persistent & e95 & s95,
              "stable_only_stablemax95": route & persistent & s95 & ~e95,
              "stable_only_softmax95": route & persistent & ~s95 & e95}
    report = {}
    for label, mask in groups.items():
        good, bad = mask & ~wrong, mask & wrong
        delays, frequencies = np.unique(onset[bad & (onset>0)],return_counts=True)
        report[label] = dict(n=count(mask),correct=count(good),wrong=count(bad),
            correct_ever_switched=count(good & changed),wrong_ever_switched=count(bad & changed),
            wrong_ever_correct=count(bad & ever_correct),returns=count(mask & changed & (final==initial)),
            correct_to_wrong=count(good & (final!=y)),wrong_to_correct=count(bad & (final==y)),
            durable_harm=count(good & (final!=y) & terminal_stable),
            durable_rescue=count(bad & (final==y) & terminal_stable),
            observable_wrong=count(bad) if len(after)>=20 else 0,
            sustained_correction=count(bad & (onset>0)),
            first_sustained_delay_histogram=dict(zip(map(int,delays),map(int,frequencies))))
    return report


def aggregate(rows, landmark):
    aggregate_groups={}
    for row in rows:
        for key, metrics in (row["landmarks"][landmark] or {}).items():
            dst=aggregate_groups.setdefault(key, {})
            for metric,value in metrics.items():
                if metric.endswith("_histogram"):
                    hist=dst.setdefault(metric,{})
                    for delay,n in value.items():
                        hist[delay]=hist.get(delay,0)+n
                else:
                    dst[metric]=dst.get(metric,0)+value
    for dst in aggregate_groups.values():
        hist=dst["first_sustained_delay_histogram"]
        sample=[delay for delay,n in hist.items() for _ in range(n)]
        dst["earliest_sustained_onset_step"]=landmark+min(sample) if sample else None
        dst["median_sustained_onset_delay"]=float(np.median(sample)) if sample else None
    eligible=sum(row["landmarks"][landmark] is not None for row in rows)
    return dict(eligible_parents=eligible, halted_through_landmark=len(rows)-eligible, groups=aggregate_groups)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=[]
    for i in range(4,64):
        with np.load(args.traces/f"row-{i}.npz") as data:
            y,x,logits=data["y"],data["x"],data["logits"]
            assert np.isin(y[x==2],[2,5]).all() and np.isfinite(logits).all()
            tokens=logits.argmax(-1)
            landmarks={t:summarize((tokens,logits,y,x),t) for t in (8,20,100)}
            snapshots={}
            for t in sorted({1,8,20,100,len(tokens)}):
                if t <= len(tokens):
                    snapshots[t]=dict(exact=bool((tokens[t-1]==y).all()),
                        residual=float(data["residuals"][t-1]),next_damping=float(data["damping"][t-1]))
            rows.append(dict(id=i,steps=len(tokens),halted=bool(data["stopped"]),route=count(x==2),
                correct_endpoint=count((x==2)&(tokens[-1]==y)),exact_endpoint=bool((tokens[-1]==y).all()),
                snapshots=snapshots,landmarks=landmarks))
    aggregate_landmarks={t:aggregate(rows,t) for t in (8,20,100)}
    result=dict(manifest=json.loads((args.traces/"manifest.json").read_text()),parents=len(rows),
                cap_hits=sum(not row["halted"] for row in rows),terminal_exact=sum(row["exact_endpoint"] for row in rows),
                route=sum(row["route"] for row in rows),correct_endpoint=sum(row["correct_endpoint"] for row in rows),
                landmarks=aggregate_landmarks,rows=rows)
    # Gzip preserves all per-parent strata and histograms in a small auditable artifact.
    import gzip
    with args.output.open("wb") as stream:
        with gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0) as gz:
            gz.write(json.dumps(result,separators=(",",":")).encode())


if __name__=="__main__":
    main()
