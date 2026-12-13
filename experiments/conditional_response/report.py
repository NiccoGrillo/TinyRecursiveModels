"""Parent-level paired estimates. All competency, causal and accuracy gates are separate."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.decision_stability.model import sha256
from .forecast import SEEDS
from .trajectories import HERE


def bootstrap(n):
    rng = np.random.default_rng(1212)
    return rng.multinomial(n, np.full(n,1/n), size=10000).astype(float)


def interval(delta, mass, draws):
    sums = np.einsum("ij,j->i", draws, mass)
    if not np.isfinite(sums).all() or not np.isfinite(delta).all():
        raise ValueError("Non-finite bootstrap inputs")
    valid = sums > 0
    effect = float(delta.sum()/mass.sum()) if mass.sum() else None
    if not valid.any():
        return dict(effect=effect, ci=None)
    values = np.einsum("ij,j->i", draws, delta)[valid]/sums[valid]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite paired estimates")
    return dict(effect=effect, ci=np.quantile(values,[.025,.975]).tolist())


def forecast_table(rows, groups):
    draws = bootstrap(len(rows))
    total = np.ones(len(rows))
    keys = list(rows[0]["errors"]["ab"])
    data = {k:np.array([sum(r["errors"][g][k] for g in groups) for r in rows]) for k in keys}
    signal = data["zero"]
    families = {name:np.stack([data[f"{name}-{s}"] for s in SEEDS]) for name in ("probe","direct","potential")}
    for name in ("ridge","interaction","scalar","zero"):
        families[name] = np.repeat(data[name][None,:],len(SEEDS),axis=0)
    proposed = families["probe"]
    report = {}
    for family,sse in families.items():
        reduction = sse-proposed
        mean = sse.mean(0) if family in ("probe","direct","potential") else sse[0]
        report[family] = dict(skill=interval(signal-mean,signal,draws),
            by_seed=(1-sse.sum(1)/signal.sum()).tolist(),
            probe_gain=interval(reduction.mean(0), signal, draws),
            mean_sse_saved=interval(reduction.mean(0),total,draws),
            probe_lower_error_by_seed=(reduction.sum(1)>0).tolist(),
            probe_wins=int((reduction.mean(0)>0).sum()),probe_losses=int((reduction.mean(0)<0).sum()))
    fraction = {str(percent):float(np.sort(signal)[-int(np.ceil(len(rows)*percent/100)):].sum()/signal.sum())
                for percent in (1,5,10)}
    gate = report["probe"]["skill"]["effect"] > .10 and all(
        report[k]["probe_gain"]["ci"][0]>0 and all(report[k]["probe_lower_error_by_seed"])
        for k in ("ridge","scalar","direct"))
    return dict(parents=len(rows), zero_signal=int((signal==0).sum()),
                signal_sum=float(signal.sum()), top_signal_share=fraction, models=report, passed=gate)


def summarize(rows):
    exact = {k:np.array([r["count"][k]==81 for r in rows]) for k in rows[0]["count"]}
    exact["any_lane"] = exact["first_lane"] | exact["second_lane"]
    exact["any_shadow"] = exact["shadow_a"] | exact["shadow_b"]
    exact["stitch"] = np.array([r["stitch"] for r in rows])
    draws = bootstrap(len(rows))
    probe = exact["probe"]
    outcome = {}
    for key, solved in exact.items():
        outcome[key] = dict(solved=int(solved.sum()), gains=int((probe&~solved).sum()),
                            losses=int((~probe&solved).sum()),
                            loss_of_early_solve=int((~solved & exact["parent6"]).sum()),
                            gap=interval(probe.astype(float)-solved,np.ones(len(rows)),draws))
    needed = ["native13","unsigned","uncertainty","selector"]
    accuracy = outcome["native13"]["gap"]["effect"]>=.02 and all(outcome[k]["gap"]["ci"][0]>0 for k in needed)
    rescued = probe & ~exact["any_shadow"] & ~exact["parent6"]
    strict = rescued & ~exact["native13"] & ~exact["any_lane"] & ~exact["crossed"]
    both_failed = [r for r,lost in zip(rows,~exact["any_shadow"]) if lost]
    groups = {name:forecast_table(rows,[name]) for name in ("ab","other_digits","remote","remote_other")}
    groups["two_failed"] = forecast_table(both_failed,["ab"])
    groups["third_action"] = forecast_table(rows,["bc","ca"])
    cycle = {}
    denominator = sum(r["errors"][g]["zero"] for r in rows for g in ("ab","bc","ca"))
    for name in rows[0]["errors"]["closure"]:
        cycle[name] = sum(r["errors"]["closure"][name] for r in rows)/denominator
    return dict(forecast=groups, normalized_cycle_error=cycle, application=outcome,
                activation=sum(bool(r["selected"]) for r in rows),
                abstained=sum(r["abstain"] for r in rows), n=len(rows),
                different_sets={k:sum(r["masks"][k]>0 for r in rows) for k in rows[0]["masks"]},
                remote_gains=sum(r["remote_gain"] for r in rows),
                remote_losses=sum(r["remote_loss"] for r in rows),
                from_three_wrong=int(rescued.sum()),
                strict_examples=[r["id"] for r,flag in zip(rows,strict) if flag],
                accuracy_pass=accuracy,
                signed_attribution_pass=bool(accuracy and strict.any() and outcome["crossed"]["gap"]["ci"][0]>0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    evidence = json.loads(gzip.decompress(args.archive.read_bytes()))
    assert all(sha256(HERE/f)==digest for f,digest in evidence["sources"].items())
    assert [r["id"] for r in evidence["rows"]]==json.loads((HERE/"cohort.json").read_text())["ids"]
    result = summarize(evidence["rows"])
    result.update(source=sha256(__file__), archive=sha256(args.archive), experiment_seconds=evidence["elapsed"])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for group,record in result["forecast"].items():
        print(group,record["parents"],{k:round(v["skill"]["effect"],4) for k,v in record["models"].items()})
    print({k:v["solved"] for k,v in result["application"].items()})


if __name__=="__main__":
    main()
