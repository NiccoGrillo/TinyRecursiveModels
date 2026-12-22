"""Post-hoc C5 decomposition. Read only after the registered scoring and all seals."""
from pathlib import Path
import argparse
import json
import numpy as np
from . import c5_score as score


def diagnose(team, outcomes, keep):
    """Separate redundant successes from rescue, and detect exact protected copies."""
    names=score.METHODS[:-1]
    if (outcomes.shape!=(len(team),len(score.METHODS),4) or team.shape[1:]!=(7,)
            or keep.shape!=(*outcomes.shape[:2],8)):
        raise ValueError("unmatched C5 panels")
    workers={name:outcomes[:,i,2] for i,name in enumerate(names)}
    copies={name:~keep[:,i,7] for i,name in enumerate(names)}
    covered=team.any(1)
    if any((copies[k]&workers[k]&~covered).any() for k in names):
        raise ValueError("cannot copy a valid answer from an empty team")
    def count(f):
        return int(f.sum())
    def paired(left,right,mask):
        g=mask & workers[left] & ~workers[right]
        l=mask & workers[right] & ~workers[left]
        return dict(n=count(mask),gains=count(g),losses=count(l),net=count(g)-count(l),
                    losing_side_copied_on_gains=count(g&copies[right]),
                    losing_side_copied_on_losses=count(l&copies[left]))
    result={}
    for arm in names:
        if arm=="release":
            continue
        won=~covered & workers[arm] & ~workers["release"]
        lost=~covered & ~workers[arm] & workers["release"]
        def intersection(mask):
            return dict(n=count(mask),copied=count(mask&copies[arm]),
                        hidden_valid=count(mask&workers["hide"]),
                        private_valid=count(mask&workers["private"]),
                        hidden_valid_and_copied=count(mask&workers["hide"]&copies[arm]))
        result[arm]=dict(already_covered=paired(arm,"release",covered),
                         need_rescue=paired(arm,"release",~covered),
                         losses_from_release=intersection(lost),gains_over_release=intersection(won),
                         full_vs_arm=paired("full",arm,~covered))
    return dict(panels=len(team),uncovered=count(~covered),methods=result,
                caveat="One fixed fit. Identical wrong grids can arise independently. "
                       "Hiding histories may be out of distribution.")


def release_comparisons(team, outcomes):
    """Post hoc comparisons against the frozen release, with layout-level pairing."""
    covered = team.any(1)
    names = score.METHODS
    ref = outcomes[:, names.index("release")]
    result = {}
    for arm in ("full", "private", "retry", "first4", "hide", "all_adapted"):
        alt = outcomes[:, names.index(arm)]
        columns = [("returned", 0), ("available", 1), ("exact", 3)]
        if arm != "all_adapted":
            columns.append(("rescue", 2))
        result[arm] = {}
        for label, i in columns:
            mask = ~covered if i == 2 else np.ones_like(covered)
            pair = score.c5_analysis._contrast(ref[:, i:i+1], alt[:, i:i+1], mask[:, None])
            result[arm][label] = {k: pair[k] for k in (
                "n", "gains", "losses", "net", "change_pp", "ci95_pp")}
    return dict(direction="Release minus comparator. Exploratory, after registered scoring.",
                comparisons=result)


def report(cases,registered,training_root,folders):
    record=json.loads(registered.read_text())
    score.require(record["verified"] and record["decision"] and
                  record["adjudication"]["c5_score.py"]==score.digest(Path(score.__file__)),
                  "first run the registered scoring")
    sources={str(d.name):d for d in folders}
    requests=[(sources[r["job"]],r["sealed_sha"]) for r in record["jobs"]]
    sha=record["cohort"]
    meta,x=score.cohort(cases,sha)
    jobs,headers,_,_=score.verify_runs(requests,meta,sha,training_root)
    y=score.labels(cases,meta,x)
    raw=[score.replay(d,m,p,x,y) for (d,m,_),p in zip(jobs,headers,strict=True)]
    team,outcomes,selected=(np.concatenate(parts) for parts in zip(*raw,strict=True))
    summary=score.summarize(team,outcomes,selected)
    score.require(all(record[k]==v for k,v in summary.items()),"registered report changed")
    result=diagnose(team,outcomes,np.concatenate([p["keep"] for p in headers]))
    result["mixture"]=release_comparisons(team,outcomes)
    result["registered_sha"]=score.digest(registered)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases",type=Path)
    cli.add_argument("registered",type=Path)
    cli.add_argument("training_root",type=Path)
    cli.add_argument("run",type=Path,nargs="+")
    a=cli.parse_args()
    print(json.dumps(report(a.cases,a.registered,a.training_root,a.run),indent=2,allow_nan=False))
