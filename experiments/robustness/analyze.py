"""Frozen family analysis. The publication path requires private candidate replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import sudoku as s
from .sudoku import require, sha, save
from .sudoku_merge import load_runs

HERE = Path(__file__).parent
OUT = HERE/"evidence"
JOBS = dict(maze=[9763871], fresh=[9763873], official=[9763874,9763875,9763877])
SEED = 809327
DRAWS = 50000
PRIMARY = (("uncertainty","archive"), ("uncertainty","random"),
           ("hybrid","views"), ("hybrid","hybrid_random"))
DESCRIPTIVE = (("uncertainty","noop"), ("uncertainty","serial"), ("archive","serial"),
               ("random","noop"), ("hybrid","uncertainty"), ("hybrid","archive"),
               ("hybrid_random","views"), ("hybrid","serial"))


def estimate(effect, strata, primary):
    """Resample intact 64-board batches within each prespecified stratum."""
    require(effect.ndim == 2 and effect.shape[1] == len(strata), "unpaired draws")
    rng = np.random.default_rng(SEED)
    values = np.zeros(DRAWS)
    clusters = 0
    informative = False
    for level in np.unique(strata):
        part = effect[:, strata == level]
        require(part.shape[1] % s.BATCH == 0, "partial batch")
        means = part.reshape(len(part), -1, s.BATCH).sum(axis=(0, 2))
        points, weights = np.unique(means, return_counts=True)
        informative |= len(points) > 1
        counts = rng.multinomial(len(means), weights/len(means), size=DRAWS)
        values += counts @ points
        clusters += len(means)
    values *= 100/effect.size
    def limits(alpha):
        if not informative:
            return [None, None]
        return np.quantile(values, [alpha/2,1-alpha/2]).tolist()
    per_draw = (100*effect.mean(axis=1)).tolist()
    row = dict(gains=int((effect>0).sum()), losses=int((effect<0).sum()), trials=int(effect.size),
               clusters=clusters, by_fit_pp=per_draw, delta_pp=float(100*effect.mean()),
               ci95_pp=limits(.05), ci_adjusted_pp=None, degenerate=not informative)
    if primary:
        lo, hi = row["ci_adjusted_pp"] = limits(.05/6)
        row["status"] = "unresolved"
        if lo is not None and lo > 0 and min(per_draw)>0:
            row["status"] = "supported"
        elif hi is not None and hi < 0:
            row["status"] = "reversed"
    return row


def stack(data, group):
    return np.stack([data[m] for m,(g,_) in s.ARMS.items() if g==group])


def contrast(exact, available, strata, a, b, primary):
    hit_a, hit_b = (stack(exact, g).astype(np.int8) for g in (a,b))
    all_a, all_b = (stack(available, g).astype(np.int8) for g in (a,b))
    effect = hit_a-hit_b
    row = estimate(effect, strata, primary)
    row.update(a=a,b=b,metric="exact",availability_pp=float(100*(all_a-all_b).mean()),
               by_stratum_pp=[float(100*effect[:,strata==level].mean()) for level in np.unique(strata)])
    return row


def prior_check(raw, exact, jobs):
    """Check that changing the batch order leaves deterministic correctness unchanged."""
    from . import subgroups
    baseline = subgroups.verified_flags(raw/"sudoku/jobs", json.loads(subgroups.SCOREBOARD.read_text()))
    ids = []
    for path in jobs:
        with np.load(path/"flags.npz", allow_pickle=False) as rec:
            ids.append(rec["indices"])
    order = np.concatenate(ids)
    return {key:int((exact[key]!=baseline[original][order]).sum()) for key, original in
            [("serial","serial26"),("uncertainty","uncertainty")]}


def sudoku(sample, work, public):
    paths = [work/"sudoku/jobs"/str(i) for i in JOBS[sample]]
    fresh = sample == "fresh"
    test = work/"stress.npz" if fresh else public/"test.csv"
    meta, exact, strata = load_runs(paths, test=test)
    require(meta["replayed"] and meta["sample"]==sample, "need verified prediction replay")
    require(meta["code"] == sha(OUT/"sudoku_stage.sha256"), "incorrect manifest")
    available = meta.pop("available")
    if fresh:
        require((np.ptp(strata.reshape(-1,s.BATCH),axis=1)==0).all(), "mixed stress strata")
    else:
        meta["changed_vs_public"] = prior_check(public, exact, paths)
    # Official rating ranks are shuffled across batches. Resample those batches whole.
    units = strata if fresh else np.zeros_like(strata)
    pairs=[]
    for a,b in PRIMARY+DESCRIPTIVE:
        row=contrast(exact, available, units, a, b, fresh and (a,b) in PRIMARY)
        if not fresh:
            row["by_stratum_pp"]=[float(100*(stack(exact,a)[:,strata==k].mean()-
                                            stack(exact,b)[:,strata==k].mean())) for k in range(4)]
        pairs.append(row)
    for name,row in meta["groups"].items():
        row["by_stratum_pct"]=[float(100*stack(exact,name)[:,strata==k].mean())
                               for k in np.unique(strata)]
    meta.update(pairs=pairs, bootstrap=dict(unit="whole batch", draws=DRAWS, seed=SEED,
                primary_family=6, stratified=fresh), plan=sha(HERE/"PLAN.md"))
    return meta


def maze(work):
    from .maze_verify import verify
    folder = work/"maze/jobs"/str(JOBS["maze"][0])
    require(sha(folder/"code.txt")==sha(OUT/"maze_stage.sha256"), "wrong source")
    require(sha(folder/"actual.slurm")==sha(HERE/"evaluate.slurm"), "wrong batch script")
    expected = {"score.json","timing.json","environment.json","sealed.json",
                "outcomes.npz","code.txt","actual.slurm"}
    for line in (folder/"receipts.sha256").read_text().splitlines():
        digest,name=line.split()
        require(name in expected and digest==sha(folder/name), "changed receipt")
        expected.remove(name)
    require(not expected, "missing receipt")
    report = verify(folder,work/"mz1/challenge.csv")
    require(report["replayed"] and report["job"]==folder.name, "wrong maze receipt")
    timing=json.loads((folder/"timing.json").read_text())
    for name in ("natural","induced_unique"):
        idx = slice(0,192) if name=="natural" else slice(192,None)
        for row in report[name]["rows"]:
            values = [b for groups in timing.values() for b in groups[row["id"]][idx]]
            row["peak_bytes"]=max(b["extra_bytes"] for b in values)
            row["resident_peak_bytes"]=max(b["peak_bytes"] for b in values)
    report["plan"] = sha(HERE/"PLAN.md")
    report["receipts"] = sha(folder/"receipts.sha256")
    with np.load(folder/"outcomes.npz",allow_pickle=False) as data:
        for name,interval in [("natural",slice(0,3072)),("induced_unique",slice(3072,None))]:
            report[name]["available_pct"] = {m:float(100*data["archive_"+m][:,interval].any(-1).mean())
                                             for m in ("strict","exact","shortest")}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample",choices=JOBS)
    parser.add_argument("work",type=Path)
    parser.add_argument("public",type=Path)
    args = parser.parse_args()
    result = (maze(args.work) if args.sample=="maze" else sudoku(args.sample,args.work,args.public))
    output = OUT/(args.sample+".json")
    save(output,result)
    subset = result["natural"] if args.sample=="maze" else result
    for row in subset["pairs"]:
        if row["metric"]!="shortest":
            print(row["a"], row["b"], row["metric"], round(row["delta_pp"],4),
                  row["ci_adjusted_pp"] or row["ci95_pp"],row.get("status","diagnostic"))
    print(output.name, sha(output))


if __name__=="__main__":
    main()
