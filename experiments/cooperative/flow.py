"""Exploratory C3 analysis of frozen predictions, with no model or training calls.

Use the same inputs as score.py. The separate output contains aggregates only.
python3 -B -m experiments.cooperative.flow CASES --fresh-sha HASH \
    --run JOBDIR SEALED_SHA --run JOBDIR SEALED_SHA [--run ...] \
    [--training-root ROOT] [--stage TRAINING_SHA_FILE] --out FLOW.json
"""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from . import score as s


RIVALS = ("off", "marginal", "swap")
ARMS = ("linked", *RIVALS)
COLS = [s.METHODS.index(m) for m in ARMS]
STATES = ["none_available", "available_but_missed", "correct_return"]


def distances(grid, choice):
    """Direct Hamming distances on matching lanes and the actual returned grids.

    The recorded recipient_changed bits compare each method to native, so
    they cannot determine whether two methods differ from one another.
    """
    a = grid[:,COLS]
    r = a[:,:,s.K:]
    workers = (r[:,:1] != r[:,1:]).sum(-1, dtype=np.uint16)
    picked = a[np.arange(len(a))[:,None], np.arange(len(ARMS)), choice[:,COLS]]
    answers = (picked[:,:1] != picked[:,1:]).sum(-1, dtype=np.uint16)
    return workers, answers


def read_effects(folder, info, choice):
    """Second pass over the already verified file, keeping memory bounded."""
    path = folder / "predictions.npz"
    n = len(choice)
    with np.load(path,allow_pickle=False) as archive:
        support, rms = archive["support"][:,COLS], archive["rms"][:,COLS]
    workers = np.empty((n,len(RIVALS),s.K), np.uint16)
    answers = np.empty((n,len(RIVALS)), np.uint16)
    with zipfile.ZipFile(path) as archive, archive.open("grid.npy") as stream:
        fmt = np.lib.format
        s.require(fmt.read_magic(stream) == (1,0), "grid encoding")
        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
        stride = len(s.METHODS)*s.WIDTH*s.L
        s.require(shape == (n,len(s.METHODS),s.WIDTH,s.L) and not fortran and dtype == np.uint8,
                  "unexpected prediction grid")
        for lo in range(0,n,64):
            hi = min(n,lo+64)
            grid = np.frombuffer(stream.read((hi-lo)*stride), np.uint8).reshape(hi-lo,*shape[1:])
            workers[lo:hi], answers[lo:hi] = distances(grid,choice[lo:hi])
        s.require(not stream.read(1), "trailing grid bytes")
    s.require(s.digest(path) == info["predictions"], "prediction seal changed during diagnostic")
    return support, rms, workers, answers


def fraction(mask):
    return dict(count=int(mask.sum()), n=mask.size, fraction=float(mask.mean()) if mask.size else None)


def distribution(x):
    if not x.size:
        return dict(n=0,mean=None,median=None,p95=None,max=None)
    return dict(n=x.size,mean=float(x.mean(dtype=np.float64)), median=float(np.median(x)),
                p95=float(np.quantile(x,.95)), max=float(x.max()))


def writes(support, rms):
    """Post-cast summaries. The evaluator's RMS averages all sites and features."""
    output = {}
    for r, step in enumerate((6,24)):
        count, strength = support[:,r], rms[:,r]
        active = count > 0
        output[f"step_{step}"] = dict(
            active=fraction(active), cells=distribution(count), rms=distribution(strength),
            rms_over_changed_cells=distribution(strength[active] * np.sqrt(s.L/count[active].astype(float))))
    return output


def effective(hit):
    """The seven fixed alternatives must all fail for one lane to affect availability."""
    recipients = hit[:,s.K:]
    return hit.sum(-1,keepdims=True) == recipients.astype(np.int8)


def delta(left, right):
    """Signed change in success, always linked minus the named replay."""
    gains, losses = int((left & ~right).sum()), int((~left & right).sum())
    return dict(n=left.size, linked=int(left.sum()), replay=int(right.sum()),
                gains=gains, losses=losses, net=gains-losses,
                change_pp=100*(gains-losses)/left.size if left.size else None)


def changes(d):
    return dict(changed=fraction(d>0), changed_cells=distribution(d),
                cells_given_changed=distribution(d[d>0]))


def contrast(hit, selected, j, workers, answers):
    """Separate individual outcomes, team coverage and the reader's decision."""
    left, right = hit[:,0],hit[:,j]
    a, b = left[:,s.K:],right[:,s.K:]
    have_a, have_b = left.any(-1),right.any(-1)
    pick_a, pick_b = selected[:,0],selected[:,j]
    s.require(not ((a != b) & (workers == 0)).any() and not ((pick_a != pick_b) & (answers == 0)).any(),
              "unchanged grid has different correctness")
    eligible = effective(right)
    # Replace just one recipient, holding the replay's other seven grids
    # fixed. More than one intervention can rescue the same panel.
    matrix = np.bincount(3*(have_b.astype(int)+pick_b) + have_a.astype(int)+pick_a,
                         minlength=9).reshape(3,3)
    return dict(recipient=delta(a,b), availability=delta(have_a,have_b), returned=delta(pick_a,pick_b),
                single_replacement=dict(other_seven_failed=fraction(eligible),
                    availability=delta(~eligible | a, ~eligible | b),
                    conditional=delta(a[eligible],b[eligible])),
                panels_with_recipient_gain=fraction((a & ~b).any(-1)),
                panels_with_recipient_loss=fraction((b & ~a).any(-1)),
                panels_with_both=fraction((a & ~b).any(-1) & (b & ~a).any(-1)),
                gained_availability_and_returned=int(matrix[0,2]),
                lost_availability_and_correct_return=int(matrix[2,0]),
                regained_selection_given_both_available=int(matrix[1,2]),
                lost_selection_given_both_available=int(matrix[2,1]),
                panel_transitions=matrix.tolist())


def group(data, mask):
    """Select whole solver-layout records. Each retained record has four workers."""
    hits = {k:data[k][mask] for k in ("strict","exact")}
    choice = data["choice"][mask]
    selected = {k:np.take_along_axis(v,choice[...,None],-1)[...,0] for k,v in hits.items()}
    support, rms = data["support"][mask], data["rms"][mask]
    workers, answers = data["workers"][mask], data["answers"][mask]
    methods = {}
    for i, arm in enumerate(ARMS):
        methods[arm] = dict(writes=writes(support[:,i],rms[:,i]),
                            other_seven_failed={k:fraction(effective(hit[:,i])) for k,hit in hits.items()})
    pairs = {}
    for j, rival in enumerate(RIVALS,1):
        w, out = workers[:,j-1], answers[:,j-1]
        # A difference in these two scalars suffices to show a write changed.
        # Equal values cannot establish equal sites or equal directions.
        different = (support[:,0] != support[:,j]) | (rms[:,0] != rms[:,j])
        pairs["linked-"+rival] = dict(
            different_write_summaries={f"step_{step}":fraction(different[:,r])
                                       for r,step in enumerate((6,24))},
            recipient_grids=changes(w), returned_grids=changes(out),
            panels_with_changed_recipient=fraction((w>0).any(-1)),
            **{k:contrast(hit,selected[k],j,w,out) for k,hit in hits.items()})
    return dict(panels=int(mask.sum()), recipients=s.K*int(mask.sum()),
                distinct_layouts=int(mask.any(0).sum()), methods=methods, comparisons=pairs)


def summarize(data):
    strict = data["strict"]
    s.require(strict.ndim == 4 and strict.shape[0] == len(s.SEEDS) and
              strict.shape[2:] == (len(ARMS), s.WIDTH) and strict.dtype == np.bool_,
              "expected [fit,layout,method,candidate] strict flags")
    s.require((strict[:,:,:,:s.K] == strict[:,:,:1,:s.K]).all(), "protected outcomes changed")
    empty = ~strict[:,:,0,:s.K].any(-1)
    strata = {}
    for name, mask in (("all",np.ones_like(empty)),("protected_four_failed_strict",empty)):
        strata[name] = dict(overall=group(data,mask),by_fit={
            str(seed):group(data,mask & (np.arange(len(s.SEEDS))[:,None]==i))
            for i,seed in enumerate(s.SEEDS)})
    return dict(exploratory=True, seeds=list(s.SEEDS), layouts=strict.shape[1], strata=strata,
                panel_transition_order=STATES, notes=[
                    "All differences are linked minus replay, using the same linked weights and paired noise.",
                    "Off disables both writes. Marginal averages donors. Swap partially disrupts spatial association.",
                    "The failure stratum always uses strict correctness of the four frozen donors, including for exact.",
                    "Overall counts pool solver-layout records. Repeated layouts across fits are not independent.",
                    "Support counts changed cells after casting. RMS averages all 900 cells and embedding coordinates.",
                    "Equal RMS and support do not imply identical writes. Site identities and directions were not saved.",
                    "Other-seven failure is necessary for one replacement to change availability, not reader selection.",
                    "Single replacements hold the replay's other seven fixed. Counts across workers can overlap.",
                    "Panel transition rows denote replay and columns denote linked. Null rates have zero denominator.",
                    "These are sensitivity diagnostics. They do not replace the registered tests against trained rivals."])


def analyze(cases, fresh_sha, requests, stage=s.STAGE, training_root=None):
    """Reuse the registered verifier and grading logic without changing its report."""
    s.require(s.digest(s.REGISTERED) == fresh_sha, "wrong registered cohort")
    x, meta = s.ev.inputs(cases,fresh_sha,0,s.COUNT//s.BATCH)
    s.require(meta["draws"] == s.fresh.draw_manifest(), "changed draw specification")
    jobs, models, receipts = s.verify_runs(requests,meta,fresh_sha,stage,training_root)
    y = s.labels(cases,meta,x)
    data = {}
    for folder, info, _ in jobs:
        flags, choice, _ = s.replay(folder,info,x,y)
        support, rms, workers, answers = read_effects(folder,info,choice)
        chunk = dict(strict=flags["strict"][:,COLS],exact=flags["exact"][:,COLS],
                     choice=choice[:,COLS],support=support,rms=rms,workers=workers,answers=answers)
        if not data:
            data = {k:np.empty((len(s.SEEDS),s.COUNT,*a.shape[1:]),dtype=a.dtype) for k,a in chunk.items()}
        for k, a in chunk.items():
            data[k][s.SEEDS.index(info["seed"]),info["start"]:info["stop"]] = a
    output = summarize(data)
    output["provenance"] = dict(cohort_sha=fresh_sha, scorer_sha=s.digest(s.__file__),
        diagnostic_sha=s.digest(__file__), lock_sha=s.digest(s.HERE/"LOCK.md"),
        stage_sha=s.digest(stage), models=models, fit_receipts_checked=training_root is not None,
        fit_receipts=receipts, jobs=[info for _,info,_ in jobs])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",type=Path)
    parser.add_argument("--fresh-sha",required=True)
    parser.add_argument("--run",action="append",nargs=2,metavar=("JOB_DIR","SEALED_SHA"),required=True)
    parser.add_argument("--stage",type=Path,default=s.STAGE)
    parser.add_argument("--training-root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = analyze(args.cases,args.fresh_sha,args.run,args.stage,args.training_root)
    raw = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    with args.out.open("x") as stream:
        stream.write(raw)
    print("Exploratory C3 diagnostic",result["layouts"],"layouts, SHA-256",s.digest(args.out))


if __name__ == "__main__":
    main()
