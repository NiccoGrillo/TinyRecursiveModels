"""Recompute fresh Maze scores and suppress non-informative bootstrap intervals.

Use -m experiments.robustness.maze_verify JOB --challenge .../challenge.csv
to replay every decision and candidate once private.npz is available in JOB.
The replay uses an independent vectorized graph test, without the GPU scorer.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.official_eval.maze_verify import digest, read, expected as official
from experiments.robustness import maze_run as r, maze_stage
from experiments.robustness.maze_run import require

MANIFEST = maze_stage.MANIFEST
DATA_RECORD = "aceb7f26ff0851154c32d5ecf60c6de6e3143a3131e2a4c4936ce9614981f17c"


def expected():
    spec = official()
    spec.update(dataset="Fresh Maze", dataset_id=r.SHA, n=r.N, n_natural=r.NATURAL, n_induced=r.PAIRED,
                padded=0, table=r.SHA, primary="strict", test_split_reused=False, archive_parity=True,
                streams={str(k): v for k,v in r.STREAMS.items()}, columns=list(r.IDS),
                rules=[r.cost(arm, r.N) for arm in r.METHODS], paired_methods=[list(p) for p in r.PAIRS],
                bootstrap=dict(unit="16 aligned layouts, both fits", draws=50000, seed=907003,
                               alpha=.05, primary_family=6))
    return spec


def sources():
    files = maze_stage.sources()
    return {**{k: digest(v) for k,v in files.items()}, "hashes.txt": MANIFEST,
            "challenge.csv": r.SHA, "challenge.json": DATA_RECORD}


def check_outcomes(out):
    require(set(out) == {"continued", *r.m.METRICS, *("archive_"+k for k in r.m.METRICS)},
            "unexpected outcome columns")
    route = out["continued"]
    require(route.dtype == np.bool_ and route.shape == (2,r.N) and
            np.all(route.reshape(2,-1,r.B).sum(-1) == 5), "wrong continuation quota")
    for metric in r.m.METRICS:
        archive, selected = out["archive_"+metric], out[metric]
        require(archive.shape == (2,r.N,24) and archive.dtype == np.bool_, "archive dimensions")
        require(selected.shape == (2,r.N,len(r.IDS)) and selected.dtype == np.bool_, "method dimensions")
        for method in (*r.ARCHIVE, r.SHORT):
            choices = archive[:,:,:8] if method == r.SHORT else archive
            require((choices == selected[:,:,r.IDS.index(method),None]).any(-1).all(),
                    "answer inconsistent with archive")
        require(np.array_equal(selected[:,:,r.IDS.index(r.GAIN)][~route],
                               selected[:,:,r.IDS.index(r.SHORT)][~route]), "unextended answers changed")
    exact, strict, shortest = (out["archive_"+k] for k in ("exact","strict","shortest"))
    require(not (exact & ~strict).any() and not (strict & ~shortest).any() and
            np.array_equal(exact[:,r.NATURAL:], strict[:,r.NATURAL:]), "inconsistent archive scores")


def independent_score(x, y, pred):
    """Test degree constraints and equality to independently audited shortest length.

    Odd degree is confined to the two endpoints, hence both are in the same
    component. Any extra disconnected cycle would exceed the shortest length.
    For the upstream metric the endpoint marks are implicit. Strict correctness
    additionally requires that no off-route inputs or endpoints have changed.
    """
    exact = (pred == y).all(-1)
    open_only = ~((pred == 5) & (x == 1)).any(-1)
    legal = ((pred == x) | ((x == 2) & (pred == 5))).all(-1)
    ends = (x == 3) | (x == 4)
    path = (pred == 5) | ends
    length = path.sum(-1) == (y == 5).sum(-1)+2
    mask = path.reshape(-1,30,30).astype(np.int8)
    degree = np.zeros_like(mask)
    degree[:,1:] += mask[:,:-1]
    degree[:,:-1] += mask[:,1:]
    degree[:,:,1:] += mask[:,:,:-1]
    degree[:,:,:-1] += mask[:,:,1:]
    chain = (~path | (degree.reshape(path.shape) == (2-ends))).all(-1)
    valid = open_only & length & chain
    return dict(exact=exact, shortest=valid, strict=valid & legal)


def replay(private, path, out):
    inputs, labels = r.field(path, "question"), r.field(path, "answer")
    with np.load(private, allow_pickle=False) as data:
        require(set(data.files) == {"answers", "grids", "continued"}, "private receipt contents")
        require(np.array_equal(out["continued"], data["continued"]), "different routed layouts")
        pred, grids = data["answers"], data["grids"]
    require(pred.shape == (2,r.N,len(r.IDS),900) and grids.shape == (2,r.N,24,900)
            and pred.dtype == grids.dtype == np.uint8 and max(pred.max(),grids.max()) <= 5,
            "malformed private predictions")
    for start in range(0,r.N,64):
        block = slice(start, start+64)
        for arm in (*r.ARCHIVE, r.SHORT):
            options = 8 if arm == r.SHORT else 24
            query = pred[:,block,r.IDS.index(arm),None]
            require((query == grids[:,block,:options]).all(-1).any(-1).all(), "off-bank prediction")
        for prefix, rows in (("",pred), ("archive_",grids)):
            flags = independent_score(inputs[None,block,None], labels[None,block,None], rows[:,block])
            for key, values in flags.items():
                require(np.array_equal(values,out[prefix+key][:,block]), "replay disagrees "+prefix+key)


def recompute(flags, timing):
    # Apple Accelerate may raise float status warnings on finite matrix-vector
    # products. Check the entire recomputation for NaN/Inf before returning.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = r.summarize(flags, timing)
    json.dumps(result, allow_nan=False)
    return result


def publication(report, flags):
    """Preserve raw receipts. Suppress point-mass resampling for presentation."""
    decisions = []
    for stratum, idx in r.STRATA.items():
        for pair in report[stratum]["pairs"]:
            y = flags[pair["metric"]]
            delta = y[:,:,r.IDS.index(pair["a"])].astype(np.int8)-y[:,:,r.IDS.index(pair["b"])]
            subset = delta[:,idx]
            targets = [(pair,subset)]
            if pair["paired_shift"] is not None:
                targets.append((pair["paired_shift"], subset-delta[:,:r.PAIRED]))
            for row, d in targets:
                totals = d.reshape(2,-1,r.B).sum((0,2))
                row["degenerate"] = bool(np.ptp(totals)==0)
                if row["degenerate"]:
                    row["ci95_pp"] = [None,None]
                    if row["ci_adjusted_pp"] is not None:
                        row["ci_adjusted_pp"] = [None,None]
            if pair["ci_adjusted_pp"] is not None:
                lo, hi = pair["ci_adjusted_pp"]
                status = "unresolved"
                if lo is not None and lo > 0 and min(pair["by_fit_pp"]) > 0:
                    status = "supported"
                elif hi is not None and hi < 0:
                    status = "reversed"
                pair["status"] = status
                decisions.append(status)
    require(len(decisions)==2, "wrong family size")
    report["primary_pass"] = all(d=="supported" for d in decisions)
    return report


def verify(folder, challenge=None):
    folder = Path(folder)
    report = read(folder/"score.json")
    seal = read(folder/"sealed.json")
    for name,key in (("sealed.json","sealed_sha"),("timing.json","timing_sha"),("outcomes.npz","outcomes_sha")):
        require(digest(folder/name) == report[key], "changed "+name)
    require(seal["job"].isdecimal() and all(report[key]==value for key,value in seal.items()),
            "report differs from sealed run")
    for key, value in expected().items():
        require(seal[key]==value, "unrecognized "+key)
    for name, value in sources().items():
        require(seal["code"][name] == value, "wrong staged source "+name)
    if (folder/"code.txt").is_file():
        require(digest(folder/"code.txt")==MANIFEST, "wrong source manifest")
    env = read(folder/"environment.json")
    require(env == report["environment"] and "GH200" in env["gpu"]
            and env["seed"] == r.m.START, "wrong device or seed")
    cfg = report["config"]
    require(cfg["cycles"] == 21 and cfg["step_size"] == 250 and cfg["training_noise_scale"] == .4
            and cfg["forward_dtype"] == "bfloat16" and cfg["init_std"] == 1, "wrong solver config")
    timing = {int(k): v for k,v in read(folder/"timing.json").items()}
    require(set(timing) == set(r.STREAMS) and all(set(v)==set(r.IDS) for v in timing.values()),
            "wrong fits or arms")
    seconds = 0.
    for methods in timing.values():
        for blocks in methods.values():
            for batch in blocks:
                require(0 <= batch["extra_bytes"] <= batch["peak_bytes"], "invalid recorded memory")
                seconds += batch["seconds"]
    require(0 < seconds <= report["elapsed_s"], "timed calls exceed entire run")
    with np.load(folder/"outcomes.npz", allow_pickle=False) as archive:
        out = dict(archive)
    check_outcomes(out)
    if challenge is not None:
        require(digest(folder/"private.npz")==seal["private_sha"], "private receipt mismatch")
        replay(folder/"private.npz", Path(challenge), out)
    flags = {k: out[k] for k in r.m.METRICS}
    for key,value in recompute(flags,timing).items():
        require(value == report[key], "recomputed "+key+" mismatch")
    report["replayed"] = challenge is not None
    return publication(report, flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--challenge", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.folder,args.challenge)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("verified job", result["job"], "replayed", result["replayed"], "primary_pass", result["primary_pass"])
