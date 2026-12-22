"""Descriptive comparisons following the pre-specified development screen.

Run python -B -m experiments.cooperative.c6_development PRIVATE_MIRROR.
Reads only the sealed development predictions and their aggregate results.
"""
from pathlib import Path
import argparse
import json

import numpy as np

from . import c5_analysis, c6_score as score


def paired(gains, losses, eligible, n):
    """For one draw per maze the complete signed difference table is sufficient."""
    score.require(0 <= gains and 0 <= losses and gains+losses <= eligible <= n, "bad counts")
    diff = np.repeat([1, -1, 0], [gains, losses, n-gains-losses])
    return c5_analysis._contrast((diff > 0)[:,None], (diff < 0)[:,None],
                                 (np.arange(n) < eligible)[:,None])


def summarize(report, gates):
    n = report["layouts"]
    score.require(report["verified"] and report["split"] == "dev" and n == 65536
                  and gates.shape == (n,3), "expected verified development results only")
    output = {}
    for i, arm in enumerate(score.TRAINED):
        g = report["gates"][arm]
        a, b = g["opportunity"], g["all"]
        v = gates[:,i].astype(np.float64)
        score.require(v.mean() == b["mean"], "gate mean mismatch")
        output[arm] = dict(
            rescue=paired(a["gains"],a["losses"],a["n"],n),
            returned=paired(b["returned_gains"],b["returned_losses"],n,n),
            strength=dict(sd=float(v.std()), q05=float(np.quantile(v,.05)), q95=float(np.quantile(v,.95))))
    for field, key in [("rescue","conditional_worker"), ("returned","returned")]:
        score.require(output["full"][field]==report["contrasts"]["release"][key], "replay mismatch")
    return output


def analyze(mirror):
    path = score.EVIDENCE/"c6_results.json"
    r = score.read(path)
    score.require(r["split"]=="dev", "development only")
    blocks = []
    for job in r["jobs"]:
        archive = mirror/"jobs"/job["job"]/"predictions.npz"
        score.require(score.digest(archive)==job["predictions"], "changed predictions")
        with np.load(archive,allow_pickle=False) as p:
            score.require(p["methods"].tolist()==list(score.METHODS), "changed policy order")
            blocks.append(p["gate"])
    return dict(exploratory=True, baseline="release", split="dev", registered_sha=score.digest(path),
                source_sha=score.digest(Path(__file__)), arms=summarize(r,np.concatenate(blocks)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mirror",type=Path)
    print(json.dumps(analyze(cli.parse_args().mirror),indent=2,allow_nan=False))
