"""Independently replay the locked paired analysis from sealed outcome flags."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from . import paired


def read_records(folder, report):
    flags = {k:[] for k in paired.METRICS}
    choices, changed = [], []
    for seed,detail in zip(paired.SEEDS,report["details"],strict=True):
        file = folder/f"outcomes-{seed}.npz"
        if seed!=detail["seed"] or hashlib.sha256(file.read_bytes()).hexdigest()!=detail["outcomes"]:
            raise ValueError("unverified local replay")
        with np.load(file, allow_pickle=False) as data:
            choices.append(data["choices"])
            changed.append(data["changed"])
            for name in flags:
                flags[name].append(data[name].reshape(1000,3,8).transpose(0,2,1))
    flags = {k:np.stack(group) for k,group in flags.items()}
    select = {k:np.stack([v%8,v//8],-1)
              for k,v in zip(report["ids"],np.stack(choices).transpose(2,0,1),strict=True)}
    return flags, select, np.stack(changed)


def verify(flags, select, changed, report):
    replay = paired.score(select,flags,paired.SEEDS,np.arange(1000))
    assert replay["passes"]==report["passes"]
    assert replay["switches"]["matrix"]==report["switches"]["matrix"]
    for k,out in replay["metrics"].items():
        stored = report["metrics"][k]
        for field in ("available","gains","losses","decisions","paired_ci95_pp"):
            assert out[field]==stored[field]
        for field in ("change_pp","by_seed_pp"):
            np.testing.assert_allclose(out[field],stored[field],atol=1.e-10,rtol=0.)
        for method,r in out["rates"].items():
            for field,value in r.items():
                np.testing.assert_allclose(value,stored["rates"][method][field],atol=1.e-10,rtol=0.)
    assert changed.shape==(3,1000,5) and changed.dtype==np.bool_ and not changed[:,:,0].any()
    for i,detail in enumerate(report["details"]):
        for j,rival in enumerate(report["ids"][1:],1):
            assert changed[i,:,j].sum()==detail["changes"][rival]["changed"]
    return replay


def depth(flags, select):
    """Descriptive opportunity counts over a single shared bank. No latency inference."""
    result = {}
    for k,hit in flags.items():
        by_time = hit.any(axis=2)
        cumulative = np.maximum.accumulate(by_time,axis=2)
        early_only = cumulative[:,:,1] & ~by_time[:,:,2]
        result[k] = dict(
            at_time=by_time.sum((0,1)).tolist(),
            by_time=cumulative.sum((0,1)).tolist(),
            early_only=int(early_only.sum()),
            realized={})
        for method,ix in select.items():
            success = hit[np.arange(len(hit))[:,None],np.arange(hit.shape[1]),ix[...,0],ix[...,1]]
            result[k]["realized"][method] = dict(
                early_only_correct=int((success & early_only).sum()),
                time_of_pick=np.bincount(ix[...,1].reshape(-1),minlength=3).tolist())
    return result


def local_comparisons(flags, select):
    """Additional comparisons chosen after observing the main scores."""
    rows = np.arange(1000)
    out = {}
    for key,v in flags.items():
        hit = {m:v[np.arange(3)[:,None],rows,ids[...,0],ids[...,1]] for m,ids in select.items()}
        out[key] = {}
        for arm in ("scalar","vote","energy"):
            delta = hit["local"].astype(np.int8)-hit[arm]
            out[key][arm] = dict(gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                                 change_pp=100*float(delta.mean()),by_seed_pp=(delta.mean(1)*100).tolist(),
                                 ci95=paired.bootstrap(delta))
    return out


def summarize(folder):
    evidence = Path(__file__).parent/"evidence"
    report = json.loads((evidence/"score.json").read_text())
    flags, select, changed = read_records(folder,report)
    replay = verify(flags,select,changed,report)
    return dict(job=report["deployment"]["job"],seeds=list(paired.SEEDS),layouts=1000,
                clocks=[42,84,168],verified=True,passes=replay["passes"],
                opportunity=depth(flags,select),exploratory_local=local_comparisons(flags,select))


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,allow_nan=False))
