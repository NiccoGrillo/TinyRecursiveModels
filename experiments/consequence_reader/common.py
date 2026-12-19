"""Shared file, checkpoint, and execution contracts for the consequence reader."""
import argparse
import gzip
import json
import os
from pathlib import Path
import numpy as np
import torch

from experiments.decision_stability.model import sha256
from experiments.recurrent_repair import bank as original
from experiments.recurrent_repair.evaluate import fits
from experiments.recurrent_repair.control_cal import LOCK

HERE = Path(__file__).parent
BASE = "b13627e5372bdab8879eacb8642138ba4f33bcaa"
SEEDS = (17,47,83)
TRAIN = ("__init__.py","common.py","inputs.py","cohort.json","ids.json.gz",
         "BANK.md","prefix.py","bank.py","run.slurm")
B = 1024


def sources(files=()):
    old = original.sources((*LOCK,"../adaptive_depth/live.py"))
    return {**{"../recurrent_repair/"+k:v for k,v in old.items()},
            **{k:sha256(HERE/k) for k in (*TRAIN,*files)}}


def args():
    p = argparse.ArgumentParser()
    for name in ("weights","config","data","fresh","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",type=int,required=True,choices=range(5))
    a = p.parse_args()
    a.batch = 64
    a.device = "cuda"
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return a


def init(a,files=()):
    model,base,meta = original.init(a)
    root = Path(os.environ["PH_OLD"])
    nets = fits(root)
    assert ("parent",17) in nets and ("parent",47) in nets
    meta.update(sources=sources(files),base_revision=BASE)
    return model,nets,base,meta


def read(a,key,base):
    spec = json.loads((HERE/"cohort.json").read_text())
    assert spec["generator"]==sha256(HERE/"inputs.py")
    assert spec["ids"]==sha256(HERE/"ids.json.gz")
    file = a.fresh/(key+".npz")
    assert sha256(file)==spec["files"][key]
    with np.load(file,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))[key]
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        x,y = io["x"],io["y"]
    assert x.shape==y.shape==(spec["sizes"][key],81)
    assert np.all((x==1)|(x==y)) and y.min()==2 and y.max()==10
    return x,y


def records(root,key,count):
    meta = json.loads((HERE/"evidence"/(key+"-cluster.json")).read_text())
    assert meta["base_revision"]==BASE and len(meta["raw"])==count
    for i,(job,name) in enumerate(meta["raw"].items()):
        path = root/job
        assert sha256(path)==meta["hashes"][name]
        data = json.loads(path.read_text())
        assert data["mode"]==i and data["base_revision"]==BASE
        yield path.parent,data
