"""Shared guards for Isambard execution and table integrity."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from backbone import ALPHABET, checked, setup

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {f.name: digest(f) for f in sorted([*HERE.glob("*.py"), HERE/"run.slurm",
                                               HERE/"LOCK.md", HERE/"validation.json"])}


def save_json(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text+"\n")
    tmp.replace(path)


def start(run, seed):
    if not run.name.isdecimal() or os.environ.get("SLURM_JOB_ID") != run.name:
        raise RuntimeError("Run via the Isambard Slurm launcher")
    setup(run, seed)
    if "GH200" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected the Isambard GH200")


def manifest(split):
    return json.loads((HERE/"validation.json").read_text())[split]


def table(data, split, field):
    if split not in ("train", "dev", "test") or field not in ("question", "answer"):
        raise ValueError("unknown table")
    info = manifest(split)
    code = bytes((ALPHABET.find(chr(i))+1 for i in range(256)))
    path = checked(data/(split+".csv"), info["sha256"])
    with path.open(newline="") as f:
        flat = b"".join(row[field].encode("ascii") for row in csv.DictReader(f)).translate(code)
    values = np.frombuffer(flat, np.uint8).reshape((info["rows"], 900))
    if values.min() == 0:
        raise ValueError("unknown token")
    return torch.as_tensor(values.copy(), dtype=torch.int64, device="cuda")
