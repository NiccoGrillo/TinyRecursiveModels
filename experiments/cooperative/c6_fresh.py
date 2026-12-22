"""Publish locked C6 generated Maze splits for inference. No label upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .c6_pool import FIXED, PREVIOUS, ROWS, SHARDS, sha, write

BATCH = 16
START = {"dev": 540000000, "confirm": 550000000}
EVIDENCE = Path(__file__).parent / "evidence"


def draws(split,seed,batch):
    if (split not in FIXED or seed != 17 or type(batch) is not int
            or not 0 <= batch < FIXED[split][1]//BATCH):
        raise ValueError("unregistered C6 draw")
    start = START[split]+100*batch
    return start,start+20,start+40,start+60


def draw_manifest(split):
    batches = FIXED[split][1]//BATCH
    raw = json.dumps([[17,i,*draws(split,17,i)] for i in range(batches)],
                     separators=(",",":")).encode("ascii")
    return dict(batch=BATCH, fits=[17], batches_per_fit=batches,
                donor_start={"17":START[split]},stride=100,retry_offset=20,
                specialist_offset=40, adapted_eight_offset=60,
                specialist_noise_offsets=[7,8], schedule_sha256=hashlib.sha256(raw).hexdigest())


def questions(path, rows):
    data = bytearray()
    with path.open("rb") as f:
        if f.readline()!=b"source,question,answer,rating\n":
            raise ValueError("table schema")
        for line in f:
            q = line.split(b",",2)[1]
            if len(q)!=900 or q.strip(b"# SG"):
                raise ValueError("token schema")
            data.extend(q)
    if len(data)!=rows*900:
        raise ValueError("table length")
    return data


def prepare(root, split):
    audit = json.loads((root/"audited.json").read_text())
    training = json.loads((root/"training.json").read_text())
    train_sha = sha(root/"training.json")
    if (not audit["d4_disjoint"] or not training["d4_disjoint"] or
            audit["previous"] != training["previous"] or
            any(audit["tables"][key]!=row for key,row in training["tables"].items()) or
            len(training["tables"]) != SHARDS or sha(EVIDENCE/"c6_training.json")!=train_sha):
        raise ValueError("mismatched training geography")
    test = audit["tables"][split]
    seed,rows = FIXED[split]
    old = PREVIOUS+SHARDS*ROWS+(FIXED["dev"][1] if split=="confirm" else 0)
    src = root/(split+".csv")
    if ((test["seed"],test["rows"],test["excludes"])!=(seed,rows,old)
            or sha(src)!=test["sha256"]):
        raise ValueError("mismatched evaluation cohort")
    raw = questions(src,rows)
    receipt = dict(split=split, test=test, training_sha=train_sha, d4_disjoint=True,
                   questions_sha256=hashlib.sha256(raw).hexdigest(), draws=draw_manifest(split),
                   tie_order="DLRU", min_vertices=110, code={"c6_fresh.py":sha(Path(__file__))},
                   audit_sha=sha(root/"audited.json"))
    dst = root/("eval-"+split)
    dst.mkdir(mode=0o700,exist_ok=True)
    if (dst/"fresh.json").exists():
        if (json.loads((dst/"fresh.json").read_text())!=receipt or
                sha(dst/"test.csv")!=test["sha256"] or
                sha(dst/"questions.bin")!=receipt["questions_sha256"]):
            raise ValueError("unexpected existing files")
    else:
        os.link(src,dst/"test.csv")
        with (dst/"questions.bin").open("xb") as f:
            f.write(raw)
        write(dst/"fresh.json",receipt)
    return sha(dst/"fresh.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    for split in FIXED:
        print(split,prepare(args.root,split))
