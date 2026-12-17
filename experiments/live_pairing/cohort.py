"""New certified originals after every complete record of the pinned 32 MiB prefix."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.released_digits.cohort import (HERE as PREV, WORLD_FILES, form,
                                              sha, digest, certify)
from experiments.released_digits.report import membership

HERE = Path(__file__).parent
N = 49152
SALT = "live-pair/v1/"
SYMBOL = HERE.parent/"symbol_pairing"
SOURCE = "3660ec62d59fcb4bf016cc5eb2208f9eeefb1d5e51943b346aae1771b9321824"


def main():
    parser = argparse.ArgumentParser()
    for name in ("private","matched","enumerator","source","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a = parser.parse_args()
    prior = json.loads((PREV/"cohort.json").read_text())
    ids = set().union(*membership().values())
    assert len(ids)==73728
    earlier = json.loads((SYMBOL/"cohort.json").read_text())
    assert sha(SYMBOL/"ids.json.gz")==earlier["ids"]
    ids.update(json.loads(gzip.decompress((SYMBOL/"ids.json.gz").read_bytes())))
    assert len(ids)==122880
    assert sha(a.source)==SOURCE and sha(a.enumerator)==prior["enumerator"]
    assert sha(a.matched/"cohort.json")==prior["membership"]
    assert sha(a.matched/"residual/train.npz")==prior["training"]
    previous = json.loads((a.matched/"cohort.json").read_text())
    blocked = set(previous["dev_ids"]+previous["heldout_ids"]+previous["original_ids"]) | ids
    sealed = set(previous["heldout_ids"])
    forms = set()
    with np.load(a.matched/"residual/train.npz",allow_pickle=False) as t:
        blocked.update(t["ids"].tolist())
        for arr in (t["x"],t["y"]+1):
            forms.update(form(v.tolist()) for v in arr)
    for name in WORLD_FILES:
        for r in json.loads((a.private/(name+".json")).read_text()):
            blocked.add(r["id"])
            forms.update(form(v) for v in [r["board"],*r.get("solutions",[r.get("solution")])])
    for name in prior["previous"]:
        blocked.update(json.loads((PREV.parent/name).read_text())["ids"])
    records = {}
    seen = set()
    raw = a.source.read_bytes()
    prefix = raw[:33554432]
    assert hashlib.sha256(prefix).hexdigest()==prior["source"]
    cut = prefix.count(b"\n")-1
    for i,r in enumerate(csv.DictReader(raw[:raw.rfind(b"\n")+1].decode().splitlines())):
        x = bytes(map(int,r["question"].replace(".","0")))
        uid = hashlib.sha256(x).hexdigest()
        if uid in sealed:
            continue
        y = bytes(map(int,r["answer"]))
        if uid in ids:
            seen.add(uid)
        if i<cut or uid in blocked:
            forms.update([form(x),form(y)])
            blocked.add(uid)
        else:
            records[uid] = (x,y,r["source"])
    assert seen==ids
    rows = []
    for uid in sorted(records,key=lambda u:digest(SALT+u)):
        x,y,family = records[uid]
        keys = {form(x),form(y)}
        if keys & forms or uid in blocked:
            continue
        assert len(x)==len(y)==81 and x.count(0)>=17
        rows.append((uid,list(x),list(y),family))
        forms.update(keys)
        if len(rows)==N:
            break
    print("available",len(records),"selected",len(rows),flush=True)
    assert len(rows)==N
    for k in range(0,N,2048):
        certify(a.enumerator,rows[k:k+2048],node_limit=10_000_000)
    names,x,y,families = zip(*rows)
    assert not set(names)&blocked
    np.savez_compressed(a.out,ids=np.asarray(names),x=np.asarray(x,np.uint8)+1,
                        y=np.asarray(y,np.uint8)+1)
    (HERE/"ids.json.gz").write_bytes(gzip.compress(json.dumps(names,separators=(",",":")).encode(),mtime=0))
    manifest = dict(n=N,source_commit=prior["source_commit"],source=SOURCE,cut=cut,
            prefix=prior["source"],symbol=sha(SYMBOL/"cohort.json"),symbol_ids=earlier["ids"],
            previous=sha(PREV/"cohort.json"),prior_ids=prior["all_ids"],generator=sha(Path(__file__)),
            salt=SALT,enumerator=prior["enumerator"],ids=sha(HERE/"ids.json.gz"),
            order=digest("".join(names)),sha=sha(a.out),families=Counter(families))
    (HERE/"cohort.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest,flush=True)


if __name__=="__main__":
    main()
