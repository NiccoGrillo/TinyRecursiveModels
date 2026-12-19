"""Fresh originals for a single locked comparison after the 192 MiB prefix."""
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
OLD = HERE.parent/'recurrent_repair'
PREVIOUS = HERE.parent/"consequence_reader"
SIZES = dict(revisit=81920)
N = sum(SIZES.values())
LIVE = HERE.parent/"live_pairing"
SALT = "saved-state-return/v1/"
SYMBOL = HERE.parent/"symbol_pairing"
SOURCE = "a3e5128979d2d3e2334da9433f655c1ce36b79b5354d92a8fbd39ee4df255400"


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
    live = json.loads((LIVE/"cohort.json").read_text())
    assert sha(LIVE/"ids.json.gz")==live["ids"]
    ids.update(json.loads(gzip.decompress((LIVE/"ids.json.gz").read_bytes())))
    assert len(ids)==172032
    earlier_repair = json.loads((OLD/"cohort.json").read_text())
    assert sha(OLD/"ids.json.gz")==earlier_repair["ids"]
    ids.update(set().union(*json.loads(gzip.decompress((OLD/"ids.json.gz").read_bytes())).values()))
    assert len(ids)==434176
    replica = json.loads((OLD/"replica.json").read_text())
    assert sha(OLD/"replica.json.gz")==replica["ids"]
    ids.update(json.loads(gzip.decompress((OLD/"replica.json.gz").read_bytes()))["replica"])
    assert len(ids)==483328
    controls = json.loads((OLD/"controls.json").read_text())
    assert sha(OLD/"controls.json.gz")==controls["ids"]
    ids.update(json.loads(gzip.decompress((OLD/"controls.json.gz").read_bytes()))["controls"])
    assert len(ids)==516096
    last = json.loads((PREVIOUS/"cohort.json").read_text())
    assert sha(PREVIOUS/"ids.json.gz")==last["ids"]
    ids.update(set.union(*map(set,json.loads(gzip.decompress((PREVIOUS/"ids.json.gz").read_bytes())).values())))
    assert len(ids)==811008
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
    prefix = raw[:201326592]
    assert hashlib.sha256(prefix).hexdigest()==last["source"]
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
    splits,files = {},{}
    offset = 0
    for part,size in SIZES.items():
        sl = slice(offset,offset+size)
        splits[part] = names[sl]
        target = a.out/(part+".npz")
        np.savez_compressed(target,ids=np.asarray(names[sl]),x=np.asarray(x[sl],np.uint8)+1,
                            y=np.asarray(y[sl],np.uint8)+1)
        files[part] = sha(target)
        offset += size
    (HERE/"ids.json.gz").write_bytes(gzip.compress(json.dumps(splits,separators=(",",":")).encode(),mtime=0))
    manifest = dict(n=N,source_commit=prior["source_commit"],source=SOURCE,cut=cut,
            prefix=last["source"],effects=sha(PREVIOUS/"cohort.json"),effect_ids=last["ids"],controls=sha(OLD/"controls.json"),control_ids=controls["ids"],
            live=sha(LIVE/"cohort.json"),live_ids=live["ids"],
            symbol=sha(SYMBOL/"cohort.json"),symbol_ids=earlier["ids"],
            previous=sha(PREV/"cohort.json"),prior_ids=prior["all_ids"],generator=sha(Path(__file__)),
            salt=SALT,enumerator=prior["enumerator"],ids=sha(HERE/"ids.json.gz"),
            replication=sha(OLD/"replica.json"),replica_ids=replica["ids"],
            previous_repair=sha(OLD/"cohort.json"),prior_repair_ids=earlier_repair["ids"],
            order=digest("".join(names)),sizes=SIZES,files=files,families=Counter(families))
    (HERE/"cohort.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest,flush=True)


if __name__=="__main__":
    main()
