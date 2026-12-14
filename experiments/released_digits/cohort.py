"""New digits experiment. Exclude all complete records from the original 8 MiB prefix."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.adaptive_clues.feasibility import SOURCE_SHA,WORLD_FILES
from experiments.parallel_hypotheses_worlds.generate import canonical,digest,sha
from experiments.proof_by_cases.audit import certify

HERE = Path(__file__).parent
SOURCE = "9e131b2df1724a68e47b185d50217881e14db96799dc3df086540472cdf74ae5"
SIZES = dict(audit=8192,train=49152,cal=4096,test=12288)
SALT = "nine-release/v1/"


def form(x):
    return bytes(canonical(x))


def main():
    parser = argparse.ArgumentParser()
    for name in ("private","matched","enumerator","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a = parser.parse_args()
    raw = (a.out/"train.part").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE
    start = raw[:8*1024*1024]
    assert hashlib.sha256(start).hexdigest()==SOURCE_SHA
    cut = start.count(b"\n")-1
    membership = a.matched/"cohort.json"
    previous = json.loads(membership.read_text())
    training = a.matched/"residual/train.npz"
    blocked = set(previous["dev_ids"]+previous["heldout_ids"]+previous["original_ids"])
    forms = set()
    with np.load(training,allow_pickle=False) as t:
        blocked.update(t["ids"].tolist())
        for arr in (t["x"],t["y"]+1):
            forms.update(form(v.tolist()) for v in arr)
    for name in WORLD_FILES:
        for r in json.loads((a.private/(name+".json")).read_text()):
            blocked.add(r["id"])
            forms.update(form(v) for v in [r["board"],*r.get("solutions",[r.get("solution")])])
    older = [HERE.parent/k for k in ("adaptive_depth/cohort.json","adaptive_depth/replication.json",
             "clocked_trials/cohort.json","conditional_response/cohort.json",
             "continuation_value/cohort.json","workspace_synthesis/cohort.json",
             "workspace_synthesis/confirmation.json")]
    for path in older:
        blocked.update(json.loads(path.read_text())["ids"])
    held = set(previous["heldout_ids"])
    records = {}
    for i,r in enumerate(csv.DictReader(raw[:raw.rfind(b"\n")+1].decode().splitlines())):
        x = bytes(map(int,r["question"].replace(".","0")))
        uid = hashlib.sha256(x).hexdigest()
        if uid in held:
            continue
        y = bytes(map(int,r["answer"]))
        if i<cut:
            forms.update([form(x),form(y)])
            blocked.add(uid)
        elif uid not in blocked:
            records[uid] = (x,y,r["source"])
    print("available before deduplication",len(records),flush=True)
    manifest = dict(source=SOURCE,source_commit="58942f96baeb572ca3127e2a9e9c70f330783d6b",
           excluded_prefix=SOURCE_SHA,cut=cut,training=sha(training),membership=sha(membership),
           previous={str(k.relative_to(HERE.parent)):sha(k) for k in older},
           salt=SALT,enumerator=sha(a.enumerator),generator=sha(Path(__file__)),parts={})
    ordered = iter(sorted(records,key=lambda u:digest(SALT+u)))
    names = {}
    for split,n in SIZES.items():
        rows = []
        while len(rows)<n:
            uid = next(ordered)
            x,y,family = records[uid]
            keys = {form(x),form(y)}
            if keys & forms or uid in blocked:
                continue
            assert len(x)==len(y)==81 and x.count(0)>=17
            rows.append((uid,list(x),list(y),family))
            forms.update(keys)
        for k in range(0,n,2048):
            certify(a.enumerator,rows[k:k+2048],node_limit=10_000_000)
        ids,x,y,families = zip(*rows)
        assert not set(ids)&blocked
        blocked.update(ids)
        path = a.out/(split+".npz")
        np.savez_compressed(path,ids=np.asarray(ids),x=np.asarray(x,np.uint8)+1,
                            y=np.asarray(y,np.uint8)+1)
        names[split] = ids
        manifest["parts"][split] = dict(n=n,sha=sha(path),ids=digest("".join(ids)),
                                        families=Counter(families))
        print(split,n,sha(path),flush=True)
    (HERE/"ids.json.gz").write_bytes(gzip.compress(json.dumps(names,separators=(",",":")).encode(),mtime=0))
    manifest["all_ids"] = sha(HERE/"ids.json.gz")
    (HERE/"cohort.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
