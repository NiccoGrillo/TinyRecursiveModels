"""Training-only audit of which relations are exposed by solution frequencies.

Row, column and box identifiers are confined to this diagnostic. Never imported
by the reader, fitting process, masks, generator or evaluation.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def audit(answers):
    n,m = answers.shape
    assert m==81
    i,j = np.triu_indices(81,1)
    count = np.zeros(len(i),np.int64)
    for start in range(0,n,512):
        y = answers[start:start+512]
        count += (y[:,i]==y[:,j]).sum(0)
    same = (i//9==j//9)|(i%9==j%9)|((i//27==j//27)&(i%9//3==j%9//3))
    def distribution(mask):
        v = count[mask]
        return dict(n=len(v),never=int((v==0).sum()),minimum=int(v.min()),
                    median=float(np.median(v)),maximum=int(v.max()))
    return dict(same_unit=distribution(same),different_units=distribution(~same))


def read_banks(root,jobs):
    samples,keys = [],[]
    hashes = {}
    for i,job in enumerate(jobs):
        src = root/job/"train.npz"
        meta = json.loads((src.parent/"bank.json").read_text())
        hashes[job] = hashlib.sha256(src.read_bytes()).hexdigest()
        assert meta["shard"]==i and hashes[job]==meta["parts"]["train"]["sha"]
        with np.load(src,allow_pickle=False) as io:
            one = io["stage"]==1
            samples.append(io["answer"][one])
            keys.append(io["index"][one])
    keys = np.concatenate(keys).astype("<i8")
    assert len(keys)==len(np.unique(keys))==7279
    return dict(indices=hashlib.sha256(keys.tobytes()).hexdigest(),hashes=hashes,n=len(keys),
                counts=audit(np.concatenate(samples)))


if __name__=="__main__":
    print(json.dumps(read_banks(Path(sys.argv[1]),sys.argv[2:]),indent=2))
