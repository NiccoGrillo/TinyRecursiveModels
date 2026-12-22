"""Deterministic cross-fitting of A1 training data. No test cases."""
import hashlib
from pathlib import Path
import numpy as np

SEEDS=(701,709,719,727)


def split(tokens, seed):
    if seed not in SEEDS or tokens.shape != (1000,900) or tokens.dtype != np.uint8:
        raise ValueError("unexpected fold inputs")
    keys=[hashlib.sha256(b"ph-c7-fold-1/"+row.tobytes()).digest() for row in tokens]
    if len(set(keys))!=1000:
        raise ValueError("duplicate training layout")
    order=sorted(range(len(keys)),key=keys.__getitem__)
    omitted=np.sort(order[SEEDS.index(seed)::4])
    used=np.setdiff1d(np.arange(len(keys)),omitted)
    return used,omitted


def prepare(train, dst, seed, original, write, digest):
    from dataset.common import write_hrm_split
    # The unmodified A1 data builder checks all six original file digests.
    arrays=original(train,dst.parent/"source_arrays")
    used,omitted=split(arrays["inputs"],seed)
    data={k:arrays[k][used] for k in ("inputs","labels","puzzle_identifiers")}
    idx=np.arange(len(used)+1,dtype=np.int32)
    data.update(group_indices=idx,puzzle_indices=idx)
    meta=dict(pad_id=0,ignore_label_id=0,blank_identifier_id=0,vocab_size=6,seq_len=900,
              num_puzzle_identifiers=1,total_groups=len(used),mean_puzzle_examples=1.0,
              sets=["all"],total_samples=None)
    dst.mkdir()
    write_hrm_split(str(dst),"train",data,meta)
    info=dict(seed=seed,n_train=len(used),n_hold=len(omitted),indices=omitted.tolist(),
              files={p.name:digest(p) for p in sorted((dst/"train").iterdir())},
              split_code=digest(Path(__file__)))
    write(dst.parent/"fold.json",info)
    return data,info
