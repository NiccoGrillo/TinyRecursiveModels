"""Cross-fit assignment and identity checks, independent of the real data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from . import folds


def test_disjoint_assignment_is_layout_keyed():
    x=np.random.default_rng(42).integers(1,6,(1000,900),dtype=np.uint8)
    order=np.random.default_rng(71).permutation(len(x))
    hold=[]
    for seed in folds.SEEDS:
        used, omitted=folds.split(x,seed)
        assert len(used)==750 and len(omitted)==250
        assert np.array_equal(np.sort(np.r_[used,omitted]),np.arange(1000))
        assert np.array_equal(omitted,np.sort(order[folds.split(x[order],seed)[1]]))
        hold.append(omitted)
    assert np.array_equal(np.sort(np.concatenate(hold)),np.arange(1000))
    x[1]=x[0]
    with pytest.raises(ValueError,match="duplicate"):
        folds.split(x,folds.SEEDS[0])


def test_submission_manifests_and_queue():
    root=Path(__file__).parent
    evidence=root/"evidence"
    records=json.loads((evidence/"c7.json").read_text())["jobs"]
    assert len({r["id"] for r in records})==len(records)
    for row in records:
        frozen=(evidence/(row["version"]+".sha256")).read_bytes()
        assert hashlib.sha256(frozen).hexdigest()==row["code"]
        assert row["minutes"]<=600
    for tag in ("fold1","roles1","roleeval1","mix1"):
        manifest=(evidence/(tag+".sha256")).read_text().splitlines()
        for line in manifest:
            expected,name=line.split()
            if name.startswith(("roles","mix","C7_","MIX_","c7_","folds.")):
                path=(evidence/"roles1.sha256" if name=="roles.sha256" else root/name)
                assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,(tag,name)
