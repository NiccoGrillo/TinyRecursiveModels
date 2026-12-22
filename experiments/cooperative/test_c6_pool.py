import hashlib
import io
import json
from pathlib import Path
import subprocess

import pytest

from . import c6_fresh as fresh, c6_pool as pool
from .c6_score import stage


def test_binary_encoding_and_questions(tmp_path):
    q = b"S"+b" "*108+b"G"+b"#"*790
    y = q.replace(b" ",b"o")
    path = tmp_path/"path.csv"
    raw = b"source,question,answer,rating\n,"+q+b","+y+b",110\n"
    path.write_bytes(raw)
    stream = io.BytesIO()
    result = pool.pack(path,stream,1)
    assert result == pool.pack(path,None,1) == hashlib.sha256(stream.getvalue()).hexdigest()
    assert len(stream.getvalue()) == 1800 and stream.getvalue()[0:2] == bytes([3,2])
    assert stream.getvalue()[900:902] == bytes([3,5])
    assert fresh.questions(path,1) == q
    with pytest.raises(ValueError):
        pool.pack(path,None,2)
    path.write_bytes(raw.replace(b"110",b"111"))
    with pytest.raises(ValueError):
        pool.pack(path,None,1)


def test_published_manifest_reuses_no_earlier_layout_or_seed():
    assert pool.PREVIOUS == 328728 + 65536
    seeds = set(range(pool.OFFSET,pool.OFFSET+pool.SHARDS))
    assert seeds.isdisjoint([x[0] for x in pool.FIXED.values()])
    assert fresh.draws("dev",17,4095)[-1]+8 < fresh.draws("confirm",17,0)[0]
    with pytest.raises(ValueError):
        fresh.draws("dev",17,4096)
    with pytest.raises(ValueError):
        fresh.draws("confirm",53,0)


def test_mining_preflight_and_training_share_code_and_checks():
    root = Path(__file__).resolve().parent
    records = {tag: {name:h for h,name in
               (l.split() for l in (root/"evidence"/(tag+".sha256")).read_text().splitlines())}
               for tag in ("m1","p1","t1","v1")}
    t = records["t1"]
    for name in ("c6_train.py","c6_model.py","c6_objective.py","c6_bank.py","C6_LOCK.md"):
        assert records["p1"][name] == t[name] == records["v1"][name] == pool.sha(root/name)
    assert stage("m").items() <= stage("t").items() < stage("v").items()
    for path in (*root.glob("c6*.sh"),*root.glob("c6*.slurm")):
        subprocess.run(["bash","-n",str(path)],check=True)
    stats = json.loads((root/"evidence/c6.json").read_text())
    check = next(j for j in stats["jobs"] if j["arm"]=="check")
    assert check["done"]["optimizer_steps"] == 0
    assert check["state"] == "COMPLETED"
