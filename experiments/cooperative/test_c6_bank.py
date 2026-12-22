"""Small synthetic four-shard bank. The deployed loader additionally runs on CUDA."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import c6_bank as b
from . import c6_mine as m
from . import c6_pool as pool


def grade(x, y, grids):
    return (grids == y[None, None]).all(-1)


@pytest.fixture()
def bank(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ROWS", 10)
    monkeypatch.setattr(m, "BLOCK", 5)
    monkeypatch.setattr(m, "STRIDE", 5)
    monkeypatch.setattr(m, "LENGTH", 6)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    parent = ["123","f"*64]
    monkeypatch.setitem(sys.modules, "c4_train", SimpleNamespace(PARENTS={"private": parent}))
    monkeypatch.setitem(sys.modules, "c3train", SimpleNamespace(
        verify=lambda: None, SEEDS={17: parent}, strict=grade))
    jobs = [str(10+i) for i in range(4)]
    tables = {}
    code = "".join(f"{b.digest(Path(p.__file__))}  {Path(p.__file__).name}\n" for p in (m,pool))
    for i, job in enumerate(jobs):
        run = tmp_path/"jobs"/job
        cases = run/"cases"
        cases.mkdir(parents=True)
        (run/"code.txt").write_text(code)
        data = np.zeros((m.ROWS,2,m.LENGTH), dtype=np.uint8)
        data[:,:,0] = np.arange(m.ROWS)[:,None] % 5
        data[:,:,1] = np.arange(m.ROWS)[:,None] // 5
        data[:,:,2] = i
        data[:,0,-1] = 2
        data[:,1,-1] = 5
        binary = cases/f"train-{i}.bin"
        data.tofile(binary)
        entries = [{} for _ in jobs]
        entries[i] = dict(file=binary.name, index=i, rows=m.ROWS, seed=pool.OFFSET+i,
                          csv_sha="f"*64, sha256=b.digest(binary))
        manifest = cases/"manifest.json"
        pool.write(manifest, dict(shards=entries, generator=pool.SOURCE,
                                  rows_per_shard=m.ROWS, total_rows=m.SHARDS*m.ROWS, local_shard=i))
        tables[f"train-{i}"] = dict(rows=m.ROWS, encoded_sha256=b.digest(binary), sha256="f"*64,
                                   seed=pool.OFFSET+i, excludes=pool.PREVIOUS+i*m.ROWS,
                                   manifest_sha=b.digest(manifest))
        cfg = dict(shard=i, seed=m.SEED, code=b.digest(run/"code.txt"), manifest_sha=b.digest(manifest),
                   input_sha=b.digest(binary), source=parent, private=parent, batch=m.BATCH,
                   block=m.BLOCK, stride=m.STRIDE, origin=m.DRAW)
        counts = dict(original_failed=4, retried=5, covered=1, misses=4, controls=1, rows=5)
        files = [dict(start=i*m.ROWS+lo, **counts) for lo in (0,5)]
        stats = dict(**cfg, job=job, blocks=2, **{k:2*v for k,v in counts.items()})
        pool.write(run/"config.json", cfg)
        pool.write(run/"progress.json", dict(**stats, config=cfg, files=files))
        x, y = torch.from_numpy(data).long().unbind(1)
        grid = x[:,None].repeat(1,7,1).byte()
        control = torch.cat([m.control_mask(f["start"], 5) for f in files])
        grid[control, 2] = y[control].byte()
        out = dict(ids=torch.arange(m.ROWS)+i*m.ROWS, x=x, y=y, valid=grade(x,y,grid.transpose(0,1)[None])[0].T,
                   grid=grid, p=torch.full((m.ROWS,7,m.LENGTH,3,6), 1/6, dtype=torch.float16))
        torch.save(out, run/"bank.pt")
        pool.write(run/"done.json",dict(**stats, progress_sha=b.digest(run/"progress.json"),
                                        sha256=b.digest(run/"bank.pt")))
    training = tmp_path/"training.json"
    pool.write(training, dict(tables=tables, d4_disjoint=True,
               previous=dict(c5=pool.C5, generator=pool.SOURCE, layouts=pool.PREVIOUS)))
    return tmp_path, jobs, training


def test_load_four_checked_shards(bank):
    data, spec = b.load(*bank)
    assert data["ids"].tolist() == list(range(40))
    assert spec["retained"] == 40 and spec["covered"] == 8 and spec["misses"] == 32
    assert [s["job"] for s in spec["shards"]] == bank[1]
    with pytest.raises(ValueError):
        b.load(bank[0], bank[1][::-1], bank[2])


@pytest.mark.parametrize("filename", ["cases/train-2.bin","cases/manifest.json",
                                      "code.txt","progress.json","bank.pt"])
def test_tamper_mining_or_inputs(bank, filename):
    file = bank[0]/"jobs"/"12"/filename
    with file.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        b.load(*bank)


@pytest.mark.parametrize("field", ["ids", "valid", "x", "p"])
def test_tamper_semantics_with_rehashed_bank(bank, field):
    folder = bank[0]/"jobs"/"10"
    path = folder/"bank.pt"
    data = torch.load(path, weights_only=True)
    data[field][0] = 1
    torch.save(data, path)
    receipt = folder/"done.json"
    pool.write(receipt, dict(b.read(receipt), sha256=b.digest(path)))
    with pytest.raises(ValueError):
        b.load(*bank)


def test_tamper_independent_audit(bank):
    src = bank[2]
    d = json.loads(src.read_text())
    d["tables"]["train-2"]["encoded_sha256"] = "0"*64
    pool.write(src,d)
    with pytest.raises(ValueError):
        b.load(*bank)
