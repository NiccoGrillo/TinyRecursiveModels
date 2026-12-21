"""A3 provenance and indexing checks. No real training data or model calls."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from . import contrast, selector_data as d


EVIDENCE = Path(__file__).parent/"evidence"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    return _sha(path)


def _metadata(root, seed):
    # Reconstruct the frozen files with the exact key order of contrast.run
    # and the whitespace of solver.write, then verify the committed seals.
    for dst, src in (("aggregate.json","reader.json"), ("sources.json","reader_sources.json")):
        (root/dst).write_bytes((EVIDENCE/src).read_bytes())
    aggregate = json.loads((root/"aggregate.json").read_bytes())
    report = next(r for r in aggregate["reports"] if r["seed"] == seed)
    directory = root/f"9774300-{seed}"
    directory.mkdir()
    frozen = {k:report[k] for k in list(report)[:list(report).index("checkpoints")]}
    digest = _write(directory/"frozen.json", frozen)
    sealed = dict(frozen=digest, banks=report["banks"])
    assert _write(directory/"sealed.json", sealed) == report["sealed"]
    return directory, aggregate, report, frozen


@pytest.mark.parametrize("seed", [17,53,107])
def test_exact_committed_seed_and_hash_chain(tmp_path, seed):
    directory, _, report, _ = _metadata(tmp_path, seed)
    assert d._report(tmp_path,seed) == (directory,report)
    assert (d.ROWS,d.STARTS,d.CELLS) == (1000,8,900)
    assert d.STEPS == contrast.STEPS and d.CLOCKS == contrast.CLOCKS


def _fixture(root, monkeypatch, edit=None):
    seed = 53
    directory, audit, report, frozen = _metadata(root, seed)
    train = root/"arrays"/"train"
    train.mkdir(parents=True)
    monkeypatch.setattr(d, "ROWS", 5)
    monkeypatch.setattr(d, "CELLS", 7)
    x = np.arange(35,dtype=np.uint8).reshape(5,7)%4+1
    y = x.copy()
    y[:,1] = 5
    for name, value, attr in (("inputs",x,"INPUTS_SHA"), ("labels",y,"LABELS_SHA")):
        path = train/f"all__{name}.npy"
        np.save(path,value,allow_pickle=False)
        monkeypatch.setattr(d,attr,_sha(path))
    frozen["rows"] = report["rows"] = len(x)
    digest = _write(directory/"frozen.json",frozen)
    banks = {}
    # Reverse insertion order. Each synthetic energy encodes the four indices.
    row, start, clock = np.indices((len(x),8,3))
    for i,step in reversed(list(enumerate(d.STEPS))):
        grids = np.broadcast_to(y[:,None,None,:], (*row.shape,7)).copy()
        grids[...,0] = (i+row+start+clock)%6
        energy = (1000*i + 100*row + 10*start + clock).astype(np.float32)
        report["checkpoints"][i] = contrast.summarize(contrast.exact_flags(grids,y))
        bank = dict(grids=grids,energy=energy)
        if edit is not None and i == 2:
            edit(bank)
        path = directory/f"bank_{step}.npz"
        np.savez_compressed(path,**bank)
        banks[str(step)] = dict(sha=_sha(path))
    report["banks"] = banks
    report["sealed"] = _write(directory/"sealed.json",dict(frozen=digest,banks=banks))
    monkeypatch.setattr(d,"AGGREGATE_SHA",_write(root/"aggregate.json",audit))
    return root, train, seed


def test_numeric_step_and_start_clock_order(tmp_path,monkeypatch):
    x, y, grids, energy = d.load_training(*_fixture(tmp_path,monkeypatch))
    assert x.dtype == y.dtype == grids.dtype == np.uint8 and energy.dtype == np.float32
    assert x.shape == y.shape == (5,7)
    assert grids.shape == (10,5,8,3,7) and energy.shape == grids.shape[:-1]
    np.testing.assert_array_equal(x,np.arange(35).reshape(5,7)%4+1)
    np.testing.assert_array_equal(y[:,1],5)
    i,row,start,clock = np.indices(energy.shape)
    np.testing.assert_array_equal(energy,1000*i+100*row+10*start+clock)
    np.testing.assert_array_equal(grids[...,0],(i+row+start+clock)%6)
    assert grids[[9,1],[0,2]].shape == (2,8,3,7)
    with pytest.raises(ValueError,match="seed"):
        d.load_training(tmp_path,tmp_path,99)


@pytest.mark.parametrize("name",["aggregate.json", "sources.json", "9774300-53/sealed.json",
    "9774300-53/frozen.json", "9774300-53/bank_35000.npz",
    "arrays/train/all__inputs.npy", "arrays/train/all__labels.npy"])
def test_modified_bytes_rejected_before_use(tmp_path,monkeypatch,name):
    args = _fixture(tmp_path,monkeypatch)
    (tmp_path/name).write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        d.load_training(*args)


@pytest.mark.parametrize("edit",[
    lambda bank: bank.update(energy=bank["energy"].transpose(0,2,1)),
    lambda bank: bank.update(energy=bank["energy"].astype(np.float64)),
    lambda bank: bank["energy"].fill(np.nan),
    lambda bank: bank["grids"].fill(6),
    lambda bank: bank["grids"].fill(0),
    lambda bank: bank.update(extra=np.zeros(1)),
])
def test_bad_proposals_even_with_matching_digest(tmp_path,monkeypatch,edit):
    args = _fixture(tmp_path,monkeypatch,edit)
    with pytest.raises(ValueError,match="proposals|bank fields|training matches"):
        d.load_training(*args)
