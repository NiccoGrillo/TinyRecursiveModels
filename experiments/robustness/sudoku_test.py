"""CPU checks for timing fairness, negative controls and held-back targets."""
import numpy as np
import pytest
import torch

from experiments.branch_controls import policies as p
from experiments.decision_stability.model import load_model, smoke_config
from experiments.robustness import sudoku as s


def test_strata_and_shard_invariance():
    ratings = np.repeat(np.arange(20), 11)
    idx, strata = s.stratified(ratings, size=48)
    fixed, labels = s.stratified(ratings, size=48)
    np.testing.assert_array_equal(idx, fixed)
    np.testing.assert_array_equal(strata, labels)
    assert len(set(idx)) == 48
    assert np.bincount(strata).tolist() == [12]*4
    np.testing.assert_array_equal(strata, idx//55)
    for n in (32768, 16384, 6149):
        for k in (1, 2, 3, 5):
            slices = [s.bounds(n, i, k) for i in range(k)]
            assert [i for a, b in slices for i in range(a, b)] == list(range(n))
            assert [i for a, b in slices for i in range(a, b, 64)] == list(range(0, n, 64))
    with pytest.raises(ValueError):
        s.bounds(64, 0, 2)
    with pytest.raises(ValueError):
        s.stratified(np.append(ratings, np.nan), size=48)


def test_fresh_inputs_do_not_need_targets(tmp_path):
    path = tmp_path/"fresh.npz"
    x = np.zeros((3, 81), np.int64)
    x[:, 1] = 9
    np.savez(path, x=x)
    boards, ids, strata = s.sample_inputs(path, "fresh")
    np.testing.assert_array_equal(boards, x+1)
    assert ids.tolist() == [0, 1, 2] and strata.tolist() == [0]*3
    np.savez(path, x=x, y=x)
    np.testing.assert_array_equal(boards, s.sample_inputs(path, "fresh")[0])
    with pytest.raises(ValueError):
        s.targets(path, "fresh", ids, len(x))
    y = np.arange(1, 4)[:, None]*np.ones_like(x)
    np.savez(path, x=x, y=y)
    np.testing.assert_array_equal(s.targets(path, "fresh", ids[::-1], len(x)), y[::-1]+1)
    for bad in (x[:, :80], x.astype(float), x+1, x*2):
        with pytest.raises(ValueError):
            s.raw_tokens(bad)


def test_whole_board_availability_differs_from_selected():
    y = np.full((2,81), 3, dtype=np.uint8)
    selected, banks = {}, {}
    for name in s.ARMS:
        grid = y.copy()
        grid[0, 1] = 4
        selected[name] = grid
        banks[name] = np.repeat(grid[:, None], s.info(name)["candidates"], 1)
        if name != "serial":
            banks[name][0, 1] = y[0]
    exact, available = s.flags(selected, banks, y)
    assert exact.shape == available.shape == (2, 16)
    assert np.array_equal(exact[:, 0], available[:, 0])
    assert available[:, 1:].all() and exact[1].all() and not exact[0].any()
    selected["uncertainty"][0, 2] = 7
    with pytest.raises(ValueError, match="outside bank"):
        s.flags(selected, banks, y)


@torch.no_grad()
def test_all_arms_against_frozen_controls_and_dependency_counts(tmp_path):
    from experiments.robustness import sudoku_merge as m

    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = load_model(dict(smoke_config(), H_cycles=3, L_cycles=6, L_layers=2,
                            halt_max_steps=16))
    x = torch.ones(2, 81, dtype=torch.uint8)
    x[:, 2] = 8
    s.official.parity(model, x)
    banks, picks = {}, {}
    for name, (group, draw) in s.ARMS.items():
        trace = []
        handle = model.inner.L_level.register_forward_hook(lambda *_: trace.append(1))
        selected, bank = s.solve(model, x, name, 5)
        handle.remove()
        row = s.info(name)
        assert selected.shape == x.shape
        assert bank.shape == (len(x), row["candidates"], 81)
        assert len(trace) == row["module_calls"] == 546
        assert 2*len(trace) == row["block_calls"] == 1092
        banks[name] = bank
        picks[name] = selected.numpy()
        if group not in ("noop", "hybrid_random"):
            ref = {"serial": "serial26", "random": "random0"}.get(group, group)
            seed = s.ROOT+500+10*(draw or 0)
            assert torch.equal(selected, p.solve(model, x, ref, seed))
    # No-op parents at 6, 10, 14 and two unmodified two-step continuations per parent.
    assert torch.equal(banks["noop"], banks["archive"][:, [5,7,7,9,11,11,13,15,15]])
    for draw in range(3):
        # Both hybrid methods use identical parent grids from step 9 of each view.
        for prefix in ("hybrid", "hybrid_random"):
            assert torch.equal(banks[prefix+str(draw)][:, [0, 3]],
                               banks["views"+str(draw)][:, [8, 21]])
    # Offline scoring independently validates original/transformed parent identities.
    path = tmp_path/"predictions.npz"
    arrays = {k: v.numpy() for k,v in banks.items()}
    y = picks["archive"]
    exact, available = s.flags(picks,arrays,y)
    labels = dict(indices=np.arange(2), strata=np.arange(2))
    np.savez(path, **labels, **picks, **{"bank_"+k: v for k,v in arrays.items()})
    part = dict(locked=s.sha(path))
    data = dict(labels, exact=exact, available=available)
    m.check_prediction(path, part, data, y)
    data["exact"][0,0] ^= True
    with pytest.raises(ValueError,match="replay disagrees"):
        m.check_prediction(path, part, data, y)


def mock_receipts(root):
    """Temporary synthetic shards exercise the verifier without GPU access."""
    import hashlib
    import json
    from experiments.robustness import sudoku_merge as m

    here = m.ROOT/"experiments/robustness"
    files = {f: m.ROOT/f for f in (*m.sudoku_stage.FILES, "experiments/robustness/sudoku.py")}
    files.update({f: here/f for f in ("PLAN.md", "evaluate.slurm", "queue.sh")})
    manifest = "".join(f"{s.sha(files[f])}  {f}\n" for f in sorted(files))
    ref = json.loads((m.ROOT/"experiments/official_eval/evidence/sudoku.json").read_text())
    cohort = json.loads((here/"evidence/cohort.json").read_text())
    idx = np.arange(16384)
    strata = np.repeat([0,1],8192)
    order = hashlib.sha256(np.stack((idx,strata)).astype("<i8").tobytes()).hexdigest()
    folders = []
    rng = np.random.default_rng(42)
    for i in range(3):
        folder = root/str(100+i)
        folder.mkdir()
        folders.append(folder)
        (folder/"code.txt").write_text(manifest)
        (folder/"actual.slurm").write_bytes((here/"evaluate.slurm").read_bytes())
        a,b = s.bounds(len(idx), i, 3)
        n = b-a
        warm = {k:[1.,1.,1.] for k in s.ARMS}
        metadata = {k:ref[k] for k in ("config","model","model_revision","files","batch")}
        metadata.update(size=len(idx),sample="fresh",test_sha256=cohort["files"]["stress"],
                        sampler=s.SAMPLER, order_sha256=order,code=s.sha(folder/"code.txt"),
                        seed=s.ROOT,methods=list(s.ARMS),parity=True,gpu="GH200 synthetic",
                        torch="test",numpy="test",job=folder.name,shard=i,shards=3,start=a,stop=b,n=n,
                        warmup_seconds=warm,projected_seconds=16*(n//64))
        s.save(folder/"frozen.json",metadata)
        hit = rng.random((n,len(s.ARMS))) < .6
        avail = np.ones_like(hit)
        avail[:,0] = hit[:,0]
        np.savez(folder/"flags.npz", indices=idx[a:b], strata=strata[a:b], names=list(s.ARMS),
                 exact=hit, available=avail)
        rows = []
        for j,k in enumerate(s.ARMS):
            count = int(hit[:,j].sum())
            rows.append(dict(s.info(k),n=n,count=count,available=int(avail[:,j].sum()),
                             exact=100*count/n,seconds=10+i,ms=1000*(10+i)/n,peak_bytes=0))
        frozen = s.sha(folder/"frozen.json")
        s.save(folder/"locked.json", dict(frozen=frozen,predictions="a"*64))
        s.save(folder/"done.json",dict(metadata, frozen=frozen,locked="a"*64,rows=rows,
                                       flags=s.sha(folder/"flags.npz"),elapsed=600))
        names = ("done.json","frozen.json","locked.json","flags.npz","code.txt","actual.slurm")
        (folder/"receipts.sha256").write_text("".join(f"{s.sha(folder/k)}  {k}\n" for k in names))
    return folders


def test_complete_partition_pooled_timings_and_tampering(tmp_path):
    from experiments.robustness import sudoku_merge as m

    dirs = mock_receipts(tmp_path)
    meta, exact, strata = m.load_runs(dirs[::-1])
    assert meta["jobs"] == ["100","101","102"]
    assert np.array_equal(strata, np.repeat([0,1],8192))
    assert np.array_equal(meta["available"]["serial"], exact["serial"])
    assert meta["groups"]["hybrid"]["ms"] == pytest.approx(33000/16384)
    assert meta["groups"]["hybrid"]["exact"] == pytest.approx(
        100*np.mean([exact[f"hybrid{i}"] for i in range(3)]))
    assert meta["groups"]["hybrid"]["scanned"] == 3*16384
    assert meta["warnings"] and not meta["replayed"]
    with pytest.raises(ValueError):
        m.load_runs(dirs[:2])
    with pytest.raises(ValueError):
        m.load_runs([dirs[0], dirs[0], dirs[2]])
    (dirs[1]/"flags.npz").write_bytes(b"bad")
    with pytest.raises(ValueError,match="changed seal"):
        m.load_runs(dirs)
