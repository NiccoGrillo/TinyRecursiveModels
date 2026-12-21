"""Small score-only replay fixtures. No puzzle data or model calls."""
import json

import numpy as np
import pytest

from experiments.native_comparison import report as r


def record(n=32):
    # At clocks 42, 84 and 168 the best energies occur in rows 1, 10 and 17.
    # Row 1 and 10 are copies. Row 10 replaces row 1 in the full reader only.
    first = np.tile(np.arange(24, dtype=np.int16), (n, 1))
    first[:, 10] = 1
    energy = np.full((n, 24), 8., np.float32)
    energy[:, [1, 10, 17, 18]] = [3., 1., 2., 2.]
    end = np.zeros((n, 4, 24), np.float32)
    end[:, :, [1, 10, 20]] = [100., 2., 4.]
    early = end[:, :, :8].copy()
    out = dict(e=energy, first=first, full_score=end, early_score=early,
               native=np.tile(np.array([0, 8, 16, 1, 10, 17, 10], np.uint8), (n, 1)),
               choice=np.tile(np.array([1, 20], np.uint8)[None, :, None], (n, 1, 4)))
    hits = np.zeros_like(energy, bool)
    hits[:, 20] = True
    hits[:n//2, 1] = hits[:n//2, 10] = True
    for key in r.METRICS:
        out[key] = hits.copy()
    return out


def old(a):
    rows = len(a["first"])
    f = np.zeros((rows, 4, 20), np.float32)
    f[:, :, 0] = 100.
    f[:, :, [2, 3]] = 3.
    result = dict(choice=a["choice"].copy(), features=f)
    for k in r.METRICS:
        h = np.zeros((rows, 6, 4), bool)
        h[:rows//2, 0] = True
        h[:, 1:4] = True
        h[-1, 2, 0] = False
        result[k] = h
    return result


def test_independent_selection_and_duplicate_handling():
    a = record()
    r.validate(a, 32)
    r.parity(a, old(a))
    assert np.array_equal(r.winners(a["e"]), a["native"])
    # Terminal and archive differ. Later duplicates with higher score should
    # not defeat the earliest occurrence if energies tie.
    a["e"][:, 1] = 1.
    a["choice"][:, 1] = 1
    a["native"][:, -1] = 1
    r.validate(a, 32)
    a["native"][0, -2] = 18
    with pytest.raises(ValueError, match="native"):
        r.validate(a, 32)


@pytest.mark.parametrize("key", ("first", "strict", "shortest", "exact", "choice",
                                 "e", "early_score", "full_score", "native"))
def test_replay_corruption(key):
    a = record()
    if key in ("strict", "shortest", "exact"):
        a[key][0, 10] = False
    elif key in ("e", "early_score", "full_score"):
        a[key].flat[0] = np.nan
    else:
        a[key].flat[0] += 1
    with pytest.raises(ValueError):
        r.validate(a, 32)


def test_historical_parity_rejects_mismatches():
    a = record()
    for key in ("strict", "shortest", "exact", "choice", "features"):
        prior = old(a)
        prior[key].flat[0] = 0
        with pytest.raises(ValueError):
            r.parity(a, prior)


def test_no_replication_for_energy_and_bridge():
    a = record(64)
    frozen = {s: old(a) for s in r.SEEDS}
    d = {f: {s: a for s in r.SEEDS} for f in r.FAMILIES}
    m = r.compare(d, frozen, "strict")
    c = m["continued"]
    assert c["rates"]["full"]["decisions"] == 2*64*4
    assert c["rates"]["archive"]["decisions"] == 2*64
    assert c["contrasts"]["archive-terminal"]["gains"] == 64
    assert c["contrasts"]["archive-terminal"]["decisions"] == 128
    assert c["contrasts"]["full-archive"]["gains"] == 256
    assert c["source_of_gains"]["archive"]["no_correct_terminal"] == 0
    assert c["misses"]["terminal"]["missed_available"] == 128
    assert c["misses"]["full"]["missed_available"] == 0
    assert m["bridge_pp"] == {"solver": 0., "archive": 50., "reader": 50., "allocation": -100/256}
    assert m["historical_minus_replay"]["gain-continued_full"]["losses"] == 2
    assert r.clocks(d)["released"]["archive_energy"] == [[0, 64, 0]]*2
    json.dumps(m, allow_nan=False)


def test_bootstrap_retains_complete_native_batches():
    x = np.zeros((2, 512, 4), bool)
    x[:, :128] = True
    y = np.zeros((2, 512, 1), bool)
    ans = r.contrast(x, y)
    draws = np.random.default_rng(27611).multinomial(32, [.75, .25], 20000)
    assert ans["low_pp"] == np.quantile(draws[:, 1]*100/32, .025)
    assert ans["high_pp"] == np.quantile(draws[:, 1]*100/32, .975)
    assert ans["gains"] == 128*8 and ans["layouts_gained"] == 128
    assert ans["reader_pp"] == [25.]*4
    assert r.contrast(y, y)["low_pp"] is None
    with pytest.raises(ValueError):
        r.contrast(x, y[:, :-1])


def times():
    return {k: dict(seconds=[2. if k == "archive" else 1.]*r.REPS,
                    extra_bytes=[1024]*r.REPS) for k in r.TIMED}


def test_clock_intervals():
    stats = times()
    result = r.timing(stats)
    assert result["speedup"]["full_vs_archive"] == dict(speedup=2., low=2., high=2.)
    stats["full"]["seconds"][5] = 0.
    with pytest.raises(ValueError):
        r.timing(stats)


def test_historical_receipts():
    arrays, receipts = r.reference()
    assert sum(a["strict"][:, 2].sum() for a in arrays.values()) == 64631
    assert tuple(receipts[s]["root"] for s in r.SEEDS) == (15100017, 15100053)


def test_fixed_ledger(tmp_path):
    (tmp_path/"jobs.txt").write_text("111 n1 240 native\n112 n2 240 native\n")
    path = tmp_path/"allocation.psv"
    path.write_text("JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES\n"
                    "111|ph-native|FAILED|1:0|10|240|gres/gpu=1\n"
                    "112|ph-native|COMPLETED|0:0|20|240|gres/gpu=1\n")
    out = r.ledger(tmp_path)
    assert out["total_gpu_seconds"] == 30 and out["job"] == "112"
    path.write_text(path.read_text().replace("FAILED|1:0", "COMPLETED|0:0"))
    with pytest.raises(ValueError):
        r.ledger(tmp_path)


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def synthetic_confidence(a):
    """Use deterministic synthetic decoder outputs. No model or checkpoint."""
    import torch
    from experiments.native_comparison.confidence import summarize
    ids = torch.from_numpy(a["first"]).long()
    grids = torch.stack((ids//6, ids%6, ids%3, ids*0), -1).byte()
    x = torch.tensor([2, 2, 1, 2]).expand(len(ids), -1)
    logits = torch.nn.functional.one_hot(grids.long(), 6).float()
    logits *= (1.+torch.arange(24).reshape(1, 24, 1, 1))
    records = summarize(x, grids, logits)
    return {k: v.numpy() for k, v in records.items()}


def synthetic_replay(folder, monkeypatch):
    # CPU-only fixture. All panel arrays are synthetic.
    monkeypatch.setattr(r, "N", 32)
    check = r.validate
    monkeypatch.setattr(r, "validate", lambda a: check(a, 32))
    job = "120"
    (folder/"jobs.txt").write_text(job+" native2 240 native\n")
    (folder/"allocation.psv").write_text(
        "JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES\n"
        "120|ph-native|COMPLETED|0:0|1000|240|gres/gpu=1\n")
    top = folder/"jobs"/job
    seals, supplements, history, receipts = {}, {}, {}, {}
    expected = {"fixture.py": "4"*64}
    monkeypatch.setattr(r, "source_digests", lambda: expected)
    _, original_receipts = r.reference()
    for seed in r.SEEDS:
        history[seed] = old(record())
        receipts[seed] = original_receipts[seed]
        for released in (True, False):
            key = f"released{seed}" if released else str(seed)
            solver = "released" if released else seed
            path = top/key
            path.mkdir(parents=True)
            data = record()
            np.savez(path/"selections.npz", **{k: data[k] for k in r.SEALED})
            np.savez(path/"groups.npz", **data)
            audit = dict(seed=r.value.ROOTS[seed]+100000, native=True, terminal=True,
                         standalone=r.TIMED, full_choices=4, observer=True, stablemax=True)
            obj = dict(job=job, seed=solver, root=r.value.ROOTS[seed], readers=r.READER_SEEDS,
                       n=32, batch=16, table=r.TEST, fit=r.FIT, fit_sha=r.RECEIPT,
                       ema=receipts[seed]["ema"], solver_sha=r.SOLVERS[solver][1], scorer=r.SCORER,
                       code=expected, timing=times(), audit=audit, seconds=100, peak_bytes=20,
                       methods=r.READERS, native=r.NATIVE, clocks=r.CLOCKS,
                       selections_sha=r.sha(path/"selections.npz"), grids_sha="2"*64)
            write_json(path/"environment.json", dict(gpu="Synthetic GH200", seed=451687))
            write_json(path/"audit.json", audit)
            write_json(path/"timing.json", times())
            write_json(path/"sealed.json", obj)
            seals[key] = r.sha(path/"sealed.json")
            np.savez(path/"confidence.npz", **synthetic_confidence(data))
            extra = {k: obj[k] for k in ("job", "seed", "root", "clocks", "table", "grids_sha",
                                         "selections_sha", "code", "n", "batch")}
            extra.update(controls=list(r.CONTROLS), confidence_sha=r.sha(path/"confidence.npz"))
            write_json(path/"confidence.json", extra)
            supplements[key] = r.sha(path/"confidence.json")
            proof = None
            if not released:
                proof = dict(job=r.PREVIOUS, receipt_sha=r.REFERENCE_SHA[seed], checked=32*2*4,
                             matched=True, selected_sha="3"*64, choice_sha=r.raw_sha(data["choice"]))
                proof.update({k: receipts[seed][k] for k in ("groups_sha", "grids_sha", "selections_sha")})
            write_json(path/"score.json", dict(**obj, parity=proof, groups_sha=r.sha(path/"groups.npz")))
    write_json(top/"seals.json", seals)
    write_json(top/"confidence_seals.json", supplements)
    monkeypatch.setattr(r, "reference", lambda: (history, receipts))
    return top


def test_preseal_and_prior_clip(tmp_path, monkeypatch):
    top = synthetic_replay(tmp_path, monkeypatch)
    report = r.report(tmp_path)
    json.dumps(report, allow_nan=False)
    assert report["metrics"]["strict"]["continued"]["rates"]["archive"]["pct"] == 50.
    file = top/"53/score.json"
    rec = r.read(file)
    rec["parity"]["choice_sha"] = "0"*64
    write_json(file, rec)
    with pytest.raises(ValueError, match="parity"):
        r.report(tmp_path)
    write_json(top/"seals.json", {})
    with pytest.raises(ValueError, match="seal mismatch"):
        r.report(tmp_path)


def test_confidence_has_matched_windows_and_cannot_change_primary():
    a = record()
    d = synthetic_confidence(a)
    before = {k: v.copy() for k, v in a.items()}
    r.validate_confidence(d, a)
    panels = {f: {s: a for s in r.SEEDS} for f in r.FAMILIES}
    records = {f: {s: d for s in r.SEEDS} for f in r.FAMILIES}
    old_metrics = r.compare(panels, {s: old(a) for s in r.SEEDS}, "strict")
    supplement = r.confidence_summary(panels, records)
    for window in r.WINDOWS:
        sl = r.POOLS[window]
        selected = r.confidence_indices(a, d, window)
        assert all(((sl.start <= v) & (v < sl.stop)).all() for v in selected.values())
    assert all(np.array_equal(before[k], v) for k, v in a.items())
    strict = supplement["released"]["terminal"]["strict"]
    assert strict["mixed_panels"] == 64
    assert strict["mixed_rates"]["reader"]["decisions"] == 256
    assert strict["mixed_rates"]["mean"]["decisions"] == 64
    assert strict["rates"]["reader"]["successes"] == 256
    assert strict["reader_minus"]["energy"]["gains"] == 256
    assert strict["missed_available"]["energy"] == 64
    for f in r.FAMILIES:
        assert old_metrics[f]["contrasts"]["full-archive"] == (
            supplement[f]["archive"]["strict"]["reader_minus"]["energy"])
        assert old_metrics[f]["contrasts"]["short-energy42"] == (
            supplement[f]["early"]["strict"]["reader_minus"]["energy"])
    json.dumps(supplement, allow_nan=False)


def test_ties_by_mean_then_earliest():
    scores = np.ones((3, 7, 8))
    scores[0, 0, 3] = 3.
    scores[0, 0, 6] = 3.
    scores[0, 3, 2] = 10.
    scores[1, 0, 5] = 8.
    picked = r.decoder_pick(scores)
    assert (picked[2] == 0).all() and (picked[1] == 5).all()
    assert picked[0, 3] == 2 and picked[0, 5] == 3
    a = record()
    z = synthetic_confidence(a)
    ties = r.confidence_ties(a, z, "terminal")
    assert ties["different_grids_tied"][4] == 32
    assert ties["mean_tiebreak_changed_grid"][4] == 32


def test_recompute_local_representatives_for_terminal_reader():
    a = record()
    # Slot 20 has an identical earlier copy at 1 with lower energy.
    # Restricting the full-panel mask would remove 20 from the terminal pool.
    a["first"][:, 20] = 1
    a["first"][:, 21] = 1
    a["e"][:, 21] = 10.
    a["full_score"][:, :, 21] = 7.
    d = synthetic_confidence(a)
    r.validate_confidence(d, a)
    idx = r.confidence_indices(a, d, "terminal")["reader"]
    assert (idx == 20).all()


@pytest.mark.parametrize("kind", ("choice", "mode", "range", "nan", "medoid", "pool", "entropy"))
def test_malformed_confidence_is_rejected(kind):
    a = record()
    z = synthetic_confidence(a)
    if kind == "choice":
        z["choice"][0, 2, 6] = 1
    elif kind == "mode":
        z["pooled"][0, 4, 1] = 1
    elif kind == "range":
        z["ranks"][0, 2, 0] = z["pooled"][0, 2, 0] = 1.1
    elif kind == "nan":
        z["pooled"][0, 6, 8] = np.nan
    elif kind == "medoid":
        z["pooled"][0, 5, 0] -= 1.
    elif kind == "pool":
        z["ranks"][0, 0, 0] -= .01
    elif kind == "entropy":
        z["ranks"][0, 3, 0] = z["pooled"][0, 3, 0] = 0.
    with pytest.raises(ValueError):
        r.validate_confidence(z, a)


def test_confidence_seal_and_linked_primary(tmp_path, monkeypatch):
    top = synthetic_replay(tmp_path, monkeypatch)
    path = top/"17"/"confidence.json"
    receipt = r.read(path)
    receipt["grids_sha"] = "9"*64
    write_json(path, receipt)
    with pytest.raises(ValueError, match="confidence seal"):
        r.report(tmp_path)
    seals = r.read(top/"confidence_seals.json")
    seals["17"] = r.sha(path)
    write_json(top/"confidence_seals.json", seals)
    with pytest.raises(ValueError, match="confidence provenance"):
        r.report(tmp_path)


def test_staged_code_and_protocol_are_pinned(monkeypatch):
    source = r.source_digests()
    assert {"CONFIDENCE.md", "confidence.py", "README.md", "native.py"} <= set(source)
    monkeypatch.setattr(r, "NATIVE2_SHA", "0"*64)
    with pytest.raises(ValueError, match="manifest changed"):
        r.source_digests()
