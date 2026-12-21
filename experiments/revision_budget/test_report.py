"""CPU-only tests with artificial flags, ranking records and accounting."""
import json

import numpy as np
import pytest

from . import report as r


def record(seed=17):
    n = r.N
    shape = n, len(r.METHODS), 12
    work = n, len(r.DRAFTS), 4
    panel = dict(layout=np.arange(n, dtype=np.int32),
                 draw=131000000+1000000*seed+100*(np.arange(n, dtype=np.int64)//r.BATCH),
                 order=np.tile(np.arange(4, dtype=np.uint8), (n, 1)),
                 first=np.tile(np.arange(12, dtype=np.int16), (*shape[:2], 1)),
                 edits=np.ones(work, np.int16), borrowed=np.zeros(work, np.int16),
                 absent=np.zeros(work, np.int16), scores=np.zeros(shape, np.float32),
                 choice=np.zeros(shape[:2], np.uint8))
    for label in r.LABELS:
        panel[label] = np.zeros(shape, bool)
    for k in range(8, 12):
        panel["first"][:, r.INDEX["width"+str(k)], k:] = 0
    panel["scores"][:, :, 0] = 2.
    return panel


def hit(p, row, name, slot, returned=True):
    j = r.INDEX[name]
    for label in r.LABELS:
        p[label][row, j] = p["first"][row, j] == slot
    if returned:
        p["scores"][row, j, slot] = 4.
        p["choice"][row, j] = slot


def sample(seed):
    p = record(seed)
    j = r.INDEX["paired_16000"]
    hit(p, 0, "paired_16000", 8)
    p["edits"][0, j, 0] = 2
    p["absent"][0, j, 0] = 1
    hit(p, 1, "private_16000", 9, returned=False)
    hit(p, 2, "width12", 11)
    for name in r.METHODS:
        hit(p, 3, name, 0)
        hit(p, 4, name, 1, returned=False)
    p["scores"][3, j, 8] = 8.
    p["choice"][3, j] = 8
    hit(p, 4, "private_16000", 1)
    # A high-scoring duplicate of the first grid cannot win.
    p["first"][5, j, 8] = 0
    p["edits"][5, j, 0] = 0
    p["scores"][5, j, 8] = 9.
    return p


def test_correct_cohort_and_declared_order():
    assert r.cohort(r.EVIDENCE)["sha256"] == r.TEST
    assert r.DRAFTS == ("paired_8000", "private_8000", "paired_16000", "private_16000")


@pytest.mark.parametrize("key", ("draw", "layout", "order", "edits", "absent", "borrowed",
                                 "scores", "choice", "first", "strict", "shortest", "exact", "nested"))
def test_invalid_records(monkeypatch, key):
    monkeypatch.setattr(r, "N", 32)
    p = sample(17)
    j = r.INDEX["paired_16000"]
    if key in ("draw", "layout"):
        p[key][17] -= 1
    elif key == "order":
        p[key][0, 0] = 2
    elif key in ("edits", "absent", "borrowed"):
        p[key][5, j, 0] = 1
    elif key == "scores":
        p[key][0, r.INDEX["width8"], 10] = .01
    elif key == "choice":
        p[key][5, j] = 8
    elif key == "first":
        p[key][0, j, 0] = 1
    elif key == "nested":
        hit(p, 2, "width9", 8)
    elif key == "strict":
        p[key][0, j, 8] = False
    elif key == "shortest":
        p[key][0, 0, 0] = True
    else:
        p[key][3, r.INDEX["width8"], 10] = False
    with pytest.raises(ValueError):
        r.validate(p, 17)


def changes(delta):
    return {f"{arm}_{steps}": delta[i] == sign for i, arm in enumerate(r.ARMS)
            for steps, sign in ((8000, -1), (16000, 1))}


def test_paired_layout_bootstrap_and_margins():
    delta = np.zeros((2, 2, 256), dtype=int)
    delta[:, :, :16] = 1
    row = r.budget_change(changes(delta))
    x = delta[0] == 1
    two = r.compare(x, ~np.ones_like(x))
    # Repeating both differences for a second arm must not tighten the interval.
    assert row["low_pp"] == two["low_pp"] and row["high_pp"] == two["high_pp"]
    assert row["gains"] == 64 and row["eligible_layouts"] == 256 and row["change_pp"] == 6.25
    assert row["layouts_by_signed_sum"] == [0, 0, 0, 0, 240, 0, 0, 0, 16]
    assert r.passes(row)
    assert not r.passes({**row, "high_pp": row["low_pp"]})
    for axis, key in ((0, "by_arm_pp"), (1, "by_seed_pp")):
        d = np.swapaxes(delta.copy(), 0, axis)
        d[0] = 0
        row = r.budget_change(changes(np.swapaxes(d, 0, axis)))
        assert row[key][0] == 0 and row["low_pp"] > 0 and not r.passes(row)
    delta[0, 0, :16] = 0
    delta[0, 0, 16] = -1
    row = r.budget_change(changes(delta))
    assert row["by_arm_seed_pp"][0][0] < 0 and r.passes(row)
    assert not r.passes(r.budget_change(changes(np.ones_like(delta))))
    assert not r.passes(r.budget_change(changes(np.zeros_like(delta))))
    empty = r.budget_change(changes(delta), np.zeros_like(x))
    assert empty["n"] == 0 and empty["change_pp"] is None and empty["low_pp"] is None


def test_rescues_losses_and_reader_misses(monkeypatch):
    monkeypatch.setattr(r, "N", 16)
    out = r.analyze([r.validate(sample(s), s) for s in r.SEEDS])
    json.dumps(out, allow_nan=False)
    q = out["metrics"]["strict"]
    assert out["primary"]["n"] == 64 and out["primary"]["gains"] == 4
    assert out["primary"]["losses"] == 2 and out["primary"]["change_pp"] == 3.125
    assert q["budget"]["available"]["change_pp"] == 6.25
    assert q["budget"]["overlooked"]["change_pp"] == 3.125
    assert q["failed"]["empty_eight"]["panels"]["total"] == 28
    assert q["failed"]["reader_miss"]["panels"]["total"] == 2
    assert q["selected"]["paired_16000-private_16000"]["change_pp"] == -6.25
    assert q["peer_change"]["selected"]["change_pp"] == -6.25
    assert q["peer_change"]["selected"]["by_seed_pp"] == [-6.25, -6.25]
    assert q["peer_change"]["selected"]["n"] == 32
    m = q["mechanics"]["paired_16000"]
    assert m["displaced_by_new_slot"]["total"] == 2
    assert m["rescued_on_empty"] == dict(total=2, by_seed=[1, 1], distinct_layouts=1)
    assert m["on_empty"]["multisite_outside_first_four"]["selected"]["total"] == 2
    assert q["mechanics"]["private_16000"]["overlooked_additions"]["total"] == 2
    assert q["mechanics"]["private_16000"]["repaired_reader_miss"]["total"] == 2
    assert q["mechanics"]["width12"]["added"]["total"] == 2


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def synthetic_receipts(root, monkeypatch):
    monkeypatch.setattr(r, "N", 16)
    source = dict(rows=16, seed=8058631, excludes=267288, sha256=r.TEST)
    old = [16384, "0e501df21bbd5ca3113343dafd101ce1041cf26bd775f5bfff8fb8851f900246"]
    write(root/"fresh.json", dict(test=source, previous={"replication/revise.csv": old}))
    monkeypatch.setattr(r, "FRESH", r.sha(root/"fresh.json"))
    code = {"fresh.json": r.FRESH, "report.py": r.sha(r.HERE/"report.py")}
    monkeypatch.setattr(r, "deployment_code", lambda: code)
    fitted = dict(complete=True, originals={}, fits={}, accounting=dict(elapsed_gpu_seconds=3000))
    monkeypatch.setattr(r, "training", lambda root: fitted)
    lines = ["999 budgeteval999 150 evaluate 17 117"]
    acct = ["JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES",
            "999|e|FAILED|1:0|80|150|gres/gpu=1"]
    for s in r.SEEDS:
        jid, long = str(s+200), str(s+100)
        lines.append(f"{jid} budgeteval999 150 evaluate {s} {long}")
        acct.append(f"{jid}|e|COMPLETED|0:0|900|150|gres/gpu=1")
        folder = root/"eval/jobs"/str(s)/jid
        folder.mkdir(parents=True)
        write(folder/"environment.json", dict(seed=s, gpu="Synthetic GH200"))
        data = sample(s)
        np.savez(folder/"decisions.npz", **{k: data[k] for k in r.SEALED})
        np.savez(folder/"groups.npz", **{k: data[k] for k in r.GROUPS})
        seals = dict(private_sha="d"*64, choice_sha=r.sha(folder/"decisions.npz"))
        write(folder/"sealed.json", seals)
        fits = {}
        for i, arm in enumerate(r.ARMS):
            original = dict(job=str(s+10*i), config="a"*64, done="b"*64,
                            checkpoint=f"{s+i:064x}", schedule="1"*64)
            new = dict(job=long, config="c"*64, done="e"*64, checkpoint=f"{s+i+100:064x}",
                       schedule="2"*64, prefix=original["schedule"])
            fitted["originals"].setdefault(str(s), {})[arm] = original
            fitted["fits"].setdefault(str(s), {})[arm] = new
            fits[arm+"_8000"] = dict(**original, prefix=original["schedule"])
            fits[arm+"_16000"] = new
        write(folder/"evaluation.json", dict(**seals, source=source, n=16, batch=16,
              methods=r.METHODS, groups_sha=r.sha(folder/"groups.npz"), seed=s, code=code,
              parity=["development", "test_first"], peak_bytes=10, seconds=830, fits=fits))
    (root/"eval/jobs.txt").write_text("\n".join(lines)+"\n")
    (root/"eval/allocation.psv").write_text("\n".join(acct)+"\n")
    return folder


def test_full_synthetic_receipts(tmp_path, monkeypatch):
    folder = synthetic_receipts(tmp_path, monkeypatch)
    out = r.report(tmp_path)
    json.dumps(out, allow_nan=False)
    assert out["new_gpu_seconds"] == 4880 and len(out["evaluation_accounting"]["failed"]) == 1
    assert out["primary"]["change_pp"] == 3.125
    (folder/"groups.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="sealed"):
        r.report(tmp_path)


@pytest.mark.parametrize("error", ("fit", "pending", "population", "protocol", "parity", "seal"))
def test_invalid_receipts_rejected_before_scoring(tmp_path, monkeypatch, error):
    folder = synthetic_receipts(tmp_path, monkeypatch)
    obj = r.read(folder/"evaluation.json")
    if error == "fit":
        obj["fits"]["private_16000"]["prefix"] = "0"*64
    elif error == "pending":
        file = tmp_path/"eval/allocation.psv"
        file.write_text(file.read_text().replace("COMPLETED", "RUNNING"))
    elif error == "population":
        write(tmp_path/"fresh.json", {})
    elif error == "protocol":
        obj["code"]["report.py"] = "0"*64
    elif error == "parity":
        obj["parity"] = []
    else:
        write(folder/"sealed.json", {})
    write(folder/"evaluation.json", obj)
    monkeypatch.setattr(r, "checked_arrays", lambda *args: pytest.fail("opened scoring archive"))
    with pytest.raises(ValueError):
        r.report(tmp_path)
