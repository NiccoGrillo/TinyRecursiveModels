"""Synthetic CPU-only replay of the secondary private comparison."""
from itertools import product
import json
import math

import numpy as np
import pytest

from . import private_comparison as p
from . import report as r
from . import test_report as fixture


@pytest.mark.parametrize("signed", [[-1, 1, 2, 2, 2], [2, -2, 1], [1, 1, 1, 1], [-2, -2, -2], [2, -2]])
def test_layout_signs_by_enumeration(signed):
    v = np.array(signed)
    col = np.arange(2)[:, None]
    row = p.change(col < v, col < -v)
    flips = np.array(list(product((-1, 1), repeat=len(v))))
    for key, delta in (("sign", np.sign(v)), ("sign_flip", v)):
        exact = (abs(flips @ delta) >= abs(delta.sum())).mean()
        assert row[key]["p"] == exact
        assert row[key]["log10_p"] == pytest.approx(math.log10(exact))


def test_opposite_differences_and_empty_denominator():
    x = np.eye(2, dtype=bool)
    row = p.change(x, ~x)
    assert row["opposite_fits"] == 2 and row["layouts_by_signed_sum"] == [0, 0, 2, 0, 0]
    assert row["sign"] is None and row["sign_flip"] is None
    masked = p.change(x, ~x, x)
    assert masked["n"] == 2 and masked["change_pp"] == 100
    assert masked["sign"]["p"] == .5
    empty = p.change(x, ~x, np.zeros_like(x))
    assert empty["n"] == 0 and empty["change_pp"] is None and empty["sign"] is None
    tiny = p.tail(1600, 0, 1600)
    assert tiny["p"] is None and tiny["log10_p"] == pytest.approx(-1599*math.log10(2))


def panels():
    d = fixture.record()
    j = r.INDEX["private"]
    for row in (0, 1, 2):
        fixture.set_hit(d, row, "private", 8)
    d["edits"][0, j, 0] = 2
    d["absent"][0, j, 0] = 1
    fixture.set_hit(d, 1, "site_paired", 8)
    fixture.set_hit(d, 1, "site_all_peers", 8)
    fixture.set_hit(d, 3, "site_private", 8)
    d["choice"][2, j] = 0
    d["scores"][2, j, 8] = 1.
    for name in r.METHODS:
        fixture.set_hit(d, 4, name, 0)
    d["choice"][4, j] = 9
    d["scores"][4, j, 9] = 8.
    fixture.set_hit(d, 5, "width12", 11)
    q = fixture.packed_sample(d)
    q["changed"][6, 0, 0] = q["answer_changed"][6, 0] = True
    for label in r.LABELS:
        q[label][6, 0] = q["first"][6, 0] == 0
    return r.validate(d, 16), r.validate_drift(q, d)


def test_packed_rescues_selection_and_costs():
    d, q = panels()
    result = p.analyze([d, d], [q, q], [fixture.clocks(), fixture.clocks()])
    table = result["metrics"]["strict"]["private_minus"]
    assert set(table) == set(r.WIDTH) | set(r.SITES) | set(p.PACKED)
    assert table["width8"]["selected"]["gains"] == 4 and table["width8"]["selected"]["losses"] == 2
    assert table["width8"]["selected"]["change_pp"] == 6.25
    assert table["width8"]["available"]["change_pp"] == 18.75
    assert table["width8"]["fewer_overlooked"]["change_pp"] == -12.5
    assert table["width9"]["selected"]["change_pp"] == 6.25
    assert table["packed_width9"]["selected"]["change_pp"] == 0.
    assert table["width12"]["selected"]["change_pp"] == 0.
    empty = result["metrics"]["strict"]["empty_eight"]
    assert empty["failed"] == dict(total=30, by_seed=[15, 15], distinct_layouts=15)
    assert empty["private_overlooked"]["total"] == 2
    overlap = empty["retained_site_union"]
    for key, n in {"both": 2, "private_only": 4, "site_only": 2, "neither": 22}.items():
        assert overlap[key]["total"] == n
    assert overlap["returned_by_private_without_retained_site_success"]["total"] == 2
    assert empty["multi_edit_returns_without_retained_site_success"]["total"] == 2
    assert empty["outside_first_four_returns"]["total"] == 2
    assert empty["private_minus_on_failed"]["width8"]["selected"]["change_pp"] == pytest.approx(400/30)
    cost = result["timing_by_seed"]["17"]["rivals"]
    assert cost["width9"]["proxy"] and cost["width9"]["implementation"] == "native"
    assert not cost["packed_width9"]["proxy"] and cost["packed_width9"]["implementation"] == "nested"
    assert cost["width9"]["private_speedup"]["mean"] == pytest.approx(.9)
    assert cost["packed_width9"]["private_speedup"]["mean"] == pytest.approx(.95)
    assert cost["width12"]["private_minus_ms"]["mean"] == pytest.approx(-12.5)
    assert cost["site_private"]["private_speedup"]["low"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        p.analyze([d], [q], [fixture.clocks()])


def test_complete_receipts_and_tamper_detection(tmp_path, monkeypatch):
    fixture.synthetic_training(tmp_path)
    fitted = r.training(tmp_path)
    d, q = panels()
    monkeypatch.setattr(r, "EVIDENCE", tmp_path)
    monkeypatch.setattr(r, "N", 16)
    validate = r.checked_arrays
    monkeypatch.setattr(r, "checked_arrays", lambda folder: validate(folder, 16))
    source = dict(sha256=r.TEST, rows=16, seed=8057631, excludes=250904)
    fixture.write_json(tmp_path/"fresh.json", dict(test=source))
    lines = []
    alloc = ["JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES"]
    for seed in r.SEEDS:
        jid = str(500+seed)
        folder = tmp_path/"eval/jobs"/str(seed)/jid
        folder.mkdir(parents=True)
        fits = {arm: {k: fitted["fits"][str(seed)][arm][k] for k in ("job", "checkpoint", "config", "schedule")}
                for arm in r.ARMS}
        lines.append(f"{jid} repair2 360 evaluate {seed} {fits['paired']['job']} {fits['private']['job']}")
        alloc.append(f"{jid}|a|COMPLETED|0:0|1000|360|gres/gpu=1")
        fixture.write_json(folder/"environment.json", dict(gpu="Synthetic GH200", seed=seed))
        np.savez(folder/"drift.npz", **q)
        np.savez(folder/"decisions.npz", **{k: d[k] for k in r.SEALED})
        np.savez(folder/"groups.npz", **{k: d[k] for k in d if k not in r.SEALED})
        keys = dict(choice_sha=r.sha(folder/"decisions.npz"), private_sha="b"*64)
        fixture.write_json(folder/"sealed.json", keys)
        fixture.write_json(folder/"timing.json", fixture.clocks())
        obj = dict(**fixture.clocks(), **keys, seed=seed, fits=fits, seconds=950,
                   code=r.evaluation_code(), source=source,
                   groups_sha=r.sha(folder/"groups.npz"), drift_sha=r.sha(folder/"drift.npz"),
                   batch=16, n=16, methods=r.METHODS)
        fixture.write_json(folder/"evaluation.json", obj)
    (tmp_path/"eval/allocation.psv").write_text("\n".join(alloc)+"\n")
    (tmp_path/"eval/jobs.txt").write_text("\n".join(lines)+"\n")
    out = p.report(tmp_path)
    assert out["layouts"] == 16 and out["private_fit_gpu_seconds"] == {"17": 900, "53": 900}
    assert "primary_pass" not in out
    json.dumps(out, allow_nan=False)
    (folder/"drift.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed packing diagnostics"):
        p.report(tmp_path)
