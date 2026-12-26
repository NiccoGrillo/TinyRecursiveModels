"""Local-only review checks. An invented complete ledger is never persisted."""
import json

import numpy as np
import pytest

from . import c11_review as audit

stats = audit.stats


def digest(i):
    return f"{i:064x}"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    actual = audit.EVIDENCE
    note = audit.read(actual / "c11.json")
    ev = tmp_path / "evidence"
    ev.mkdir()
    for name in ("c9_results.json", "c11score1.sha256", "c11fit1.sha256"):
        (ev/name).write_bytes((actual/name).read_bytes())
    monkeypatch.setattr(audit, "EVIDENCE", ev)
    jobs = {p["id"]: p for p in note["jobs"]}
    fits = []
    for i, key in enumerate(audit.JOBS):
        p = jobs[key]
        p.update(state="COMPLETED", verified=True, step=8000, exit="0:0", params=105888,
                 initial=digest(15), schedule=digest(16), weights=digest(20+i), ema=digest(30+i),
                 trace=digest(40+i), audit=digest(50+i), config=digest(60+i), receipts=digest(70+i))
        fields = ("arm", "initial", "schedule", "weights", "ema", "trace", "audit", "config", "params", "code")
        fits.append(dict({k:p[k] for k in fields}, source=p["receipts"], seconds=p["fit_seconds"],
                         steps=8000, job=key))
    score = jobs[audit.SCORE]
    score.update(state="COMPLETED", verified=True, exit="0:0")
    previous = audit.read(actual / "c9_results.json")["deployment"]
    files = {"code.txt": score["code"]}
    records = []
    for i, (seed, r) in enumerate(audit.DRAWS):
        files[f"bank-{seed}-{r}.npz"] = digest(90+i)
        timing = dict(seed=seed, repeat=r, batch=16, logical_depth=42, serial_depth=84,
                      per_policy_steps=336, live={n:dict(layouts=1000, ms_per_layout={"total": 42.})
                                                 for n in audit.LIVE},
                      swap=dict(layouts=1000, donor_repeat=(r+1)%3, protected_sha256=digest(100+i),
                                donor_rows_changed=2, field_rows_changed=1, grid_rows_changed=0,
                                swap_donors_sha256=digest(100+i+(1 if r<2 else -2))))
        records.append(dict(seed=seed, repeat=r, bank=digest(90+i), timing=timing))
    seal = dict(job=score["id"], code=score["code"], fit_code=fits[0]["code"], fits=fits,
                test=previous["test"], reader_job=previous["reader_job"], reader_source=previous["reader_source"],
                anchors=[a["original"] for a in previous["anchors"]],
                reader={str(a["seed"]): a["reader"] for a in previous["anchors"]},
                seeds=list(stats.SEEDS), steps=336, serial_depth=84, depth=42, records=records,
                policies=list(stats.NAMES), readers=list(stats.READERS))
    base = (len(stats.NAMES), 3, 3, 1000)
    flags = np.zeros((*base, 8, 3), bool)
    picks = np.zeros((*base, 4), np.uint8)
    np.savez_compressed(tmp_path / "outcomes.npz", flags=flags, picks=picks)
    fingerprint = audit.control_digest(flags[:3], picks[:3, ..., 0])
    (ev/"c9_matched.json").write_text(json.dumps(dict(controls_sha256=fingerprint)))
    (tmp_path/"sealed.json").write_text(json.dumps(seal))
    result = stats.report(flags, picks, stats.NAMES, stats.READERS)
    counts = {str(seed): {k:[[0]*3]*2 for k in ("original", "ensemble")} for seed in stats.SEEDS}
    result.update(replay=dict(matches=True, observed=counts, expected=counts),
                  deployment=seal, sealed=audit.sha(tmp_path/"sealed.json"),
                  outcomes=audit.sha(tmp_path/"outcomes.npz"))
    (tmp_path/"aggregate.json").write_text(json.dumps(result))
    for name in ("aggregate.json", "sealed.json", "outcomes.npz"):
        files[name] = score[name.split(".")[0]] = audit.sha(tmp_path/name)
    receipts = tmp_path / "receipts.sha256"
    receipts.write_text("".join(f"{h}  {n}\n" for n,h in files.items()))
    score["receipts"] = audit.sha(receipts)
    (tmp_path/"c11.json").write_text(json.dumps(note))
    return tmp_path


def test_hold_on_unconfirmed_snapshot(tmp_path, capsys):
    note = audit.read(audit.EVIDENCE / "c11.json")
    note["jobs"][0].update(state="UNKNOWN", verified=False)
    (tmp_path/"c11.json").write_text(json.dumps(note))
    with pytest.raises(SystemExit) as exc:
        audit.main([str(tmp_path)])
    assert exc.value.code == 2 and "HOLD" in capsys.readouterr().err


def test_negative_is_a_result(folder, capsys):
    audit.main([str(folder)])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "REPLAYED" and not out["system_passes"]
    assert out["policies"]["swap"]["ms_per_maze"] is None
    assert out["policies"]["peer_team"]["ms_per_maze"] == 42
    assert out["policies"]["solo"]["retrieval_pct"] is None
    assert out["sole_success"]["lost"] == 0
    assert out["swap"]["donor_rows_changed"] == 18


def test_incomplete_or_inconsistent_evidence(folder):
    note = audit.read(folder/"c11.json")
    parents, score = audit.ledger(note)
    files = audit.manifest(folder, score)
    seal = audit.read(folder/"sealed.json")
    for field in ("trace", "audit"):
        seal["fits"][0][field] = digest(900)
        with pytest.raises(ValueError, match="audit or trace"):
            audit.deployment(seal, files, parents)
        seal["fits"][0][field] = parents[0][field]
    files["bank-53-1.npz"] = digest(900)
    with pytest.raises(ValueError, match="bank"):
        audit.deployment(seal, files, parents)
    path = folder / "receipts.sha256"
    path.write_text("\n".join(l for l in path.read_text().splitlines() if "bank-53-1" not in l))
    with pytest.raises(ValueError, match="receipt changed"):
        audit.review(note, folder)
    score["receipts"] = audit.sha(path)
    with pytest.raises(ValueError, match="nine"):
        audit.manifest(folder, score)
    parents[1]["code"] = digest(900)
    with pytest.raises(ValueError, match="lineage"):
        audit.ledger(note)


def test_equal_aggregate_does_not_excuse_changed_individual_control(folder):
    with np.load(folder/"outcomes.npz", allow_pickle=False) as data:
        flags, picks = data["flags"], data["picks"]
    result = audit.read(folder/"aggregate.json")
    picks[0, 0, 0, 5, 0] = 4
    with pytest.raises(ValueError, match="local choices"):
        audit.replay(result, flags, picks)
    picks.fill(0)
    result["replay"]["matches"] = False
    with pytest.raises(ValueError, match="scorer flagged"):
        audit.replay(result, flags, picks)
    result["replay"]["matches"] = True
    result["system_passes"] = True
    with pytest.raises(ValueError, match="aggregate"):
        audit.replay(result, flags, picks)
