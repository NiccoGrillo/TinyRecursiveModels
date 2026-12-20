"""Small synthetic paired archives and Slurm receipts. No pretrained model."""
import json

import numpy as np
import pytest

from . import recovery_report as r


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False))


def archive(n=16, offset=0):
    """Integer IDs stand for whole grids. All other fields have production axes."""
    rng = np.random.default_rng(42+offset)
    m = len(r.METHODS)
    seq = len(r.SEQUENTIAL)
    ids = np.broadcast_to(np.arange(0, 16, 2), (n, m, 8)).copy()
    ids[:, :, 1] = ids[:, :, 0]
    ids[n//2:, :seq, 2] += 1
    ids[::2, -2:, 3] += 1
    ids[:n//4, 0, 4] += 1
    ids[:n//8, r.INDEX["private"], 4] += 1
    ids[::2, r.INDEX["fixed_4"], 5] += 1
    for j in (1, 2, 3):
        ids[:, r.INDEX[r.FIXED[j]], :4+j] = ids[:, r.INDEX["fixed_4"], :4+j]
    e = np.broadcast_to(np.arange(8), ids.shape).astype(np.float32)
    e[:, :, 0] = 2.
    e[:, :, 1] = 1.
    hit = (ids % 2).astype(bool)
    score = 4*hit.astype(np.float32)-e/20
    first = (ids[..., None] == ids[..., None, :]).argmax(-1).astype(np.int16)
    keep = np.ones_like(hit)
    keep[:, :, 0] = False
    pick = np.where(keep, score, -np.inf).argmax(-1).astype(np.uint8)
    action = np.full((n, m, 4), -1, dtype=np.int8)
    for name in (*r.ARMS, *r.REPLAYS, "parallel_private"):
        action[:, r.INDEX[name]] = (ids[:, r.INDEX[name], 4:] != ids[:, r.INDEX["fixed_0"], 4:])
    support = (action > 0).astype(np.uint8)*42
    edges = rng.uniform(size=(n, 4)).argsort(-1)
    return dict(energy=e, scores=score, winner=pick, keep=keep, first=first, layout=offset+np.arange(n),
                strict=hit, exact=hit.copy(), shortest=hit.copy(), action=action, support=support,
                rms=(support > 0).astype(np.float32)/32,
                edges=np.stack((edges, np.roll(edges, -1, 1)), axis=2).astype(np.uint8))


def seal(root, p):
    root.mkdir(exist_ok=True, parents=True)
    np.savez(root/"groups.npz", **p)
    np.savez(root/"decisions.npz", **{k: p[k] for k in r.DECISIONS})


def test_eligibility_and_primary_are_distinct(tmp_path):
    p = archive()
    seal(tmp_path, p)
    one = r.checked_arrays(tmp_path, 16)
    both = {k: np.stack((v, v)) for k, v in one.items()}
    result = r.evaluate(both)
    json.dumps(result, allow_nan=False)
    assert result["primary"]["change_pp"] == 12.5
    assert result["conditional"]["private"]["paired_minus_strict"]["change_pp"] == 25
    assert result["source_failures"] == [8, 8]
    assert result["conditional"]["paired"]["selected"] == 8
    assert result["mechanism"]["both_only"]["total_by_seed"] == [4, 4]
    assert result["mechanism"]["recipients"] == 64
    assert result["mechanism"]["interaction"]["change_pp"] == 12.5
    assert "paired_minus_strict" not in result["conditional"]["simultaneous"]
    assert result["against_width"]["fixed_0"]["selection_error_reduction_pp"] == 0
    assert result["parallel_private_minus_simultaneous"]["strict"]["change_pp"] == 0
    # Repeating the same layout under a second seed may not narrow the interval.
    x = both["strict"][:1]
    direct = r.compare(x[:, :, 0], x[:, :, 1])
    assert result["primary"]["low_pp"] == direct["low_pp"]


def test_pooled_ratio_when_only_one_fit_fails():
    x = np.eye(2, 8, dtype=bool)
    mask = np.zeros_like(x)
    empty = r.compare(x, ~x, mask)
    assert empty["change_pp"] is None and empty["by_seed_pp"] == [None, None]
    mask[0, :4] = True
    mask[1, 1] = True
    q = r.compare(x, ~x, mask)
    assert q["change_pp"] == -20 and q["by_seed_pp"] == [-50, 100]
    assert q["gains"] == 2 and q["losses"] == 3
    assert r.compare(x, x)["low_pp"] is None


@pytest.mark.parametrize("defect", ("winner", "protected", "label", "pointer", "support", "silent_edit",
                                    "layout", "fixed", "edges", "score", "archive"))
def test_suspect_ledger_fields_are_rejected(tmp_path, defect):
    p = archive()
    if defect == "winner":
        p["winner"][0, 1] = 0
    if defect == "protected":
        p["energy"][0, 3, 3] += .125
    if defect == "label":
        p["exact"][0, 1, 0] = True
    if defect == "pointer":
        p["first"][0, 2, 2] = 3
    if defect == "support":
        p["support"][0, 0, 0] = 73
    if defect == "silent_edit":
        p["support"][0, 0, 0] = 0
        p["action"][0, 0, 0] = 0
        p["rms"][0, 0, 0] = 0
    if defect == "layout":
        p["layout"] = p["layout"][::-1]
    if defect == "fixed":
        p["energy"][0, r.INDEX["fixed_2"], 6] += .5
    if defect == "edges":
        p["edges"][0, 1, 1] = p["edges"][0, 1, 0]
    if defect == "score":
        p["scores"][1, 0, 2] = np.nan
    seal(tmp_path, p)
    if defect == "archive":
        p["winner"][0, 1] = 0
        np.savez(tmp_path/"groups.npz", **p)
    with pytest.raises(ValueError):
        r.checked_arrays(tmp_path, 16)


def event(n=256, empty=128):
    solved = n-empty
    c = dict(layouts=n, source_empty=empty, source_available=solved, identity=4*n, action_a=0,
             action_b=0, active_wins=0, active_losses=0, different_fields=0, challengers_repaired=0,
             challengers_spoiled=0, oracle_additions=0, oracle_rescues=0,
             selected_if_all_a=solved, selected_if_all_b=solved)
    for prefix, total in (("", solved), ("failed_", 0)):
        for name in ("selected", "available", "base_selected", "base_available", "oracle_selected",
                     "oracle_available"):
            c[prefix+name] = total
        for name in ("rescued", "harmed", "added", "lost"):
            c[prefix+name] = 0
    return c


def test_event_reconciliation_and_ceilings():
    c = event()
    r.events(c, 256)
    c.update(oracle_additions=3, oracle_available=131, failed_oracle_available=3)
    r.events(c, 256)
    assert r.diagnosis(c)["unrealized_additions"] == 3
    c["lost"] += 1
    with pytest.raises(ValueError):
        r.events(c, 256)


def timing():
    return {k: dict(seconds=[.25 if k == "simultaneous" else .5]*12, extra_bytes=[65536]*12)
            for k in r.TIMED}


def test_paired_timing_ratio():
    data = {s: timing() for s in r.SEEDS}
    c = r.timing_by_seed(data)
    for s in r.SEEDS:
        row = c[str(s)]["methods"]["simultaneous"]
        assert row["paired_speedup"] == row["high"] == .5
        assert row["ms_per_layout"] == 250/16
    data[17]["private"]["seconds"][0] = float("nan")
    with pytest.raises(ValueError):
        r.timing_by_seed(data)


def ledger(root, entries):
    root.mkdir(exist_ok=True, parents=True)
    fields = "JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES|Start|End\n"
    commands = ""
    for job, state, exitcode, limit, request in entries:
        fields += f"{job}|ph-r|{state}|{exitcode}|40|{limit}|gres/gpu=1|x|x\n"
        commands += f"{job} bundle {limit} {request}\n"
    (root/"allocation.psv").write_text(fields)
    (root/"jobs.txt").write_text(commands)


def test_failed_accounting_and_incomplete(tmp_path):
    entries = [("1", "CANCELLED by 111", "0:15", 10, "audit 17 9702898"),
               ("2", "FAILED", "1:0", 10, "audit 17 9702898"),
               ("3", "RUNNING", "0:0", 540, "train 17 9702898 12 paired")]
    ledger(tmp_path, entries)
    record = r.report(tmp_path, training_only=True)
    assert len(record["missing_fits"]) == 6 and len(record["ledger"]["failed"]) == 2
    assert record["ledger"]["elapsed_gpu_seconds"] == 120
    assert record["ledger"]["failed"][1]["exit_code"] == "1:0"
    with pytest.raises(ValueError):
        r.report(tmp_path)
    ledger(tmp_path, [("4", "COMPLETED", "0:0", 541, "audit 17 9702898")])
    with pytest.raises(ValueError):
        r.ledger(tmp_path)


def test_training_verifies_accepted_fit_receipts(tmp_path):
    seed = 17
    identity, groups, dev_empty = r.provenance(seed)
    assert groups == [1519, 3367, 40960] and dev_empty == 7
    assert r.provenance(53)[1:] == ([1358, 3064, 40960], 8)
    ledger(tmp_path, [("5", "COMPLETED", "0:0", 30, "audit 17 9702898"),
                      ("6", "COMPLETED", "0:0", 300, "train 17 9702898 5 private")])
    a, f = tmp_path/"jobs/5", tmp_path/"jobs/6"
    for folder in (a, f):
        write(folder/"environment.json", {"seed": seed, "gpu": "NVIDIA GH200"})
    case = dict(counts=event(4, 4), seconds=1., metrics={k: 0. for k in r.METRICS})
    write(a/"audit.json", dict(status="pass", identity=identity, counts=groups, diagnostics=256,
            parameters=1024, replay=dict(plans=81, reverse=0, moved=1, support=5, action_rms=.3,
            left=.1, right=.5, private=.2, displace=.5), estimated_update_hours=2., peak_bytes=8192,
            checks=[dict(arm=k, **case) for k in r.ARMS*2], grads=dict(fields=[.1,.2], write=.1,
            attention=.2, history=.1, focus=.2)))
    cfg = dict(identity=identity, audit="5", audit_sha=r.sha(a/"audit.json"), train_groups=groups, seed=17,
               arm="private", steps=6000, batch=4, ema=.995, warmup=300, peak_lr=.00035, actions=3,
               parameters=1024, reserved=8192, diagnostic_ids=list(range(256)))
    write(f/"config.json", cfg)
    rows, checks = [], {}
    prev = 0
    for step in sorted([1, 10, 250, *range(100, 6001, 100)]):
        row = dict(step=step, updates=step-prev, draws=4*step, unique=step, max_reuse=4, seconds=.001*step,
              native_forward=step*16*114, derivative_replays=step*16*72, peak_bytes=100,
              counts=event(4*(step-prev), 2*(step-prev)), **{k: 0. for k in r.METRICS})
        if step in r.CHECKS:
            checks[str(step)] = dict(dev=event(256, dev_empty), reserved=event())
            row.update(checks[str(step)])
        rows.append(row)
        prev = step
    write(f/"done.json", dict(seed=17, arm="private", steps=r.STEPS, config=cfg, development=checks,
          unique=6000, seconds=38., schedule_sha="a"*64, ema_sha="b"*64))
    log = f/"train.jsonl"
    log.write_text("".join(json.dumps(v)+"\n" for v in rows))
    out = r.report(tmp_path, training_only=True)
    assert len(out["missing_fits"]) == 5 and out["fits"]["17"]["private"]["job"] == "6"
    log.write_text("".join(json.dumps(v)+"\n" for v in rows[:-1]))
    with pytest.raises(ValueError):
        r.report(tmp_path, training_only=True)


def test_complete_evaluation_receipts_and_cross_stage_fit_order(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "HALF", 16)
    test = dict(seed=8054631, excludes=218136, rows=32, sha256=r.TEST)
    write(tmp_path/"fresh.json", {"test": test})
    records, fits = [], {}
    for i, seed in enumerate(r.SEEDS):
        empty = r.provenance(seed)[2]
        diag = dict(dev={k: event(256, empty) for k in (*r.ARMS, "tail_noise", "fresh_noise")})
        models = {k: dict(job=str(1000+i*10+j), checkpoint="a"*64, config="b"*64,
                          cache="c"*64, schedule="d"*64) for j, k in enumerate(r.ARMS)}
        fits[str(seed)] = {arm: dict(**info, checks={"6000": {"dev": r.diagnosis(event(256, empty)),
                                                           "reserved": r.diagnosis(event())}})
                           for arm, info in models.items()}
        for p, part in enumerate(("first", "last")):
            job = str(100+2*i+p)
            command = " ".join(models[k]["job"] for k in ("paired", "single", "private"))
            records.append((job, "COMPLETED", "0:0", 280, f"evaluate {seed} {part} {command}"))
            root = tmp_path/"eval/jobs"/str(seed)/job
            seal(root, archive(offset=16*p))
            write(root/"environment.json", {"seed": seed, "gpu": "NVIDIA GH200"})
            write(root/"evaluation.json", dict(seed=seed, part=part, start=16*p, n=16, batch=16,
                  source=test, methods=r.METHODS, fits=models, code=r.eval_code(tmp_path), seconds=1.,
                  choice_sha=r.sha(root/"decisions.npz"), groups_sha=r.sha(root/"groups.npz"),
                  private_sha="0"*64, timing=timing() if not p else None, diagnostic=diag if not p else None))
    ledger(tmp_path/"eval", records)
    result = r.scoring(tmp_path, fits)
    json.dumps(result, allow_nan=False)
    assert result["layouts"] == 32
    assert result["diagnostic"]["17"]["paired"]["failed"] == 7
    assert result["primary_pass"] and result["primary"]["gains"] == 8
    result["paired_minus"]["fixed_0"]["available"]["change_pp"] = 0
    assert "proposal fields" in r.next_test(result, fits)["exploratory_followup"]
    fits["53"]["private"]["checkpoint"] = "e"*64
    with pytest.raises(ValueError, match="wrong evaluation fit"):
        r.scoring(tmp_path, fits)
