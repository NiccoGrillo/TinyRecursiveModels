"""Small CPU-only accounting and selection checks for answer revision."""
from copy import deepcopy
import json

import numpy as np
import pytest

from . import report as r


def record(n=16):
    b = (n, len(r.METHODS), 12)
    work = (n, len(r.DRAFTS), 4)
    d = dict(order=np.tile(np.arange(4, dtype=np.uint8), (n, 1)),
             edits=np.ones(work, np.int16), borrowed=np.zeros(work, np.int16),
             absent=np.zeros(work, np.int16), choice=np.zeros(b[:2], np.uint8),
             scores=np.zeros(b, np.float32), layout=np.arange(n, dtype=np.int32),
             first=np.tile(np.arange(12, dtype=np.int16), (*b[:2], 1)))
    d["borrowed"][:, r.INDEX["site_paired"]] = 1
    d["scores"][:, :, 0] = 2.
    for k in r.LABELS:
        d[k] = np.zeros(b, bool)
    for width in range(8, 12):
        d["first"][:, r.INDEX["width"+str(width)], width:] = 0
    return d


def set_hit(p, row, name, slot, score=4.):
    j = r.INDEX[name]
    for k in r.LABELS:
        p[k][row, j] = p["first"][row, j] == slot
    p["scores"][row, j, slot] = score
    p["choice"][row, j] = slot


def sample():
    p = record()
    # Panel zero is a novel two-site valid answer, not available to any rival.
    set_hit(p, 0, "paired", 8)
    p["edits"][0, 0, 0] = 2
    p["borrowed"][0, 0, 0] = 1
    p["absent"][0, 0, 0] = 1
    # Panel one loses a selected original to a high-scoring invalid draft.
    for name in r.METHODS:
        set_hit(p, 1, name, 0)
    p["choice"][1, 0] = 9
    p["scores"][1, 0, 9] = 8.
    # Panel two has two valid proposals with different mechanisms.
    set_hit(p, 2, "paired", 9)
    p["borrowed"][2, 0, 1] = 1
    for key in r.LABELS:
        p[key][2, 0, 10] = True
    # Panel three repeats the original, so a larger duplicate score is ignored.
    p["first"][3, 0, 8] = 0
    p["edits"][3, 0, 0] = 0
    p["scores"][3, 0, 8] = 9.
    return p


def test_sealed_ranking_and_signed_controls(tmp_path):
    p = sample()
    np.savez(tmp_path/"decisions.npz", **{k: p[k] for k in r.SEALED})
    np.savez(tmp_path/"groups.npz", **{k: p[k] for k in p if k not in r.SEALED})
    arr = r.checked_arrays(tmp_path, 16)
    data = {k: np.stack([v, v]) for k, v in arr.items()}
    row = r.outcome(data, "strict")
    delta = row["contrasts"]["paired-private"]
    assert delta["gains"] == 4 and delta["losses"] == 2 and delta["change_pp"] == 6.25
    assert row["availability"]["paired-width8"]["losses"] == 0
    stats = r.mechanics(data)
    assert stats["totals"]["empty"] == 30
    assert stats["totals"]["paired_returns_unavailable_to_either"] == 4
    m = stats["methods"]["paired"]
    assert m["selected_success_displaced"] == 2 and m["displaced_by_new_slot"] == 2
    assert m["valid_workers_on_empty"] == 6
    assert m["on_empty"]["multi_other"]["only_panels"] == 2
    assert m["on_empty"]["outside_first_four"]["selected"] == 2
    assert m["on_empty"]["single_copy"]["only_panels"] == 0
    assert m["on_empty"]["single_copy"]["selected"] == 2
    assert m["on_empty"]["single_other"]["workers"] == 2
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("key", ("order", "edits", "borrowed", "absent", "first",
                                 "scores", "layout", "choice", "strict", "exact"))
def test_record_corruptions(key):
    p = sample()
    if key == "edits":
        p[key][3, 0, 0] = 1
    elif key == "borrowed":
        p[key][0, 0, 0] = 2
    elif key == "absent":
        p[key][1, 0, 0] = 2
    elif key == "scores":
        p[key][0, r.INDEX["width8"], 10] = 1
    else:
        p[key].flat[0] = 1
    with pytest.raises(ValueError):
        r.validate(p, 16)


def test_paired_layout_bounds_and_no_variation():
    x = np.zeros((2, 256), bool)
    x[:, :16] = True
    y = np.zeros_like(x)
    row = r.compare(x, y, adjusted=True)
    draws = np.random.default_rng(27611).multinomial(256, [240/256, 16/256], size=20000)
    assert row["low_pp"] == np.quantile(draws[:, 1]*100/256, .025)
    assert row["low99_pp"] == np.quantile(draws[:, 1]*100/256, .005)
    assert r.passes(row) and r.passes(row, "low99_pp")
    assert not r.passes(r.compare(x, x))
    assert not r.passes(r.compare(x, y, np.zeros_like(x)))
    x[1] = False
    assert not r.passes(r.compare(x, y))
    mask = np.ones_like(x)
    mask[1, 128:] = False
    assert r.compare(x, y, mask)["change_pp"] == pytest.approx(100*16/384)


def clocks():
    def t(s):
        return dict(seconds=[s]*r.REPS, extra_bytes=[500]*r.REPS)
    table = {k: t(1.) for k in r.TIMED}
    for width in range(8, 13):
        table["width"+str(width)] = t(.8+.1*(width-8))
    native = {k: table[k] for k in r.WIDTH}
    nested = deepcopy(native)
    nested["width9"] = t(.95)
    return dict(timing=table, ordinary_timing=dict(native=native, nested=nested),
                matched_width=10, eligible_widths=[8, 9, 10])


def test_faster_whole_vector_and_hierarchical_gates():
    obj = clocks()
    t = r.timing(obj)
    assert t["implementation"]["width9"] == "native"
    assert t["paired_speedup_vs"]["width9"]["speedup"] == pytest.approx(.9)
    obj["timing"]["width9"] = obj["ordinary_timing"]["nested"]["width9"]
    with pytest.raises(ValueError):
        r.timing(obj)
    rows = {"paired-"+m: dict(low_pp=.01, low99_pp=.001, by_seed_pp=[.1, .2])
            for m in ("private", *r.WIDTH)}
    q = dict(strict=dict(contrasts=rows,
                         availability={"paired-"+m: dict(change_pp=.1) for m in r.SITES}))
    rows["paired-width11"]["low99_pp"] = -.01
    assert r.decide(q, [t, t])["practical_pass"]
    slower = deepcopy(t)
    slower["eligible_widths"].append(11)
    assert not r.decide(q, [t, slower])["practical_pass"]
    rows["paired-private"]["by_seed_pp"][1] = -.001
    decision = r.decide(q, [t, t])
    assert not decision["primary_pass"] and not any(decision["width_wins"].values())


def test_complete_serialization():
    p = r.validate(sample(), 16)
    out = r.analyze([p, p], [r.timing(clocks()), r.timing(clocks())])
    assert out["required_widths"] == [8, 9, 10]
    json.dumps(out, allow_nan=False)


def test_provenance_and_strata():
    ident, groups, dev = r.provenance(17)
    assert groups == [1519, 3367, 40960] and dev["none"] == 7
    assert len(ident["cache"]) == 2
    assert r.provenance(53)[1] == [1358, 3064, 40960]


def diagnostic():
    d = dict.fromkeys(r.EVENTS, 0)
    d.update(layouts=256, source_empty=128, base_selected=127, available=129,
             selected=127, added=1, rescued=1, harmed=1, failed_selected=1, novel_valid=1,
             requires_new=1, unique_revised=3, different_workers=3, changed_cells=4,
             unsupported_cells=4, novel_repairs=1, successful_workers=128,
             repaired_workers=1, spoiled_workers=1)
    return d


def test_validation_counts():
    d = diagnostic()
    sample = r.events(d, 128, 128, "private")
    assert sample["source_valid_workers"] == 128
    assert sample["net_selected"] == 0 and sample["missed_additions"] == 0
    for key in ("spoiled_workers", "selected", "harmed", "requires_new", "changed_cells",
                "copied_peer_cells", "failed_selected", "novel_repairs", "source_empty"):
        bad = dict(d)
        bad[key] += 1
        if key == "spoiled_workers":
            bad[key] = 0
        with pytest.raises(ValueError):
            r.events(bad, 128, 128, "private")


def test_failed_and_pending_charges(tmp_path):
    req = tmp_path/"jobs.txt"
    req.write_text("11 revise1 30 audit 17 9702898\n12 revise1 540 train 17 9702898 11 private\n"
                   "13 revise1 540 train 17 9702898 11 paired\n")
    (tmp_path/"allocation.psv").write_text(
        "JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES\n"
        "11|a|COMPLETED|0:0|50|30|gres/gpu=1\n"
        "12|b|FAILED|1:0|30|540|gres/gpu=1\n"
        "13|c|RUNNING|0:0|20|540|gres/gpu=1\n")
    jobs, cost = r.ledger(tmp_path)
    assert set(jobs) == {"11"}
    assert cost["elapsed_gpu_seconds"] == 100
    assert cost["failed"][0]["job"] == "12" and cost["pending"][0]["job"] == "13"


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def synthetic_training(root):
    """Fabricate metadata only to exercise every acceptance check."""
    lines = []
    alloc = ["JobIDRaw|JobName|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES"]
    for s in r.SEEDS:
        ident, groups, dev = r.provenance(s)
        audit_id = str(100+s)
        audit = root/"jobs"/audit_id
        audit.mkdir(parents=True)
        lines.append(f"{audit_id} revise1 30 audit {s} {r.CACHE[s]}")
        alloc.append(f"{audit_id}|a|COMPLETED|0:0|60|30|gres/gpu=1")
        e = dict(gpu="Synthetic GH200", seed=s)
        write_json(audit/"environment.json", e)
        d = diagnostic()
        initial = 256-dev["none"]
        d.update(source_empty=dev["none"], base_selected=initial, selected=initial,
                 available=initial+1, successful_workers=4*initial-2*dev["mixed"])
        panels = dict(dev=d, reserved=diagnostic())
        grad = dict.fromkeys(("history", "local", "attention", "feedback", "output", "new", "gate", "pointer"), 1.)
        rates = dict.fromkeys(r.METRICS, .01)
        rates.update(loss=.0108, direct_copy_rate=0.)
        transition = dict(own=1., displace=.5, unlinked=.1, changed_targets=80,
                          correct_anchors=2, disagreement=90)
        data = dict(status="pass", identity=ident, train_groups=groups, diagnostic_ids=list(range(256)),
                    parameters=r.PARAMETERS, peak_bytes=10, replay=transition,
                    timing=[dict(arm=k, seconds=.1, **rates) for k in r.ARMS*5], seconds=.1,
                    estimated_update_hours=.1*r.STEPS/3600, gradients=dict.fromkeys(r.ARMS, grad),
                    probe=panels)
        write_json(audit/"audit.json", data)
        for i, arm in enumerate(r.ARMS):
            jid = str(200+s+i)
            path = root/"jobs"/jid
            path.mkdir()
            lines.append(f"{jid} revise1 540 train {s} {r.CACHE[s]} {audit_id} {arm}")
            alloc.append(f"{jid}|a|COMPLETED|0:0|900|540|gres/gpu=1")
            write_json(path/"environment.json", e)
            cfg = dict(identity=ident, seed=s, arm=arm, steps=8000, rounds=4, batch=8, ema=.995,
                       warmup=400, peak_lr=.00035, parameters=r.PARAMETERS, audit=audit_id,
                       audit_sha=r.sha(audit/"audit.json"), reserved=8192, train_groups=groups,
                       diagnostic_ids=list(range(256)))
            write_json(path/"config.json", cfg)
            log, prev = [], 0
            for t in sorted([1, 10, 250, *range(100, 8001, 100)]):
                rec = dict(step=t, updates=t-prev, draws=t*8, unique=min(16000, t*8), max_reuse=1+t//100,
                           seconds=.1*t, peak_bytes=20, **rates)
                if t in r.CHECKS:
                    rec.update(panels)
                log.append(json.dumps(rec))
                prev = t
            (path/"train.jsonl").write_text("\n".join(log)+"\n")
            done = dict(arm=arm, seed=s, steps=8000, config=cfg, unique=16000, seconds=801,
                        schedule_sha="a"*64, ema_sha=f"{int(jid):064x}",
                        development={str(k): panels for k in r.CHECKS})
            write_json(path/"done.json", done)
    (root/"allocation.psv").write_text("\n".join(alloc)+"\n")
    (root/"jobs.txt").write_text("\n".join(lines)+"\n")


def test_fit_chain_and_mismatched_training_draws(tmp_path):
    synthetic_training(tmp_path)
    actual = r.training(tmp_path)
    assert actual["complete"] and len(actual["audits"]) == 2
    assert actual["fits"]["17"]["paired"]["checks"]["8000"]["reserved"]["added"] == 1
    assert actual["accounting"]["elapsed_gpu_seconds"] == 3720
    file = tmp_path/"jobs/218/done.json"
    d = r.read(file)
    write_json(file, {**d, "schedule_sha": "1"*64})
    with pytest.raises(ValueError, match="schedules"):
        r.training(tmp_path)
    write_json(file, d)
    (tmp_path/"jobs/218/ema_8000.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        r.training(tmp_path)


def packed_sample(d):
    pack = {k: d[k][:, -4:].copy() for k in ("scores", "choice", "first", *r.LABELS)}
    pack.update(widths=np.arange(9, 13, dtype=np.uint8),
                changed=np.zeros_like(pack["first"], dtype=bool),
                answer_changed=np.zeros_like(pack["choice"], dtype=bool))
    return pack


def test_eval_chain_and_sealed_choice(tmp_path, monkeypatch):
    synthetic_training(tmp_path)
    fitted = r.training(tmp_path)
    monkeypatch.setattr(r, "N", 16)
    # Smaller shape only for the synthetic replay. The actual loader defaults to N=16384.
    validate = r.checked_arrays
    monkeypatch.setattr(r, "checked_arrays", lambda folder: validate(folder, 16))
    seed, job = 17, "1234"
    folder = tmp_path/"eval/jobs"/str(seed)/job
    folder.mkdir(parents=True)
    req = dict(job=job, seed=seed, args=["217", "218"], seconds=1000)
    write_json(folder/"environment.json", dict(gpu="Synthetic GH200", seed=17))
    sealed = sample()
    np.savez(folder/"drift.npz", **packed_sample(sealed))
    np.savez(folder/"decisions.npz", **{k: sealed[k] for k in r.SEALED})
    np.savez(folder/"groups.npz", **{k: sealed[k] for k in sealed if k not in r.SEALED})
    keys = dict(choice_sha=r.sha(folder/"decisions.npz"), private_sha="b"*64)
    write_json(folder/"sealed.json", keys)
    write_json(folder/"timing.json", clocks())
    fits = {arm: {k: fitted["fits"]["17"][arm][k] for k in ("job", "checkpoint", "config", "schedule")}
            for arm in r.ARMS}
    obj = dict(**clocks(), **keys, seed=17, fits=fits, seconds=950,
               code=r.evaluation_code(), source=r.read(r.EVIDENCE/"fresh.json")["test"],
               groups_sha=r.sha(folder/"groups.npz"), drift_sha=r.sha(folder/"drift.npz"),
               batch=16, n=16, methods=r.METHODS)
    write_json(folder/"evaluation.json", obj)
    arrays, clock, metadata, drift = r.evaluation_job(tmp_path/"eval", req, fitted)
    assert not drift["changed"].any()
    assert metadata["job"] == job and clock["matched_width"] == 10 and arrays["layout"].size == 16
    obj["code"]["EVALUATION.md"] = "0"*64
    write_json(folder/"evaluation.json", obj)
    with pytest.raises(ValueError, match="protocol"):
        r.evaluation_job(tmp_path/"eval", req, fitted)


def test_full_shared_worker_to_offline_contract(monkeypatch):
    """Use the actual worker's packing with its existing small synthetic solver."""
    from .test_revision_eval import load, setup
    m = load(monkeypatch)
    model, reader, nets, tokens = setup()
    grids, raw = m.shared(model, reader, nets, tokens, 71132, parity=True)
    y = grids.numpy()
    first = np.empty(y.shape[:2], np.int16)
    for i, row in enumerate(y):
        _, at, inv = np.unique(row, axis=0, return_index=True, return_inverse=True)
        first[i] = at[inv]
    flags = m.local_flags(dict(first=first[None], strict=(y[:, :, 0] == 1)[None],
                               shortest=(y[:, :, 0] <= 2)[None], exact=(y[:, :, 0] < 0)[None]),
                          m.indices())
    d = {**flags, **{k: v.numpy() for k, v in raw.items()}}
    r.validate(d, len(y))


def test_packing_corrections_regressions_and_boundaries():
    d = r.validate(sample(), 16)
    q = packed_sample(d)
    # A formerly erroneous returned original becomes valid. Padding repeats 0.
    q["changed"][0, 0, 0] = q["answer_changed"][0, 0] = True
    # Another panel loses an available solution. The two effects cancel.
    q["changed"][1, 0, 0] = q["answer_changed"][1, 0] = True
    for key in r.LABELS:
        q[key][0, 0] = q["first"][0, 0] == 0
        q[key][1, 0] = False
    # A solely additional packed lane becomes successful, but is not selected.
    q["changed"][4, 3, 10] = True
    q["strict"][4, 3, 10] = q["shortest"][4, 3, 10] = True
    r.validate_drift(q, d)
    clock = r.timing(clocks())
    base = r.analyze([d, d], [clock, clock])
    replay = r.analyze([d, d], [clock, clock], [q, q])
    checks = replay.pop("packing_sensitivity")
    assert replay == base
    small = checks["width9"]
    assert small["changed_originals"] == dict(total=4, by_seed=[2, 2])
    assert small["changed_return"]["total"] == 4
    row = small["strict"]["packed_minus_split_selected"]
    assert row["gains"] == row["losses"] == 2 and row["change_pp"] == 0.
    assert checks["width12"]["strict"]["packed_minus_split_available"]["gains"] == 2
    assert not checks["width12"]["strict"]["packed_minus_split_selected"]["gains"]
    json.dumps(checks, allow_nan=False)


@pytest.mark.parametrize("key", ("widths", "scores", "choice", "first", "strict", "changed",
                                 "answer_changed"))
def test_inconsistent_packing_is_rejected(key):
    d = sample()
    q = packed_sample(d)
    if key == "scores":
        q[key][0, 0, 11] = 4.
    elif key == "first":
        q[key][0, 0, 5] = 1
    elif key == "widths":
        q[key][0] = 12
    else:
        q[key].flat[0] = 1
    with pytest.raises(ValueError):
        r.validate_drift(q, d)


def test_packed_duplicate_may_move_its_representative():
    d = sample()
    q = packed_sample(d)
    # New slot 0 becomes a copy of slot 1, which remains unchanged.
    q["changed"][5, 1, 0] = q["answer_changed"][5, 1] = True
    q["first"][5, 1, 1] = 0
    q["scores"][5, 1, :2] = 1.
    r.validate_drift(q, d)
    # If only the selected index changes, there is no evidence for a new answer.
    q["changed"][6, 2, 2] = True
    q["answer_changed"][6, 2] = True
    with pytest.raises(ValueError, match="answer change"):
        r.validate_drift(q, d)
