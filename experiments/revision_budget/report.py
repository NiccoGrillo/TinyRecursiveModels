"""CPU-only analysis of a fixed training-budget contrast on fresh Maze layouts.

Read no outcome until both evaluation jobs have succeeded, and check the complete
training chain, frozen sources and sealed decisions before computing any rate.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..answer_revision.report import compare, rates
from ..recovery_generator.recovery_report import device, digest, read, require, sha

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
SEEDS, ARMS, STEPS = (17, 53), ("paired", "private"), (8000, 16000)
DRAFTS = tuple(f"{arm}_{steps}" for steps in STEPS for arm in ARMS)
WIDTH = tuple(f"width{k}" for k in range(8, 13))
METHODS = DRAFTS + WIDTH
INDEX = {m: j for j, m in enumerate(METHODS)}
LABELS = ("strict", "shortest", "exact")
SEALED = {"choice", "scores", "order", "edits", "borrowed", "absent", "draw"}
GROUPS = {"layout", "first", *LABELS}
N, BATCH = 16384, 16


def validate(p, seed):
    """Check all sealed choices, duplicate identities and common source slots."""
    require(seed in SEEDS and set(p) == SEALED | GROUPS, "unexpected solver or arrays")
    require(p["layout"].dtype.kind in "iu" and np.array_equal(p["layout"], np.arange(N)),
            "layout order")
    draw = 131000000 + 1000000*seed + 100*(np.arange(N)//BATCH)
    require(p["draw"].dtype == np.int64 and np.array_equal(p["draw"], draw), "solver draws")
    shape = (N, len(METHODS), 12)
    require(all(p[k].shape == shape for k in ("scores", "first", *LABELS)), "panel shapes")
    first, scores, choice = p["first"], p["scores"], p["choice"]
    cols = np.arange(12)
    require(first.dtype == np.int16 and ((0 <= first) & (first <= cols)).all()
            and np.array_equal(np.take_along_axis(first, first, 2), first), "duplicate pointers")
    for key in LABELS:
        v = p[key]
        require(v.dtype == bool and np.array_equal(np.take_along_axis(v, first, 2), v),
                "inconsistent duplicate outcomes")
    require(not (p["exact"] & ~p["strict"]).any() and not (p["strict"] & ~p["shortest"]).any(),
            "impossible correctness flags")
    for key in ("first", *LABELS):
        v = p[key]
        require((v[:, :, :8] == v[:, :1, :8]).all(), "original eight changed")
        for width, name in enumerate(WIDTH, 8):
            require(np.array_equal(v[:, INDEX[name], :width], v[:, -1, :width]),
                    "ordinary starts not nested")
    active = cols < np.array([12]*len(DRAFTS)+list(range(8, 13)))[:, None]
    require(scores.dtype == np.float32 and np.isfinite(scores).all() and choice.shape == shape[:2]
            and choice.dtype == np.uint8 and not scores[:, ~active].any()
            and not first[:, ~active].any(), "invalid scores, choices or padding")
    picked = np.where(active & (first == cols), scores, -np.inf).argmax(2)
    require(np.array_equal(choice, picked), "sealed duplicate-aware winner")
    order = p["order"]
    require(order.shape == (N, 4) and order.dtype == np.uint8
            and (np.sort(order, 1) == np.arange(4)).all(), "worker order")
    for key in ("edits", "borrowed", "absent"):
        v = p[key]
        require(v.shape == (N, len(DRAFTS), 4) and v.dtype == np.int16
                and ((0 <= v) & (v <= 900)).all(), "invalid "+key)
    # The runner always attributes copies to the designated next worker, even
    # for the private network, which never sees that worker's history.
    anchor = np.take_along_axis(first[:, 0, :4], order, 1)[:, None]
    peer = np.roll(anchor, -1, axis=2)
    revised = first[:, :len(DRAFTS), 8:]
    edits, copied, absent = (p[k] for k in ("edits", "borrowed", "absent"))
    require(np.array_equal(edits == 0, revised == anchor)
            and not ((revised == peer) & (copied != edits)).any()
            and not ((anchor == peer) & (copied > 0)).any()
            and (copied+absent <= edits).all()
            and not ((revised < 4) & (absent > 0)).any(), "edit provenance")
    return p


def checked_arrays(path, seed):
    with np.load(path/"decisions.npz", allow_pickle=False) as d:
        require(set(d.files) == SEALED and len(d.files) == len(SEALED), "decision fields")
        out = dict(d)
    with np.load(path/"groups.npz", allow_pickle=False) as groups:
        require(set(groups.files) == GROUPS and len(groups.files) == len(GROUPS), "scoring fields")
        out.update(dict(groups))
    return validate(out, seed)


def budget_change(outcome, mask=None):
    """Pair the four fit differences *within* layout before resampling.

    compare() codes each layout by (sum of signed differences, eligible
    count) and resamples its joint histogram. Four rows are arm-major,
    then seed-major. Its by_seed fields refer to these four rows initially.
    """
    small, large = (np.stack([outcome[f"{a}_{b}"] for a in ARMS]) for b in STEPS)
    keep = np.ones_like(small) if mask is None else np.broadcast_to(mask, small.shape)
    require(small.shape == large.shape == (2, 2, small.shape[-1]), "expected two arms and seeds")
    row = compare(*(v.reshape(4, -1) for v in (large, small, keep)))
    for field in ("n", "gains", "losses"):
        values = np.reshape(row.pop(field+"_by_seed"), (2, 2))
        row[field+"_by_arm_seed"] = values.tolist()
        row[field+"_by_arm"] = values.sum(1).tolist()
        row[field+"_by_seed"] = values.sum(0).tolist()
    pp = row.pop("by_seed_pp")
    row["by_arm_seed_pp"] = [pp[:2], pp[2:]]
    delta = (large.astype(int)-small)*keep
    for name, axis in (("arm", 1), ("seed", 0)):
        num, den = (v.sum((axis, 2)) for v in (delta, keep))
        row["by_"+name+"_pp"] = [float(100*a/b) if b else None for a, b in zip(num, den, strict=True)]
    row["eligible_layouts"] = int(keep.any((0, 1)).sum())
    row["layouts_by_signed_sum"] = np.bincount(delta.sum((0, 1))+4, minlength=9).tolist()
    return row


def passes(row):
    return bool(row["low_pp"] is not None and row["high_pp"] is not None
                and 0 < row["low_pp"] < row["high_pp"]
                and all(v is not None and v > 0 for v in row["by_seed_pp"]+row["by_arm_pp"]))


def contrasts(values, mask=None):
    """Unadjusted, descriptive contrasts. Each layout remains intact."""
    pairs = [(f"{a}_16000", f"{a}_8000") for a in ARMS]
    pairs.extend((f"paired_{b}", f"private_{b}") for b in STEPS)
    pairs.extend((method, width) for method in DRAFTS for width in WIDTH)
    pairs.extend((width, "width8") for width in WIDTH[1:])
    return {f"{a}-{b}": compare(values[a], values[b], mask) for a, b in pairs}


def peer_change(values, mask=None):
    """Difference in paired-minus-private effects. Reverse the short contrast.

    Two differences per eligible seed-layout pair give half the requested
    contrast, so double both the point and the jointly resampled limits.
    """
    left = np.concatenate([values["paired_16000"], values["private_8000"]])
    right = np.concatenate([values["private_16000"], values["paired_8000"]])
    keep = None if mask is None else np.concatenate([mask, mask])
    row = compare(left, right, keep)
    result = {k: 2*row[k] if row[k] is not None else None for k in ("change_pp", "low_pp", "high_pp")}
    d = row["by_seed_pp"]
    result.update(n=row["n"]//2, by_seed_pp=[a+b if a is not None else None
                                            for a, b in zip(d[:2], d[2:], strict=True)])
    return result


def summary(selected, available, mask=None):
    missed = {m: available[m] & ~selected[m] for m in METHODS}
    return dict(budget={name: budget_change(values, mask) for name, values in
                        (("selected", selected), ("available", available), ("overlooked", missed))},
                selected=contrasts(selected, mask), available=contrasts(available, mask),
                peer_change=dict(selected=peer_change(selected, mask), available=peer_change(available, mask)))


def counts(mask):
    return dict(total=int(mask.sum()), by_seed=mask.sum(1).tolist(),
                distinct_layouts=int(mask.any(0).sum()))


def mechanics(data, selected, available):
    """Count panels with any valid draft and panels returning that draft."""
    empty = ~available["width8"]
    base = selected["width8"]
    out = {}
    for method, j in INDEX.items():
        choice = data["choice"][:, :, j]
        picked = selected[method]
        possible = available[method]
        added = empty & possible
        row = dict(added=counts(added), rescued_on_empty=counts(empty & picked),
                   overlooked_additions=counts(added & ~picked),
                   repaired_reader_miss=counts(picked & ~base & ~empty),
                   displaced=counts(base & ~picked),
                   displaced_by_new_slot=counts(base & ~picked & (choice >= 8)),
                   selected_new=counts(choice >= 8),
                   prefix_max_score_delta=float(np.abs(data["scores"][:, :, j, :8]
                       - data["scores"][:, :, INDEX["width8"], :8]).max()))
        if method in DRAFTS:
            valid = empty[..., None] & data["strict"][:, :, j, 8:]
            first = data["first"][:, :, j, 8:] == np.arange(8, 12)
            winner = valid & (choice[..., None] == np.arange(8, 12))
            edits = data["edits"][:, :, j]
            copied = data["borrowed"][:, :, j]
            missing = data["absent"][:, :, j]
            require(np.array_equal(winner.any(2), empty & picked)
                    and np.array_equal(valid.any(2), added)
                    and not (valid & (edits == 0)).any(), "impossible rescue")
            categories = dict(multisite=edits > 1, outside_first_four=missing > 0,
                              multisite_outside_first_four=(edits > 1) & (missing > 0),
                              all_edits_match_next=(edits > 0) & (edits == copied),
                              at_least_one_edit_differs_from_next=edits > copied)
            row.update(successful_workers_on_empty=int(valid.sum()),
                       distinct_solutions_on_empty=int((valid & first).sum()),
                       on_empty={k: dict(available=counts((valid & cond).any(2)),
                                         selected=counts((winner & cond).any(2)),
                                         all_solutions=counts(added & ~(valid & ~cond).any(2)))
                                 for k, cond in categories.items()})
        out[method] = row
    return out


def analyze(panels):
    require(len(panels) == len(SEEDS), "incomplete evaluation")
    keys = (*LABELS, "first", "choice", "scores", "edits", "borrowed", "absent")
    data = {k: np.stack([q[k] for q in panels]) for k in keys}
    metrics = {}
    for key in LABELS:
        hits = data[key]
        returned = np.take_along_axis(hits, data["choice"][..., None], 3).squeeze(3)
        selected = {m: returned[:, :, j] for m, j in INDEX.items()}
        available = {m: hits[:, :, j].any(2) for m, j in INDEX.items()}
        table = {m: dict(selected=rates(selected[m]), available=rates(available[m]),
                         overlooked=counts(available[m] & ~selected[m])) for m in METHODS}
        row = dict(rates=table, **summary(selected, available))
        if key == "strict":
            subsets = {"empty_eight": ~available["width8"],
                       "reader_miss": available["width8"] & ~selected["width8"]}
            row["failed"] = {name: dict(panels=counts(mask), **summary(selected, available, mask))
                             for name, mask in subsets.items()}
            row["mechanics"] = mechanics(data, selected, available)
        metrics[key] = row
    primary = metrics["strict"]["budget"]["selected"]
    return dict(primary=primary, primary_pass=passes(primary), metrics=metrics)


BOOTSTRAP = "243f3f9ee669a9b0991bee174ca909e562c1258f9955e929548f81c87747676c"
TEST = "09d865585b98c559da8e4671e3abddc1e7ab40fdb7df796d422c382bc0443680"
FRESH = "652bcc3749d9a9af778cd4c834a9545dd0edbb803a7a47ea485a75fa3ae213e8"


def cohort(root):
    path = root/"fresh.json"
    require(sha(path) == FRESH, "unregistered fresh population")
    data = read(path)
    source = data["test"]
    require((source["seed"], source["rows"], source["excludes"], source["sha256"])
            == (8058631, N, 267288, TEST)
            and data["previous"]["replication/revise.csv"] == [
                16384, "0e501df21bbd5ca3113343dafd101ce1041cf26bd775f5bfff8fb8851f900246"],
            "population or exclusions changed")
    return source


def ledger(root):
    """Charge all registered allocations. Accept one completed job per seed."""
    with (root/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    raw = {e["JobIDRaw"]: e for e in entries}
    require(len(raw) == len(entries), "duplicate accounting job")
    complete, failed, total = {}, [], 0
    for line in (root/"jobs.txt").read_text().splitlines():
        if not line.strip():
            continue
        jid, tag, minutes, task, solver, long_job = line.split()
        seed = int(solver)
        require(jid.isdecimal() and jid in raw and tag.startswith("budgeteval")
                and tag.removeprefix("budgeteval").isdecimal() and minutes == "150"
                and task == "evaluate" and seed in SEEDS and long_job.isdecimal()
                and jid != long_job, "unregistered evaluation request")
        row = raw.pop(jid)
        state, seconds = row["State"].split()[0].rstrip("+"), int(row["ElapsedRaw"])
        require(row["TimelimitRaw"] == minutes and 0 <= seconds <= int(minutes)*60+60,
                "evaluation time limit")
        total += seconds
        req = dict(job=jid, seed=seed, tag=tag, fit=long_job, seconds=seconds,
                   state=row["State"], exit_code=row["ExitCode"])
        if state in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
                     "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"):
            failed.append(req)
            continue
        require(seed not in complete and state == "COMPLETED" and row["ExitCode"] == "0:0"
                and seconds > 0 and "gres/gpu=1" in row["AllocTRES"].split(","),
                "duplicate, pending or invalid evaluation")
        complete[seed] = req
    require(not raw and set(complete) == set(SEEDS), "incomplete evaluation ledger")
    return complete, dict(elapsed_gpu_seconds=total, failed=failed,
                          completed_seconds={r["job"]: r["seconds"] for r in complete.values()})


def expected_fits(fitted, req):
    expected = {}
    seed = str(req["seed"])
    for steps, field in zip(STEPS, ("originals", "fits"), strict=True):
        for arm in ARMS:
            source = fitted[field][seed][arm]
            item = {k: source[k] for k in ("job", "config", "done", "checkpoint", "schedule")}
            item["prefix"] = source["prefix"] if steps == 16000 else source["schedule"]
            require(item["job"].isdecimal() and all(digest(v) for k, v in item.items() if k != "job"),
                    "invalid training identity")
            if steps == 16000:
                require(item["job"] == req["fit"] and item["prefix"] == expected[arm+"_8000"]["schedule"],
                        "wrong long fit or unmatched schedule prefix")
            expected[f"{arm}_{steps}"] = item
        require(expected[f"paired_{steps}"]["schedule"] == expected[f"private_{steps}"]["schedule"],
                "different arm schedules")
    return expected


def deployment_code():
    from .deploy_stage import evaluation_code
    return evaluation_code()


def training(root):
    from .training_report import training as verify
    return verify(root, complete=True)


def receipt(root, req, fitted, source, code):
    """Verify identities and hashes without opening the scoring archive."""
    job, seed = req["job"], req["seed"]
    paths = [root/"jobs"/job, root/"jobs"/str(seed)/job]
    existing = [p for p in paths if p.is_dir()]
    require(len(existing) == 1, "missing or ambiguous job folder")
    path = existing[0]
    device(path, seed)
    obj = read(path/"evaluation.json")
    require((obj["seed"], obj["n"], obj["batch"], obj["methods"]) == (seed, N, BATCH, list(METHODS))
            and obj["parity"] == ["development", "test_first"]
            and obj["source"] == source and obj["code"] == code, "evaluation protocol or parity")
    require(obj["fits"] == expected_fits(fitted, req), "wrong evaluated weights")
    require(0 < obj["seconds"] <= req["seconds"]+2 and type(obj["peak_bytes"]) is int
            and obj["peak_bytes"] > 0, "job duration or memory")
    seals = read(path/"sealed.json")
    require(seals == {k: obj[k] for k in ("choice_sha", "private_sha")} and digest(obj["private_sha"])
            and sha(path/"decisions.npz") == obj["choice_sha"]
            and sha(path/"groups.npz") == obj["groups_sha"], "sealed decision or outcome receipts")
    if (path/"private.npz").exists():
        require(sha(path/"private.npz") == obj["private_sha"], "private grid digest")
    for manifest in (path/"code.txt", HERE.parent/"replication/packages"/(req["tag"]+".txt")):
        if manifest.is_file():
            lines = [line.split() for line in manifest.read_text().splitlines() if line.strip()]
            require(len(lines) == len(code) and {name: h for h, name in lines} == code, "code manifest")
    fields = ("choice_sha", "private_sha", "groups_sha", "fits", "parity", "peak_bytes")
    return path, dict(**req, evaluation_sha=sha(path/"evaluation.json"),
                      **{k: obj[k] for k in fields})


def report(root=EVIDENCE):
    source = cohort(root)
    fitted = training(root)
    require(fitted["complete"], "incomplete training")
    evaluation = root/"eval"
    reqs, costs = ledger(evaluation)
    code = deployment_code()
    require(code["fresh.json"] == FRESH and code["report.py"] == sha(HERE/"report.py")
            and sha(HERE.parent/"answer_revision/report.py") == BOOTSTRAP,
            "staged population or analysis differs")
    receipts = [receipt(evaluation, reqs[seed], fitted, source, code) for seed in SEEDS]
    arrays = [checked_arrays(path, job["seed"]) for path, job in receipts]
    training_costs = fitted["accounting"]
    return dict(**analyze(arrays), layouts=N, solvers=SEEDS, arms=ARMS, methods=METHODS,
                test_sha=TEST, fresh_sha=FRESH, report_sha=sha(HERE/"report.py"),
                bootstrap_sha=BOOTSTRAP, code=code,
                jobs=[job for _, job in receipts], evaluation_accounting=costs,
                training_accounting=training_costs,
                new_gpu_seconds=costs["elapsed_gpu_seconds"]+training_costs["elapsed_gpu_seconds"],
                notes=[
                    "The primary compares selected strict success for the 16,000 and 8,000 update schedules, long minus short.",
                    "Each layout contributes the mean of two arms times two solver differences. Rates are percentages, deltas are points.",
                    "Resample whole layouts 20,000 times at seed 27611, conditional on the fitted weights and draws.",
                    "Pass requires a nondegenerate interval with positive 95% lower limit and positive means in both arms and both seeds.",
                    "Arm-by-seed arrays follow arms then solvers. Signed-sum bins span -4 through +4, including masked zeros.",
                    "Gains and losses count fit-layout pairs. Conditional contrasts pool eligible pairs with their denominator resampled.",
                    "All other comparisons are descriptive. The paired minus private contrast compares separately trained fits.",
                    "Peer change is paired minus private at 16,000 minus that difference at 8,000.",
                    "The ordinary widths reuse the eight originals and then take prefixes of four separately generated starts.",
                    "Empty means no valid original among eight. Reader misses have a valid original but width eight returned a failure.",
                    "Repair categories overlap. Missing symbols are absent at that position in all first four originals.",
                    "Copies describe agreement with the next worker even in private models. These counts cannot establish causation.",
                    "Costs count new training and evaluation reservations only. They are not inference timing measurements."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    result = report(args.evidence)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print("16k minus 8k", result["primary"], "pass", result["primary_pass"])
