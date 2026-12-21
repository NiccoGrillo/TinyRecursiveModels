"""Read the solver ledger separately from earlier campaigns. No training data required."""
from datetime import datetime
import hashlib
import json
import math
import re
import statistics

BASE = "experiments/normalized/"
SEEDS = [17, 53, 107]
STEPS = list(range(5000, 50001, 5000))
TRAIN_SHA = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"
EVALUATION = dict(batch=1000, starts=5, segments=16, cycles=21, grad_chunk=2500,
                  noise=.4, step_size=250., init_std=1., reads=[8,16], train=TRAIN_SHA,
                  test="5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62",
                  step=50000, ema=.999, revision="5036bda850a3db12f0db381935d1a4cbbfda9c30",
                  training_preset="train/maze_hard_fast", test_split_reused=True)


def _optional(path):
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    assert isinstance(result, dict), path
    return result


def read_normalized(root):
    path = root / BASE
    restore = path/"evidence/restore.json"
    return dict(**json.loads((path/"evidence/jobs.json").read_text()),
                restore=json.loads(restore.read_text()) if restore.is_file() else [],
                evaluate=_optional(path/"evidence/evaluate.json"),
                available=_optional(path/"evidence/availability.json"),
                selector=_optional(path/"evidence/selector.json"),
                selector_job=_optional(path/"evidence/selector_job.json"),
                score=_optional(path/"evidence/score.json"),
                opportunity=_optional(path/"evidence/opportunity.json"),
                score_job=_optional(path/"evidence/score_job.json"),
                reader=_optional(path/"evidence/reader.json"),
                ties=json.loads((path/"evidence/ties.json").read_text()),
                transitions=json.loads((path/"evidence/transitions.json").read_text()))


def _selectors(root, data):
    """Authenticate the fit and benchmark receipts, then rederive the main comparison."""
    folder = root / BASE
    paths = set()
    for name in ("selector", "score"):
        obj, job = data[name], data[name+"_job"]
        if obj is None:
            assert job is None
            continue
        assert job["state"] == "COMPLETED" and job["id"].isdigit()
        assert 0 < job["seconds"] <= 60*job["minutes"]+60
        assert job["minutes"] == (180 if name=="selector" else 60)
        version = job["version"]
        assert re.fullmatch("r[0-9]+" if name=="selector" else "q[0-9]+",version)
        files = [f"evidence/{name}.json",f"evidence/{name}_job.json",
                 f"evidence/{name}_receipts.sha256", f"evidence/{version}.sha256"]
        paths.update(BASE+f for f in files)
        receipt = {n:s for s,n in (l.split() for l in (folder/files[2]).read_text().splitlines())}
        assert receipt["aggregate.json"] == _sha(folder/files[0])
        assert receipt["code.txt"] == _sha(folder/files[3])
        extras = {"adaptive.py":"live_budget","backbone.py":"alternative_descent",
                  "reader.py":"answer_archive","budget.py":"answer_archive"}
        for row in (folder/files[3]).read_text().splitlines():
            sha, filename = row.split()
            if filename=="inputs.txt":
                assert sha == "f92cc2c241b7b9c03d1fce40b40761ece5de22ed86409bdb8252cc2d3c1d0b3b"
                continue
            if filename=="training.txt":
                filename="evidence/"+data["selector_job"]["version"]+".sha256"
            p = ("experiments/"+extras[filename]+"/"+filename if filename in extras
                 else BASE+filename.removeprefix("scorelib/"))
            assert _sha(root/p) == sha
            paths.add(p)
        if name=="selector":
            assert str(obj["job"])==job["id"] and obj["code"]==receipt["code.txt"]
            assert "GH200" in obj["gpu"] and obj["reader"]==_sha(folder/"evidence/reader.json")
            assert [(f["seed"],f["kind"]) for f in obj["fits"]]==[
                (seed,arm) for seed in SEEDS for arm in ("full","local","scalar")]
            assert len({f["split"] for f in obj["fits"]})==1
            for seed in SEEDS:
                group = [f for f in obj["fits"] if f["seed"]==seed]
                assert len({f["draws"] for f in group})==1
                assert len({f["reserved"]["energy"] for f in group})==1
                for fit in group:
                    stem = f'{seed}-{fit["kind"]}'
                    assert fit["weight_sha256"]==receipt[stem+".pt"]
                    assert fit["code"]==obj["code"] and fit["peak_bytes"]>0
                    points = fit["points"]
                    assert [p["step"] for p in points]==list(range(300,9601,300))
                    assert all(p["elapsed"]>0 and math.isfinite(p["loss"]) for p in points)
                    assert 0<fit["train_seconds"]<=job["seconds"]+1
                    r = fit["reserved"]
                    assert r["layouts"]==200 and r["panels"]==2000 and r["digest"]==receipt[stem+".npz"]
                    assert r["exact"]-r["energy"]==r["gain"]-r["loss"]
                    assert 0<=max(r["exact"],r["energy"])<=r["available"]<=2000
                    for key,v in r["by_step"].items():
                        assert len(v)==10 and sum(v)==r[key] and min(v)>=0 and max(v)<=200
            assert sum(f["train_seconds"] for f in obj["fits"])<=job["seconds"]+1
        else:
            o = data["opportunity"]
            assert o["verified"] and o["passes"]==obj["passes"] and o["job"]==job["id"]
            assert o["seeds"]==SEEDS and o["clocks"]==[42,84,168] and o["layouts"]==1000
            paths.update({BASE+"verify_selection.py",BASE+"evidence/opportunity.json",BASE+"A3_RESULTS.md"})
            for k,rec in o["opportunity"].items():
                assert rec["by_time"]==sorted(rec["by_time"])
                assert rec["by_time"][-1]==obj["metrics"][k]["available"]
                assert rec["early_only"]==rec["by_time"][-1]-rec["at_time"][-1]
                for v in rec["realized"].values():
                    assert sum(v["time_of_pick"])==3000 and 0<=v["early_only_correct"]<=rec["early_only"]
                for rival,comparison in o["exploratory_local"][k].items():
                    r = obj["metrics"][k]["rates"]
                    assert comparison["gains"]-comparison["losses"]==r["local"]["correct"]-r[rival]["correct"]
            d = obj["deployment"]
            assert d["code"]==receipt["code.txt"] and d["test"]==EVALUATION["test"]
            assert d["job"]==job["id"] and d["train"]==data["selector_job"]["id"]
            assert d["training_sha"]==_sha(folder/"evidence/selector.json")
            assert obj["sealed"]==receipt["sealed.json"] and obj["seeds"]==SEEDS
            assert obj["layouts"]==1000 and obj["rng"]==2145307 and obj["draws"]==50000
            assert obj["ids"]==["full","local","scalar","energy","vote"]
            assert [r["id"] for r in obj["rows"]]==obj["ids"]
            for seed,deploy,details in zip(SEEDS,d["fits"],obj["details"],strict=True):
                assert deploy["seed"]==details["seed"]==seed
                assert deploy["readers"]=={f["kind"]:f["weight_sha256"] for f in
                    data["selector"]["fits"] if f["seed"]==seed}
                assert deploy["bank"]==receipt[f"predictions-{seed}.npz"]
                assert details["outcomes"]==receipt[f"outcomes-{seed}.npz"]
                t=deploy["timing"]
                assert t["total_steps"]==1344 and t["depth"]==168 and t["batch"]==16
                assert t["probe_exact"] and t["full_replay_exact"] and t["methods"]==obj["ids"]
                assert t["full_end_to_end"]["ms"]>0 and min(t["additive_ms"].values())>0
            for k,metric in obj["metrics"].items():
                assert metric["available"]==sum(metric["available_by_seed"])
                for row in obj["rows"]:
                    r = metric["rates"][row["id"]]
                    assert row["mean"][k]==r["percent"] and sum(r["counts_by_seed"])==r["correct"]
                    assert math.isclose(r["percent"],r["correct"]/30)
                    assert r["overlooked"]==metric["available"]-r["correct"]
                rates = metric["rates"]
                assert metric["gains"]-metric["losses"]==rates["full"]["correct"]-rates["local"]["correct"]
                assert math.isclose(metric["change_pp"],(metric["gains"]-metric["losses"])/30)
                for i,delta in enumerate(metric["by_seed_pp"]):
                    assert math.isclose(delta,(rates["full"]["counts_by_seed"][i]-
                                               rates["local"]["counts_by_seed"][i])/10)
            main = obj["metrics"]["exact"]
            assert obj["passes"]==bool(main["paired_ci95_pp"] and main["paired_ci95_pp"][0]>0
                                        and min(main["by_seed_pp"])>0)
    return paths


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate(data, job, sources):
    """Recompute every A2 headline from the three ordered count and timing rows."""
    settings = dict(EVALUATION,retained_moves=2) if job.get("version") == "f3" else EVALUATION
    assert data["task"] == "Maze-Hard" and data["settings"] == settings
    assert data["ids"] == ["sample_0", "minimum_energy_5"] and data["seeds"] == SEEDS
    assert [fit["seed"] for fit in data["fits"]] == SEEDS
    assert len({fit["sealed_sha"] for fit in data["fits"]}) == 3
    for fit, source in zip(data["fits"], sources):
        assert fit["job"] == f"{job['id']}-{source['seed']}"
        assert fit["solver_sha"] == source["solver"] and _digest(fit["sealed_sha"])
        assert "GH200" in fit["environment"]["gpu"]
    metrics = ("exact", "strict", "shortest", "valid")
    assert [row["id"] for row in data["rows"]] == data["ids"]
    for row, starts in zip(data["rows"], (1, 5)):
        assert [f["seed"] for f in row["by_seed"]] == SEEDS
        for item in [row, *row["by_seed"]]:
            assert item["id"] == row["id"] and item["n"] == 1000 and item["starts"] == starts
            assert item["depth"] == 336 and item["total_steps"] == starts*336
        for fit, identity in zip(row["by_seed"], data["fits"]):
            counts = [fit["counts"][key] for key in metrics]
            assert all(type(v) is int and 0 <= v <= 1000 for v in counts) and counts == sorted(counts)
            assert all(fit[k] == 100.*fit["counts"][k]/1000 for k in metrics)
            assert 0 < fit["seconds"] < math.inf and fit["ms"] == 1000*fit["seconds"]/1000
            assert fit["batch"] == 1000 and fit["measurements"] == int(starts > 1)
            assert 0 <= fit["extra_bytes"] <= fit["peak_bytes"] <= fit["peak_reserved_bytes"]
            assert 0 < fit["peak_bytes"] <= identity["environment"]["total_memory"]
        for key in (*metrics, "ms", "seconds", "peak_bytes"):
            values = [fit[key] for fit in row["by_seed"]]
            assert math.isclose(row["mean"][key], statistics.mean(values), rel_tol=1e-12)
            assert math.isclose(row["sample_sd"][key], statistics.stdev(values), rel_tol=1e-12)
    assert sum(f["seconds"] for row in data["rows"] for f in row["by_seed"]) <= job["seconds"] + 1


def _panel(panel, width):
    assert all(type(x) is int and x >= 0 for x in panel.values())
    assert panel["layouts"] == 1000 and panel["candidates"] == width and panel["total"] == 1000*width
    assert panel["available"] + panel["unavailable"] == 1000
    assert panel["all_correct"] + panel["mixed"] == panel["available"]
    # A mixed layout contributes at least one match and at least one non-match.
    assert (panel["all_correct"]*width + panel["mixed"] <= panel["correct"]
            <= panel["available"]*width - panel["mixed"])


def _checkpoint(c):
    assert (c["layouts"], c["starts"], c["times"]) == (1000, 8, 3)
    times, union = c["by_time"], c["all"]
    assert len(times) == 3 and c["last"] == times[-1]
    for t in times:
        _panel(t, 8)
    _panel(union, 24)
    assert union["correct"] == sum(t["correct"] for t in times)
    assert max(t["available"] for t in times) <= union["available"] <= sum(t["available"] for t in times)
    assert union["all_correct"] <= min(t["all_correct"] for t in times)
    assert c["correct_only_before_last"] == union["available"] - c["last"]["available"]
    same = c["mixed_at_any_one_time"]
    assert max(t["mixed"] for t in times) <= same <= sum(t["mixed"] for t in times)
    assert 0 <= c["mixed_only_across_times"] == union["mixed"] - same


def _support(summary, mixed):
    hist = summary["layouts_by_mixed_count"]
    assert len(hist) == len(mixed)+1 and sum(hist) == 1000
    assert all(type(v) is int and v >= 0 for v in hist)
    total = sum(k*v for k,v in enumerate(hist))
    assert summary["mixed_panels"] == total == sum(mixed)
    assert max(mixed) <= summary["distinct_layouts"] == 1000-hist[0]
    squared = sum(k*k*v for k,v in enumerate(hist))
    assert summary["effective_layouts"] == (total**2/squared if total else 0.)


def _reader(data, job, sources, manifest):
    """A3 records contrast on training layouts only, before any selector fitting."""
    reports = data["reports"]
    assert [r["seed"] for r in reports] == SEEDS
    for report, source in zip(reports, sources):
        assert report["status"] == [source["status"]] and _digest(report["sealed"])
        assert report["training_only"] is True and report["train"] == TRAIN_SHA
        assert report["code"] == manifest["contrast.py"] and "GH200" in report["environment"]["gpu"]
        assert report["helpers"] == {k:manifest[k] for k in ("adaptive.py","backbone.py","budget.py","reader.py")}
        assert report["steps"] == STEPS and report["clocks"] == [42,84,168]
        assert (report["batch"],report["starts"],report["rows"],report["padded_rows"]) == (16,8,1000,8)
        assert report["total_steps_per_panel"] == 8*168 and report["executed_steps"] == 10*1008*8*168
        assert report["order"] == "layout,start,time,position"
        assert report["draws"] == "46000000 + 100000*fit_seed + 100*batch"
        banks, digests = report["banks"], report["checkpoint_digests"]
        assert set(banks) == set(digests) == set(map(str, STEPS))
        assert len(set(digests.values())) == 10 and all(map(_digest, digests.values()))
        for bank in banks.values():
            assert _digest(bank["sha"]) and bank["peak_bytes"] > 0
            assert 0 < bank["generation_seconds"] <= bank["load_through_save_seconds"]
        assert sum(b["load_through_save_seconds"] for b in banks.values()) <= report["elapsed_seconds"]
        assert len(report["checkpoints"]) == 10
        for checkpoint in report["checkpoints"]:
            _checkpoint(checkpoint)
        mixed = [c["all"]["mixed"] for c in report["checkpoints"]]
        _support(report["final"], mixed[-1:])
        _support(report["mixture"], mixed)
        assert report["mixed_at_every_checkpoint"] == report["mixture"]["layouts_by_mixed_count"][-1]
    assert sum(r["elapsed_seconds"] for r in reports) <= job["seconds"] + 1
    action = "out_of_fold"
    if all(r["final"]["distinct_layouts"] >= 250 for r in reports):
        action = "final_ema"
    elif all(r["mixture"]["distinct_layouts"] >= 250 and
             r["mixture"]["effective_layouts"] >= 200 for r in reports):
        action = "uniform_ten_ema"
    assert data["recommendation"] == action


def _downstream(d, mode, seen, root):
    data = d[mode]
    if data is None:
        return set()
    # Keep the byte-for-byte aggregate and its original Slurm receipt together.
    # The A3 report carries the A1 status digest, not a solver export hash.
    # sources.json links it back to the same three A1 jobs and final exports.
    evidence = root / BASE / "evidence"
    aggregate, source, receipt = mode+".json", mode+"_sources.json", mode+"_receipts.sha256"
    entries = [line.split() for line in (evidence/receipt).read_text().splitlines()]
    assert [name for sha,name in entries] == ["code.txt", "sources.json", "aggregate.json"]
    assert entries[1][0] == _sha(evidence/source) and entries[2][0] == _sha(evidence/aggregate)
    assert data == json.loads((evidence/aggregate).read_text())
    sources = json.loads((evidence/source).read_text())
    assert [s["seed"] for s in sources] == SEEDS
    jobs = [j for j in d["downstream"] if j["mode"] == mode and j["state"] == "COMPLETED"
            and j["parents"] == [s["job"] for s in sources]]
    assert len(jobs) == 1
    job = jobs[0]
    manifest = evidence / f"{job['version']}_{mode}.sha256"
    assert entries[0][0] == _sha(manifest)
    assert len({s["solver"] for s in sources}) == len({s["status"] for s in sources}) == 3
    for s in sources:
        parent = seen[s["job"]]
        assert parent["state"] == "COMPLETED" and parent["saved"] == STEPS
        assert s["solver"] == parent["final"] and _digest(s["solver"]) and _digest(s["status"])
    if mode == "evaluate":
        _evaluate(data, job, sources)
    else:
        code = {name:sha for sha,name in (line.split() for line in manifest.read_text().splitlines())}
        _reader(data, job, sources, code)
        if d["evaluate"] is not None:
            assert sources == json.loads((evidence/"evaluate_sources.json").read_text())
        restores = {r["job"]: r for r in d["restore"]}
        for s, report in zip(sources, data["reports"]):
            if s["job"] in restores:
                assert report["checkpoint_digests"]["5000"] == restores[s["job"]]["sha256"]
    return {BASE+"evidence/"+name for name in (aggregate, source, receipt)}


def validate_transitions(t):
    assert t["order"]==["strict_failure","other_strict_path","reference"]
    for key,n,repeats in [("public",1000,2),("fresh",3072,2),("transfer",8192,4)]:
        cohort = t[key]
        assert cohort["layouts"] == n and len(cohort["seeds"]) == repeats
        for p in cohort["pairs"]:
            m = p["matrix"]
            assert p["total"] == n*repeats and len(p["by_fit"]) == repeats
            for fit in p["by_fit"]:
                assert sum(map(sum,fit)) == n and all(x>=0 for row in fit for x in row)
            assert m == [[sum(fit[i][j] for fit in p["by_fit"]) for j in range(3)] for i in range(3)]
            before,after = (cohort["scores"][p[which]] for which in ("baseline","tested"))
            assert sum(m[2]) == before["exact"] and sum(v[2] for v in m) == after["exact"]
            assert p["net_exact_from_failures"] == m[0][2]-m[2][0]
            assert p["net_exact_from_ties"] == m[1][2]-m[2][1]
            assert p["strict_gain"] == sum(m[0][1:]) and p["strict_loss"] == m[1][0]+m[2][0]
            assert after["strict"]-before["strict"] == p["strict_gain"]-p["strict_loss"]
        for metric,values in cohort.get("reader",{}).items():
            assert values["available"] + values["absent"] == n*repeats
            assert values["returned"] + values["overlooked"] == values["available"]
            assert values["returned"] == cohort["scores"][cohort["pairs"][0]["tested"]][metric]


def validate_normalized(d, root):
    datetime.strptime(d["checked"], "%Y-%m-%d %H:%M:%S")
    assert d["columns"] == ["step", "fit_seconds", "loss", "peak_bytes"]
    assert {j["seed"] for j in d["jobs"]} == set(SEEDS)
    assert d["ties"]["distinct_wall_masks_up_to_rotation_and_reflection"] == 2000
    for part in ("train", "test"):
        assert d["ties"][part] == dict(rows=1000, unique_shortest=0, multiple_shortest=1000,
                                       canonical_matches=1000)
    validate_transitions(d["transitions"])
    files = {"transitions.py", "evidence/transitions.json", "evidence/jobs.json", "evidence/ties.json", "LOCK.md", "CRITIQUE.md",
             "REVISION.md", "revision.py", "test_revision.py", "solver.py", "test_solver.py",
             "benchmark.py", "contrast.py", "follow.py", "follow.slurm", "after.sh",
             "snapshot.py", "tie_audit.py", "submit.sh", "train.slurm"}
    seen = {}
    for j in d["jobs"]:
        assert j["id"].isdigit() and j["id"] not in seen and re.fullmatch("s[0-9]+", j["version"])
        assert j["minutes"] == 540 and j["seconds"] >= 0
        assert j["prior"] is None or seen[j["prior"]]["seed"] == j["seed"]
        assert j["steps"] == (j["points"][-1][0] if j["points"] else 0)
        prev = elapsed = 0
        for step, sec, loss, mem in j["points"]:
            assert prev < step <= 50000 and elapsed <= sec <= j["seconds"] + 120
            assert mem > 0 and math.isfinite(loss)
            prev, elapsed = step, sec
        if j["final"] is not None:
            assert j["steps"] == 50000 and 50000 in j["saved"] and re.fullmatch("[a-f0-9]{64}", j["final"])
        seen[j["id"]] = j
        files.add("evidence/"+j["version"]+".sha256")
    ids = set(seen)
    for follow in d.get("downstream", []):
        assert follow["id"].isdigit() and follow["id"] not in ids and follow["minutes"] == 300
        ids.add(follow["id"])
        assert follow["seconds"] >= 0
        assert re.fullmatch("f[0-9]+",follow["version"]) and follow["mode"] in ("reader","evaluate")
        assert [seen[parent]["seed"] for parent in follow["parents"]] == SEEDS
        files.add(f"evidence/{follow['version']}_{follow['mode']}.sha256")
    if d["restore"]:
        files.add("evidence/restore.json")
        assert sorted(row["seed"] for row in d["restore"]) == SEEDS
        for row in d["restore"]:
            job = seen[row["job"]]
            assert row["seed"]==job["seed"] and row["step"]==5000 and row["step"] in job["saved"]
            assert row["ema_tensors"]==15 and row["updates_performed"]==0 and row["bytes"]>0
            assert re.fullmatch("[a-f0-9]{64}",row["sha256"])
    files.update({"retain.py","SELECTION.md","selection.py","README.md","check_resume.py","paired.py"})
    # Both pre-run documents and submitted code must stay reproducible.
    extras = dict(zip(("backbone.py","adaptive.py","budget.py","reader.py"),
                      ("alternative_descent","live_budget","answer_archive","answer_archive")))
    paths = {BASE+p for p in files}
    for path in sorted(paths):
        if not path.endswith(".sha256"):
            continue
        for entry in (root/path).read_text().splitlines():
            sha, name = entry.split()
            if name == "inputs.txt":
                assert sha == "f92cc2c241b7b9c03d1fce40b40761ece5de22ed86409bdb8252cc2d3c1d0b3b"
                continue
            if path.endswith("/f3_evaluate.sha256"):
                name = {"benchmark.py":"retain.py","unblocked.py":"benchmark.py"}.get(name,name)
            assert name in files or name in extras
            file = "experiments/"+extras[name]+"/"+name if name in extras else BASE+name
            assert hashlib.sha256((root/file).read_bytes()).hexdigest() == sha
            paths.add(file)
    if d.get("available"):
        a = d["available"]
        assert a["seeds"]==SEEDS and a["layouts"]==1000 and a["draws"]==50000
        assert all(_digest(a["outcome_sha"][str(s)]) for s in SEEDS)
        first,chosen = d["evaluate"]["rows"]
        for key in ("exact","strict"):
            m = a["metrics"][key]
            count = sum(m["available_by_seed"])
            assert len(m["available_by_seed"])==3 and math.isclose(count/30,m["available_pct"])
            b = sum(row["counts"][key] for row in chosen["by_seed"])
            assert count-b==m["missed"] and b-sum(row["counts"][key] for row in first["by_seed"])==m["gains"]-m["losses"]
            assert math.isclose(m["delta_pp"],(m["gains"]-m["losses"])/30)
        paths.update({BASE+"availability.py",BASE+"evidence/availability.json"})
    for mode in ("evaluate", "reader"):
        paths.update(_downstream(d, mode, seen, root))
    paths.update(_selectors(root,d))
    return paths
