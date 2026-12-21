"""Checks for a dated, honest original-training snapshot."""
import copy
import hashlib
import json
from pathlib import Path
import statistics
import tempfile

import pytest

from .build import collect, ROOT
from .normalized import BASE, EVALUATION, SEEDS, STEPS, read_normalized, validate_normalized
from experiments.normalized.snapshot import progress


def test_snapshot_independent_and_consistent():
    d = collect()
    n = d["normalized"]
    assert {j["id"] for j in n["jobs"]}.isdisjoint(j["id"] for j in d["jobs"])
    assert "experiments/normalized/LOCK.md" in d["hashes"]
    assert [p["id"] for p in d["plans"][:3]] == ["normalized", "crossmaze", "coherent"]
    for change in (dict(final="a"*64,steps=0,points=[]),dict(minutes=601),dict(steps=-1),
                   dict(points=[[1,1.,float("nan"),1]],steps=1)):
        bad = copy.deepcopy(n)
        bad["jobs"][0].update(change)
        with pytest.raises(AssertionError):
            validate_normalized(bad, ROOT)


def test_progress_omits_raw_text_and_partial_lines():
    with tempfile.TemporaryDirectory() as td:
        log = Path(td)/"test.log"
        assert progress(log, 17) == []
        log.write_text('note\nprogress {"seed":17,"total_steps":50000,"step":1,"fit_seconds":20.5,'
                       '"loss":2.5,"peak_bytes":200,"other":"secret"}\nprogress {"step":')
        assert progress(log, 17) == [[1,20.5,2.5,200]]
        with pytest.raises(AssertionError):
            progress(log, 53)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def snapshot(tmp_path):
    """Tiny synthetic ledger using the real code manifests, without any real scores."""
    project = tmp_path/BASE
    evidence = project/"evidence"
    evidence.mkdir(parents=True)
    for path in (ROOT/BASE).glob("*.py"):
        (project/path.name).symlink_to(path)
    for path in (ROOT/BASE).iterdir():
        if path.suffix in {".md", ".slurm", ".sh"}:
            (project/path.name).symlink_to(path)
    for folder in ("live_budget", "alternative_descent", "answer_archive"):
        (project.parent/folder).symlink_to(ROOT/"experiments"/folder)
    for name in ("s1.sha256","f1_evaluate.sha256","f1_reader.sha256","transitions.json","ties.json"):
        (evidence/name).symlink_to(ROOT/BASE/"evidence"/name)
    jobs = [dict(id=str(100+seed), seed=seed, state="COMPLETED", minutes=540, seconds=8800,
                 steps=50000, points=[[50000,8800,.1,100]], final=f"{seed:064x}",
                 saved=STEPS, version="s1", prior=None) for seed in SEEDS]
    downstream = [dict(id=str(900+i), mode=mode, state="COMPLETED", parents=[j["id"] for j in jobs],
                       seconds=300, minutes=300, version="f1") for i,mode in enumerate(("evaluate","reader"))]
    (evidence/"jobs.json").write_text(json.dumps(dict(jobs=jobs, downstream=downstream,
        checked="2026-12-21 21:00:00",columns=["step","fit_seconds","loss","peak_bytes"])))
    sources = [dict(seed=j["seed"], job=j["id"], status=f"{i:064x}", solver=j["final"])
               for i,j in enumerate(jobs)]
    return tmp_path, sources


def _write(snapshot, mode, result):
    root, sources = snapshot
    evidence = root/BASE/"evidence"
    aggregate, source = evidence/(mode+".json"), evidence/(mode+"_sources.json")
    aggregate.write_text(json.dumps(result))
    source.write_text(json.dumps(sources))
    files = [(evidence/f"f1_{mode}.sha256", "code.txt"), (source, "sources.json"), (aggregate, "aggregate.json")]
    (evidence/(mode+"_receipts.sha256")).write_text("".join(
        f"{_sha(path.read_bytes())}  {name}\n" for path,name in files))
    return read_normalized(root)


def _evaluate(sources):
    fits = [dict(seed=s["seed"], solver_sha=s["solver"], job=f"900-{s['seed']}",
                 sealed_sha=f"{i+500:064x}", environment=dict(gpu="GH200",total_memory=1000))
            for i,s in enumerate(sources)]
    rows = []
    for key,w in (("sample_0",1),("minimum_energy_5",5)):
        base = dict(id=key, n=1000, starts=w, depth=336, total_steps=336*w)
        entries = []
        for i,seed in enumerate(SEEDS):
            counts = dict(exact=800+i, strict=900, shortest=920, valid=950)
            entries.append(dict(**base, seed=seed, seconds=w, ms=w, counts=counts, batch=1000,
                                measurements=int(w>1), peak_bytes=10, extra_bytes=9, peak_reserved_bytes=12,
                                **{k:100.*v/1000 for k,v in counts.items()}))
        values = {k:[e[k] for e in entries] for k in (*counts,"ms","seconds","peak_bytes")}
        rows.append(dict(**base,by_seed=entries, mean={k:statistics.mean(v) for k,v in values.items()},
                         sample_sd={k:statistics.stdev(v) for k,v in values.items()}))
    return dict(task="Maze-Hard", ids=[r["id"] for r in rows], settings=EVALUATION, seeds=SEEDS,
                fits=fits, rows=rows)


def _reader(sources, n):
    manifest = (ROOT/BASE/"evidence/f1_reader.sha256").read_text()
    code = {name:sha for sha,name in (line.split() for line in manifest.splitlines())}
    helpers = {k:code[k] for k in ("adaptive.py","budget.py","backbone.py","reader.py")}
    # The same n layouts have one match at the first time in each earlier panel.
    # At the final checkpoint none of the layouts have a match.
    def panel(count, width=8):
        return dict(layouts=1000, total=1000*width, candidates=width, available=count,
                    unavailable=1000-count, mixed=count, all_correct=0, correct=count)

    def checkpoint(count):
        return dict(layouts=1000, starts=8, times=3, by_time=[panel(count),panel(0),panel(0)],
                    all=panel(count,24), last=panel(0), mixed_at_any_one_time=count,
                    mixed_only_across_times=0, correct_only_before_last=count)

    reports = []
    for s in sources:
        reports.append(dict(seed=s["seed"],status=[s["status"]],sealed="a"*64, training_only=True,
            code=code["contrast.py"],helpers=helpers,train=EVALUATION["train"],environment=dict(gpu="GH200"),
            steps=STEPS,clocks=[42,84,168],rows=1000,batch=16,starts=8,padded_rows=8,
            order="layout,start,time,position", draws="46000000 + 100000*fit_seed + 100*batch",
            total_steps_per_panel=1344,executed_steps=10*1008*1344,elapsed_seconds=21,
            banks={k:dict(sha="e"*64,peak_bytes=2,generation_seconds=1,load_through_save_seconds=2)
                   for k in STEPS},checkpoint_digests={k:f"{k:064x}" for k in STEPS},
            checkpoints=[checkpoint(n)]*9+[checkpoint(0)],mixed_at_every_checkpoint=0,
            final=dict(distinct_layouts=0,mixed_panels=0,effective_layouts=0,layouts_by_mixed_count=[1000,0]),
            mixture=dict(distinct_layouts=n,mixed_panels=9*n,effective_layouts=n,
                         layouts_by_mixed_count=[1000-n]+[0]*8+[n,0])))
    return dict(reports=reports, recommendation="uniform_ten_ema" if n >= 250 else "out_of_fold")


def test_optional_aggregates_and_receipts(snapshot):
    root, sources = snapshot
    pending = read_normalized(root)
    assert pending["evaluate"] is pending["reader"] is None
    validate_normalized(pending, root)
    data = _write(snapshot, "evaluate", _evaluate(sources))
    assert data["reader"] is None
    validate_normalized(data, root)
    data = _write(snapshot, "reader", _reader(sources, 250))
    paths = validate_normalized(data, root)
    for mode in ("reader","evaluate"):
        for suffix in (".json","_sources.json","_receipts.sha256"):
            path = BASE+"evidence/"+mode+suffix
            assert path in paths
            file = root/path
            original = file.read_bytes()
            file.write_bytes(original.replace(b"code.txt",b"bogus.txt") if suffix.endswith("sha256")
                             else original+b" ")
            with pytest.raises(AssertionError):
                validate_normalized(read_normalized(root), root)
            file.write_bytes(original)


def test_retention_recipe_and_unmodified_driver_both_verified(snapshot):
    root, sources = snapshot
    evidence = root/BASE/"evidence"
    manifest = evidence/"f3_evaluate.sha256"
    manifest.symlink_to(ROOT/BASE/"evidence"/manifest.name)
    data = _write(snapshot,"evaluate",_evaluate(sources))
    data["downstream"][0]["version"] = "f3"
    (evidence/"jobs.json").write_text(json.dumps({key:data[key] for key in
        ("jobs","downstream","checked","columns")}))
    receipt = evidence/"evaluate_receipts.sha256"

    def update():
        text = receipt.read_text().splitlines()
        text[0] = _sha(manifest.read_bytes())+"  code.txt"
        text[-1] = _sha((evidence/"evaluate.json").read_bytes())+"  aggregate.json"
        receipt.write_text("\n".join(text)+"\n")
        return validate_normalized(read_normalized(root),root)

    with pytest.raises(AssertionError):
        update()
    result = copy.deepcopy(data["evaluate"])
    result["settings"]["retained_moves"] = 2
    (evidence/"evaluate.json").write_text(json.dumps(result))
    paths = update()
    assert BASE+"retain.py" in paths and BASE+"benchmark.py" in paths


def test_evaluate_rejects_bad_lineage_statistics_and_cost(snapshot):
    root, sources = snapshot
    for path, key, wrong in [
        (["fits",0],"job","901-17"), (["fits",2],"solver_sha","f"*64), (["settings"],"segments",8),
        (["rows",0,"by_seed",0],"seed",53), (["rows",0,"by_seed",0,"counts"],"exact",1),
        (["rows",0,"by_seed",1],"ms",2), (["rows",1],"total_steps",336),
        (["rows",1,"sample_sd"],"exact",0), (["rows",1,"mean"],"valid",0)]:
        bad = copy.deepcopy(_evaluate(sources))
        target = bad
        for k in path:
            target = target[k]
        target[key] = wrong
        with pytest.raises(AssertionError):
            validate_normalized(_write(snapshot, "evaluate", bad), root)


def test_reader_rejects_bad_lineage_panels_and_recommendation(snapshot):
    root, sources = snapshot
    validate_normalized(_write(snapshot, "reader", _reader(sources, 249)), root)
    for path, key, wrong in [
        ([],"status",["e"*64]), ([],"training_only",False), ([],"executed_steps",10*1000*1344),
        ([],"clocks",[21,42,84]), (["checkpoints",0,"all"],"correct",0),
        (["mixture"],"effective_layouts",1000), (["banks",5000],"generation_seconds",4)]:
        result = _reader(sources, 250)
        target = result["reports"][0]
        for k in path:
            target = target[k]
        target[key] = wrong
        with pytest.raises(AssertionError):
            validate_normalized(_write(snapshot, "reader", result), root)
    result = _reader(sources, 250)
    result["recommendation"] = "final_ema"
    with pytest.raises(AssertionError):
        validate_normalized(_write(snapshot, "reader", result), root)


def test_receipts_must_use_same_fits_and_authenticated_first_checkpoint(snapshot):
    root, sources = snapshot
    data = _write(snapshot, "reader", _reader(sources, 250))
    data["restore"] = [dict(job=s["job"], seed=s["seed"], step=5000, sha256=f"{5000:064x}",
                            bytes=100, ema_tensors=15, updates_performed=0) for s in sources]
    validate_normalized(data, root)
    data["restore"][0]["sha256"] = "b"*64
    with pytest.raises(AssertionError):
        validate_normalized(data, root)
    sources[2]["status"] = "c"*64
    with pytest.raises(AssertionError):
        validate_normalized(_write(snapshot, "evaluate", _evaluate(sources)), root)


def test_reader_stages_verify_completed_output_and_comparison():
    d = read_normalized(ROOT)
    if d["selector"]:
        paths = validate_normalized(d,ROOT)
        assert BASE+"evidence/selector.json" in paths
        altered = copy.deepcopy(d)
        altered["selector"]["fits"][0]["reserved"]["exact"] += 1
        with pytest.raises(AssertionError):
            validate_normalized(altered,ROOT)
    if d["score"]:
        paths = validate_normalized(d,ROOT)
        assert BASE+"evidence/score.json" in paths
        for key in ("gains","losses"):
            altered = copy.deepcopy(d)
            altered["score"]["metrics"]["exact"][key] += 1
            with pytest.raises(AssertionError):
                validate_normalized(altered,ROOT)
        altered = copy.deepcopy(d)
        altered["score"]["passes"] = not d["score"]["passes"]
        with pytest.raises(AssertionError):
            validate_normalized(altered,ROOT)
