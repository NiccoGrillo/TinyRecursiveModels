"""Receipt, package and launcher checks. No model or evaluation data required."""
import ast
import json
import os
import subprocess

import pytest

from . import stage
from . import training_report as r


def test_training_bundle(tmp_path):
    p = tmp_path/"budget1"
    stage.stage(p)
    manifest, code = stage.package()
    assert manifest == (p/"hashes.txt").read_bytes()
    assert r.sha(p/"hashes.txt") == stage.PACKAGE_SHA
    assert {k for k, v in code.items() if v != r.old.code()[k]} == {
        "LOCK.md", "run.slurm", "revision.py", "revise.py"}
    assert not any("eval" in f.name or "test" in f.name for f in p.iterdir())
    for source in p.glob("*.py"):
        compile(source.read_text(), str(source), "exec")
    driver = (p/"revise.py").read_text()
    assert "run.parents[1]/\"audit\"/args[0]" in driver
    assert "if t == STEPS:\n            fitted =" in driver
    assert "if t == 8000:" in driver and "prefix_sha=prefix_sha" in driver
    for arms in stage.originals().values():
        assert arms["paired"]["schedule"] == arms["private"]["schedule"]
        assert arms["paired"]["schedule"] in driver

    def routines(file):
        return [ast.dump(t) for t in ast.parse(file.read_text()).body
                if isinstance(t, (ast.FunctionDef, ast.ClassDef))]

    assert routines(p/"revision.py") == routines(r.old.HERE/"revision.py")
    with pytest.raises(FileExistsError):
        stage.stage(p)
    with pytest.raises(ValueError, match="source drift"):
        stage.substitute(p/"revise.py", "def never_before()", "invalid")


def test_synthetic_launcher(tmp_path):
    """Replace Slurm, Apptainer and hash tools with local stubs in this process only."""
    p = tmp_path/"src/budget1"
    stage.stage(p)
    for folder in ("jobs", "bin", "readers", "pg/data", "pg/jobs/9702898", "pg/jobs/9702899"):
        (tmp_path/folder).mkdir(parents=True)
    for item in ("pg/jobs/9702898/done.json", "pg/jobs/9702899/done.json", "readers/17_no_energy_9600.pt",
                 "readers/53_no_energy_9600.pt", "container.sif"):
        (tmp_path/item).write_text("stub")
    stubs = {
        "sha256sum": "exit 0",
        "scontrol": "echo job",
        "squeue": 'if [[ -n ${FULL:-} ]]; then printf "x\\n%.0s" {1..5}; fi',
        "sbatch": """
[[ $2 == --time=60 ]] || exit 7
for arg in "$@"; do
    if [[ $arg == "$DEST/run.slurm" ]]; then
        SLURM_JOB_ID=111 bash "$arg" "$2" "$3" >&2
        echo '111;cluster'
        exit 0
    fi
    shift
done
exit 9""",
        "srun": """
while [[ $1 != revise.py ]]; do shift; done
[[ $2 == "$PG/data" && $4 == "$PG/jobs/9702898" && $5 == "$ROOT/readers" && $7 == 17 ]] || exit 7
run=$3
echo ok > "$run/environment.json"
if [[ $6 == audit ]]; then
    [[ $# == 7 && $run == "$ROOT/jobs/111/audit/111" ]] || exit 7
    echo ok > "$run/audit.json"
else
    [[ $6 == train && $8 == 111 && $run == "$ROOT/jobs/111/$9/111" ]] || exit 7
    test -s "$ROOT/jobs/111/audit/111/audit.json"
    if [[ $9 == private ]]; then test -s "$ROOT/jobs/111/paired/111/done.json"; fi
    for f in config.json done.json train.jsonl ema_16000.pt; do echo ok > "$run/$f"; done
fi""",
    }
    for name, shell in stubs.items():
        tool = tmp_path/"bin"/name
        tool.write_text("#!/usr/bin/env bash\nset -euo pipefail\n"+shell+"\n")
        tool.chmod(0o700)

    def invoke(seed="17", cache="9702898", full=""):
        env = dict(os.environ, PATH=str(tmp_path/"bin")+os.pathsep+os.environ["PATH"],
                   PH_SIF=str(tmp_path/"container.sif"), PG=str(tmp_path/"pg"), FULL=full)
        return subprocess.run(["bash", str(p/"submit.sh"), "budget1", "both", seed, cache],
                              cwd=tmp_path, env=env, capture_output=True, text=True)

    # macOS bash 3.2 ignores errexit on [[...]]. Test that shell guard on modern Bash.
    if subprocess.run(["bash", "-c", 'exit "${BASH_VERSINFO[0]}"']).returncode >= 4:
        assert invoke("53").returncode != 0
        assert not (tmp_path/"jobs/111").exists()
    assert invoke(full="yes").returncode == 4
    (tmp_path/"pg/data/test.csv").touch()
    assert invoke().returncode != 0
    (tmp_path/"pg/data/test.csv").unlink()
    result = invoke()
    assert result.returncode == 0, result.stderr
    assert (tmp_path/"src/requests.txt").read_text() == "111 budget1 60 both 17 9702898\n"
    assert (tmp_path/"jobs/111/code.txt").read_bytes() == stage.package()[0]
    assert (tmp_path/"jobs/111/private/111/ema_16000.pt").is_file()
    assert invoke().returncode == 3


def write_json(path, value):
    path.write_text(json.dumps(value)+"\n")


def ledger(root, extra=""):
    (root/"jobs.txt").write_text("111 budget1 60 both 17 9702898\n222 budget1 60 both 53 9702899\n"+extra)
    (root/"allocation.psv").write_text("JobIDRaw|State|ExitCode|ElapsedRaw|TimelimitRaw|AllocTRES\n"
                                      "111|COMPLETED|0:0|940|60|gres/gpu=1\n"
                                      "222|COMPLETED|0:0|980|60|gres/gpu=1\n")


def test_accounting_excludes_unfinished(tmp_path):
    ledger(tmp_path)
    path = tmp_path/"allocation.psv"
    path.write_text(path.read_text().replace("COMPLETED", "FAILED", 1).replace("COMPLETED", "RUNNING"))
    partial = r.training(tmp_path, complete=False)
    assert not partial["complete"] and not partial["fits"] and partial["accounting"]["elapsed_gpu_seconds"] == 1920
    with pytest.raises(ValueError, match="incomplete training"):
        r.training(tmp_path)
    ledger(tmp_path, "333 budget1 60 both 17 9702898\n")
    with path.open("a") as out:
        print("333|COMPLETED|0:0|940|60|gres/gpu=1", file=out)
    with pytest.raises(ValueError, match="duplicate completed"):
        r.ledger(tmp_path)
    ledger(tmp_path)
    path.write_text(path.read_text().replace("gres/gpu=1", "gres/gpu=2"))
    with pytest.raises(ValueError, match="GPU count"):
        r.ledger(tmp_path)


def synthetic_fits(root):
    """Expand only old CPU-readable training fixtures to exercise every acceptance check."""
    ledger(root)
    manifest, code = stage.package()
    pinned = stage.originals()
    for seed, job in ((17, "111"), (53, "222")):
        top = root/"jobs"/job
        prior = pinned[str(seed)]
        for phase in ("audit", "paired", "private"):
            target = top/phase/job
            target.mkdir(parents=True)
            write_json(target/"environment.json", {"gpu": "GH200", "seed": seed})
        (top/"code.txt").write_bytes(manifest)
        audit_file = top/"audit"/job/"audit.json"
        audit = r.read(r.old.EVIDENCE/"jobs"/prior["paired"]["audit"]/"audit.json")
        audit["identity"]["code"] = code
        audit["estimated_update_hours"] *= 2
        write_json(audit_file, audit)
        for arm in r.ARMS:
            dest = top/arm/job
            source = r.old.EVIDENCE/"jobs"/prior[arm]["job"]
            done = r.read(source/"done.json")
            done["config"].update(steps=16000, audit=job, audit_sha=r.sha(audit_file), identity=audit["identity"])
            done.update(steps=16000, prefix_sha=done["schedule_sha"], schedule_sha="a"*64,
                        ema_sha=("e" if arm == "paired" else "d")*64, seconds=394)
            rows = r.logs(source)
            for t in range(8100, 16001, 100):
                row = dict(rows[-1], step=t, draws=t*8, seconds=320+(t-8000)/500, max_reuse=rows[-1]["max_reuse"]+1)
                if t in r.CHECKS:
                    done["development"][str(t)] = done["development"]["8000"]
                    row.update(done["development"][str(t)])
                else:
                    row.pop("dev", None)
                    row.pop("reserved", None)
                rows.append(row)
            (dest/"train.jsonl").write_text("".join(json.dumps(v)+"\n" for v in rows))
            write_json(dest/"config.json", done["config"])
            write_json(dest/"done.json", done)


def test_paired_training_receipts(tmp_path):
    synthetic_fits(tmp_path)
    result = r.training(tmp_path)
    assert result["complete"] and result["accounting"]["elapsed_gpu_seconds"] == 1920
    for seed in ("17", "53"):
        for arm in r.ARMS:
            fit = result["fits"][seed][arm]
            assert fit["prefix"] == result["originals"][seed][arm]["schedule"]
            assert fit["draws"] == 128000 and list(fit["checks"]) == list(map(str, r.CHECKS))
    target = tmp_path/"jobs/111/private/111"
    receipt = target/"done.json"
    original = r.read(receipt)
    for field, failure in (("schedule_sha", "arm schedules"), ("prefix_sha", "schedule prefix")):
        write_json(receipt, dict(original, **{field: "c"*64}))
        with pytest.raises(ValueError, match=failure):
            r.training(tmp_path)
    write_json(receipt, original)
    log = target/"train.jsonl"
    rows = r.logs(target)
    rows[0]["target_rate"] += .001
    log.write_text("".join(json.dumps(v)+"\n" for v in rows))
    with pytest.raises(ValueError, match="early exposures"):
        r.training(tmp_path)
    (target/"config.json").write_text("{}")
    with pytest.raises(ValueError, match="configuration mismatch"):
        r.training(tmp_path)
    (target.parents[1]/"code.txt").write_text("drift")
    with pytest.raises(ValueError, match="unregistered training source"):
        r.training(tmp_path)
