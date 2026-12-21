"""Check A1 receipts and run one predeclared downstream study, serially by seed.

Use only the original, uninterrupted 50k fits on this automatic path. A
guarded early exit leaves a clear handoff for the existing resume workflow.
A resumed chain needs explicit review, then --fit entries for every link.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

SEEDS = (17,53,107)
STEPS = 50000
TRAIN_SHA = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(folder, seed, driver):
    """The driver, receipt, step, seed and final export must all agree."""
    status = read(folder/"status.json")
    frozen = read(folder/"frozen.json")
    identity = frozen["identity"]
    receipt = {key:value for value,key in
               (line.split() for line in (folder/"receipts.sha256").read_text().splitlines())}
    if not (seed in SEEDS and status["seed"] == identity["seed"] == seed
            and frozen["training_only"] and not frozen["check_only"]
            and frozen["initial_step"] == status["initial_step"] == 0
            and frozen["config"]["eval_interval_steps"] is None
            and frozen["config"]["seed"] == seed
            and identity["train"] == TRAIN_SHA and identity["driver"] == sha(driver)
            and status["completed"] and status["state"] == "completed"
            and status["step"] == status["total_steps"] == STEPS
            and status["frozen_sha"] == receipt["frozen.json"] == sha(folder/"frozen.json")
            and receipt["status.json"] == sha(folder/"status.json")
            and receipt["solver.pth"] == status["solver_sha"] == sha(folder/"solver.pth")):
        raise ValueError(f"unverified or interrupted fit {seed}")
    return dict(job=folder.name, seed=seed, status=receipt["status.json"], solver=receipt["solver.pth"])


def run(mode, jobs, out, test):
    here = Path(__file__).parent.resolve()
    evaluation = mode == "evaluate"
    if (test is not None) != evaluation or len(set(jobs)) != 3:
        raise ValueError("expected three separate solver jobs and the correct split")
    sources = [verify(path, seed, here/"solver.py") for path,seed in zip(jobs,SEEDS,strict=True)]
    if len({s["solver"] for s in sources}) != 3:
        raise ValueError("duplicate final exports")
    with (out/"sources.json").open("x") as f:
        json.dump(sources,f,indent=2)
    reports = []
    for path, ref in zip(jobs,sources,strict=True):
        seed = str(ref["seed"])
        output = out/(out.name+"-"+seed)
        program = here/("benchmark.py" if evaluation else "contrast.py")
        args = (["run","--solver",path/"solver.pth","--solver-sha",ref["solver"],"--test",test]
                if evaluation else ["--fit",path,ref["status"]])
        print("starting",mode,"seed",seed,flush=True)
        subprocess.run([sys.executable,"-Bu",program,*args,"--seed",seed,"--out",output],check=True)
        if evaluation:
            import benchmark
            record = benchmark.verify(output)
            if (record["solver_sha"], record["seed"]) != (ref["solver"],ref["seed"]):
                raise ValueError("wrong fit in evaluation")
        else:
            record = read(output/"report.json")
            if record["status"] != [ref["status"]] or record["seed"] != ref["seed"]:
                raise ValueError("wrong fit in contrast audit")
        reports.append(record)
    if evaluation:
        import benchmark
        result = benchmark.aggregate(reports)
    else:
        import contrast
        result = dict(recommendation=contrast.recommend(reports), reports=reports)
    with (out/"aggregate.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("verified aggregate",mode,sha(out/"aggregate.json"),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("evaluate","reader"),required=True)
    p.add_argument("--jobs",nargs=3,type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--test",type=Path)
    run(**vars(p.parse_args()))
