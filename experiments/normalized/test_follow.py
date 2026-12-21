"""Check the A1 → A2/A3 boundary on dummy files, without an accelerator or model."""
import json
from pathlib import Path
import subprocess
import pytest
from .follow import verify, sha, run, TRAIN_SHA


def record(root):
    driver = root/"solver.py"
    driver.write_text("test driver")
    def write(name, data):
        (root/name).write_text(json.dumps(data))
        return sha(root/name)
    identity = dict(train=TRAIN_SHA, seed=17, driver=sha(driver))
    frozen_sha = write("frozen.json", dict(training_only=True,check_only=False,
                       initial_step=0, identity=identity, config=dict(seed=17,eval_interval_steps=None)))
    solver_sha = write("solver.pth", {})
    status_sha = write("status.json", dict(completed=True,seed=17,state="completed",step=50000,
                        total_steps=50000,initial_step=0,frozen_sha=frozen_sha,solver_sha=solver_sha))
    (root/"receipts.sha256").write_text(f"{solver_sha}  solver.pth\n{status_sha}  status.json\n"
                                       f"{frozen_sha}  frozen.json\n")
    return driver


@pytest.mark.parametrize("name",["status.json","solver.pth","frozen.json","solver.py"])
def test_verify(tmp_path,name):
    driver = record(tmp_path)
    assert verify(tmp_path,17,driver)["solver"] == sha(tmp_path/"solver.pth")
    with pytest.raises(ValueError):
        verify(tmp_path,53,driver)
    (tmp_path/name).write_text((tmp_path/name).read_text()+" ")
    with pytest.raises(ValueError):
        verify(tmp_path,17,driver)


def test_train_test_separation_and_shell():
    paths = [Path(str(i)) for i in range(3)]
    with pytest.raises(ValueError):
        run("reader",paths,Path("."),Path("test.csv"))
    with pytest.raises(ValueError):
        run("evaluate",paths,Path("."),None)
    for name in ("after.sh","submit.sh","train.slurm","follow.slurm"):
        subprocess.run(["bash","-n",Path(__file__).with_name(name)],check=True)
