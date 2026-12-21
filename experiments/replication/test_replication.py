"""Synthetic recurrence panels and exact reconstruction of launch packages."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from .late import paired, partition
from .stage import stage

HERE = Path(__file__).parent


def test_hits_by_disjoint_origin():
    bank = np.zeros((6, 128), dtype=bool)
    bank[0, [0, 9]] = True
    bank[1, [9, 17, 33]] = True
    bank[2, 23] = True
    bank[3, 39] = True
    bank[4, 24] = True   # A width prefix discrepancy cannot count as a new guess.
    counts, effects = partition(bank)
    assert counts == dict(failed_at_42=5, first_hit_84=1, first_hit_168=1,
                          lost_all_by_168=1, only_depth=1, only_restarts=1, both=1,
                          neither=2, depth=2, restarts=2, lanes_wrong_at_42=47,
                          lanes_recovered_at_168=2, lanes_lost_at_168=1,
                          wide_prefix_hit_changes=2)
    assert effects["equal_work_depth_minus_restarts"].tolist() == [0, 0, 0, -1, 0, 0]
    assert effects["depth_minus_restarts"].tolist() == [0, 0, 1, -1, 0, 0]


def test_common_block_comparison():
    x = np.zeros((2, 32))
    y = np.zeros_like(x)
    x[0, :16], x[1, 16:] = 1, 1
    assert paired(x, y) == dict(change_pp=50., by_fit_pp=[50., 50.], low_pp=None, high_pp=None)
    with pytest.raises(ValueError):
        paired(x, y[:, :-1])
    with pytest.raises(ValueError):
        partition(np.zeros((2, 128)))


@pytest.mark.parametrize("mode, tag", [("replication", "repeat1"), ("recovery", "recover1"),
                                          ("measure", "measure1"), ("frontier", "front1"),
                                          ("revision", "revise1"), ("repair", "repair2")])
def test_packages(tmp_path, mode, tag):
    dest = tmp_path / tag
    stage(dest, mode)
    assert (dest / "hashes.txt").read_bytes() == (HERE / "packages" / f"{tag}.txt").read_bytes()
    for path in [*dest.glob("*.sh"), *dest.glob("*.slurm")]:
        subprocess.run(["bash", "-n", str(path)], check=True)
    with pytest.raises(FileExistsError):
        stage(dest, mode)


def test_native_replay_package(tmp_path):
    from experiments.native_comparison.stage import stage as stage_replay

    dest = tmp_path / "native2"
    stage_replay(dest)
    assert (dest / "hashes.txt").read_bytes() == (HERE / "packages/native2.txt").read_bytes()
    for path in ("native.slurm", "queue_native.sh"):
        subprocess.run(["bash", "-n", str(dest / path)], check=True)


def test_cohort_sources():
    base = HERE.parent / "branch_controls"
    config = json.loads((base / "cohort.json").read_text())
    for k, path in [("generator", HERE/"generate.cpp"), ("selector", HERE/"inputs.py"),
                    ("metadata", base/"evidence/metadata.npz")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == config[k]
    with np.load(base/"evidence/metadata.npz", allow_pickle=False) as rec:
        assert len(set(rec["uids"])) == config["n"] == 16384
        assert hashlib.sha256(b"".join(rec["uids"])).hexdigest() == config["order"]
        for sub, stats in zip(np.split(rec["nodes"], 2), config["strata"], strict=True):
            assert [int(sub.min()), np.median(sub), int(sub.max())] == [
                stats[k] for k in ("min", "median", "max")]
