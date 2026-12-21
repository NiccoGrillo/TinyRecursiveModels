"""Open the frozen A3 training panels from reader job 9774300.

Stage this module alone with NumPy. The two job digests are recorded in
evidence/reader_receipts.sha256. The training array hashes match solver.BUILT.
No solver weights, test files or route checker are used here.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np


AGGREGATE_SHA = "647c0a9606648c9e0f16babc35d16c0eade38127477ff49e1e4517e882293b7e"
SOURCES_SHA = "42768b0967c6dcfc8f7cd42b355b69a67189b9fb23bf1398c09ebfb289ee5e05"
TRAIN_SHA = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"
INPUTS_SHA = "7a18d70e57ac0770ef392d1976a6c23b51f4acbff763bb1ef7c724a21b41dec4"
LABELS_SHA = "e9befbd171a2386da9218a940102df9c96a3401a7bd16c7cab107be16c1eeee8"
SOLVER_JOBS = {17: "9772335", 53: "9772336", 107: "9772337"}
STEPS = tuple(range(5000, 50001, 5000))
CLOCKS = (42, 84, 168)
ROWS, STARTS, CELLS = 1000, 8, 900


def _verified(path, digest):
    """Hash and deserialize the same bytes, even if a job directory changes."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _report(root, seed):
    if seed not in SOLVER_JOBS:
        raise ValueError("expected an A1 seed")
    audit = json.loads(_verified(root/"aggregate.json", AGGREGATE_SHA))
    sources = json.loads(_verified(root/"sources.json", SOURCES_SHA))
    if (audit["recommendation"] != "uniform_ten_ema"
            or [r["seed"] for r in audit["reports"]] != list(SOLVER_JOBS)
            or [s["seed"] for s in sources] != list(SOLVER_JOBS)):
        raise ValueError("wrong training audit or fit order")
    index = list(SOLVER_JOBS).index(seed)
    report, source = audit["reports"][index], sources[index]
    directory = root/f"9774300-{seed}"
    sealed = json.loads(_verified(directory/"sealed.json", report["sealed"]))
    frozen = json.loads(_verified(directory/"frozen.json", sealed["frozen"]))
    if (frozen["seed"] != seed or source["job"] != SOLVER_JOBS[seed]
            or frozen["status"] != [source["status"]] or frozen["training_only"] is not True
            or frozen["train"] != TRAIN_SHA or frozen["order"] != "layout,start,time,position"
            or (frozen["rows"], frozen["starts"]) != (ROWS, STARTS)
            or tuple(frozen["steps"]) != STEPS or tuple(frozen["clocks"]) != CLOCKS
            or set(frozen["checkpoint_digests"]) != set(map(str, STEPS))
            or any(report[k] != v for k,v in frozen.items())
            or sealed["banks"] != report["banks"] or set(sealed["banks"]) != set(map(str, STEPS))
            or len(report["checkpoints"]) != len(STEPS)):
        raise ValueError("panel provenance or schedule differs from the training audit")
    return directory, report


def _tokens(path, digest, maximum):
    a = np.load(io.BytesIO(_verified(path, digest)), allow_pickle=False)
    if a.dtype != np.uint8 or a.shape != (ROWS, CELLS) or a.min() < 1 or a.max() > maximum:
        raise ValueError(f"invalid training tokens in {path.name}")
    return a


def _check_matches(grids, reference, checkpoint):
    # Independently replay the reference-match counts at each clock. This
    # catches alignment mistakes after loading otherwise authentic files.
    exact = (grids == reference[:, None, None, :]).all(-1)
    if len(checkpoint["by_time"]) != len(CLOCKS):
        raise ValueError("incomplete clock counts")
    for t, panel in enumerate(checkpoint["by_time"]):
        counts = exact[:, :, t].sum(1)
        if (counts.sum() != panel["correct"] or (counts > 0).sum() != panel["available"]
                or ((counts > 0) & (counts < STARTS)).sum() != panel["mixed"]):
            raise ValueError(f"training matches disagree at clock {CLOCKS[t]}")


def load_training(reader_root: Path, train_root: Path, seed: int):
    """Return inputs, references, grids and energy in original layout order.

    reader_root is reader/jobs/9774300. train_root is the A1 arrays/train
    directory. Each map has 900 tokens. Panels use [checkpoint, layout, start,
    clock, position], with the final axis absent from energy. Indexing the first
    two axes with paired index arrays gives the native selection.Selector inputs.
    """
    directory, report = _report(Path(reader_root), seed)
    train = Path(train_root)
    x = _tokens(train/"all__inputs.npy", INPUTS_SHA, 4)
    reference = _tokens(train/"all__labels.npy", LABELS_SHA, 5)
    shape = (len(STEPS), ROWS, STARTS, len(CLOCKS))
    grids = np.empty((*shape, CELLS), dtype=np.uint8)
    energy = np.empty(shape, dtype=np.float32)
    # Do not iterate over JSON keys or file names, which may sort lexically.
    for i, step in enumerate(STEPS):
        data = _verified(directory/f"bank_{step}.npz", report["banks"][str(step)]["sha"])
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            if sorted(archive.files) != ["energy", "grids"]:
                raise ValueError(f"unexpected bank fields at step {step}")
            g, e = archive["grids"], archive["energy"]
        if (g.shape != grids.shape[1:] or g.dtype != np.uint8 or g.max() > 5
                or e.shape != energy.shape[1:] or e.dtype != np.float32 or not np.isfinite(e).all()):
            raise ValueError(f"invalid training proposals at step {step}")
        grids[i], energy[i] = g, e
        _check_matches(grids[i], reference, report["checkpoints"][i])
    return x, reference, grids, energy
