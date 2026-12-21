"""Recompute all official Maze scores, paired outcomes and timing summaries offline."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import editor, maze, maze_stage
from .maze import require


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def expected():
    native = Path(__file__).resolve().parents[1] / "native_comparison/evidence/jobs/9723358"
    originals = {str(seed): read(native / str(seed) / "score.json") for seed in maze.SEEDS}
    reference = read(native / "released17/score.json")
    fields = dict(task="Maze", dataset="Maze-Hard", dataset_id=maze.DATASET, n=maze.N,
                  batch=maze.BATCH, padded=8, table=maze.TEST, primary="exact", test_split_reused=True,
                  seeds=list(maze.SEEDS), streams={str(k): v for k, v in maze.STREAMS.items()},
                  public_sha=reference["solver_sha"], fit=reference["fit"], fit_sha=reference["fit_sha"],
                  reader_sha=reference["ema"], forecast_sha=maze.paths.POLICY, scorer=reference["scorer"],
                  continued_sha={k: v["solver_sha"] for k, v in originals.items()},
                  solver_source=maze.ENERGY, columns=[*maze.IDS, maze.FIRST],
                  paired_methods=[list(pair) for pair in maze.PAIRS],
                  rules=[maze.cost(m) for m in maze.METHODS])
    return fields


def editor_expected():
    from .editor_stage import stage
    fields = expected()
    for key in ("fit", "fit_sha", "forecast_sha"):
        fields.pop(key)
    with TemporaryDirectory() as work:
        source = Path(work)/"editor"
        stage(source)
        codes = {p.name: digest(p) for p in source.iterdir() if p.suffix in (".py", ".json")}
        fields.update(fits=read(source/"editor_fits.json"), columns=list(editor.IDS),
                      paired_methods=[list(pair) for pair in editor.PAIRS],
                      rules=[editor.specification(k) for k in editor.IDS],
                      parity="first eight original answers identical across all methods on all rows")
    # Reader checkpoint hashes are independently recorded with both prior fit configurations.
    ref = Path(__file__).resolve().parents[1] / "answer_revision/evidence/jobs"
    fields["reader_sha"] = {
        s: read(ref/fits["private_8000"]["job"]/"config.json")["identity"]["reader"]
        for s, fits in fields["fits"].items()
    }
    return fields, codes


def verify(folder):
    folder = Path(folder)
    report = read(folder/"score.json")
    seal = read(folder/"sealed.json")
    require(digest(folder/"sealed.json") == report["sealed_sha"], "changed seal")
    require(digest(folder/"timing.json") == report["timing_sha"]
            and digest(folder/"outcomes.npz") == report["outcomes_sha"], "changed timing or flags")
    require(seal["job"].isdecimal() and all(report[key] == value for key, value in seal.items()),
            "report differs from sealed run")
    if seal["columns"] == list(editor.IDS):
        driver = editor
        fields, codes = editor_expected()
    else:
        driver = maze
        fields = expected()
        codes = {name: digest(source) for name, source in maze_stage.sources().items()
                 if name.endswith((".py", ".json"))}
    for key, value in fields.items():
        require(seal[key] == value, f"unrecognized {key}")
    for name, sha in codes.items():
        require(seal["code"][name] == sha, f"source mismatch {name}")
    env = read(folder/"environment.json")
    require(env == report["environment"] and "GH200" in env["gpu"]
            and env["seed"] == maze.START, "unexpected device or seed")
    cfg = report["config"]
    require(cfg["cycles"] == 21 and cfg["step_size"] == 250 and cfg["training_noise_scale"] == .4
            and cfg["forward_dtype"] == "bfloat16" and cfg["init_std"] == 1, "wrong solver config")
    timing = {int(k): v for k, v in read(folder/"timing.json").items()}
    require(set(timing) == set(maze.SEEDS), "missing seed")
    for seed, methods in timing.items():
        require(set(methods) == set(driver.IDS), "missing timing arm")
        for blocks in methods.values():
            for i, block in enumerate(blocks):
                require(block["draw"] == maze.STREAMS[seed] + 100*i
                        and 0 <= block["extra_bytes"] <= block["peak_bytes"], "batch mismatch")
    with np.load(folder/"outcomes.npz", allow_pickle=False) as archive:
        require(set(archive.files) == set(maze.METRICS), "unexpected outcomes file")
        data = driver.summarize(dict(archive), timing)
    for key, value in data.items():
        require(value == report[key], f"recomputed {key} mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = verify(parser.parse_args().folder)
    print("verified job", result["job"], len(result["rows"]), "methods", result["n"], "puzzles")
