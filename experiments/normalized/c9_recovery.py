"""Reproduce the working paper's hindsight analysis of C9 without loading a model.

Pass the directory containing receipts.sha256 and the nine grade-{seed}-{draw}.npz
files from C9 job 9870774. Only per-attempt correctness flags enter the analysis.
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import c9_audit as audit
else:
    import c9_audit as audit


def require(ok):
    if not ok:
        raise ValueError("unverified C9 recovery replay")


def read_grades(folder):
    source = Path(__file__).parent / "evidence/c9_results.json"
    manifest = folder / "receipts.sha256"
    require(audit.sha(manifest) == audit.RECEIPTS and audit.sha(source) == audit.AGG)
    files = {f: h for h, f in map(str.split, manifest.read_text().splitlines())}
    result = json.loads(source.read_text())
    run = result["deployment"]
    require(files["aggregate.json"] == audit.AGG and run["job"] == audit.JOB
            and result["metrics"] == ["exact", "strict", "shortest"]
            and result["seeds"] == [17, 53, 107] and run["depth"] == 42)
    records = {(r["name"], r["repeat"]): r for r in run["records"]}
    solvers = []
    for i, seed in enumerate(audit.SEEDS):
        draws = []
        for r in range(3):
            meta = records[seed, r]
            partner = [result["seeds"][(i + shift) % 3] for shift in (1, -1)]
            require(meta["timing"]["donors"] == partner)
            idx = [meta["policies"].index(k) for k in ("original", "next", "previous")]
            path = folder / f"grade-{seed}-{r}.npz"
            require(audit.sha(path) == files[path.name])
            with np.load(path, allow_pickle=False) as data:
                row = data["flags"][:, idx]
            require(row.shape == (1000, 3, 8, 3) and row.dtype == np.bool_
                    and not (row[..., :-1] & ~row[..., 1:]).any()
                    and (row[:, :, :4] == row[:, :1, :4]).all())
            draws.append(row)
        flags = np.stack(draws)
        expected = result["by_seed"][seed]
        for name, pos in (("original", slice(0, 1)), ("ensemble", slice(1, 3))):
            counts = flags[:, :, pos].any(axis=3).sum(axis=(0, 1, 2))
            require(counts.tolist() == expected[name]["correct"]["available"])
        solvers.append(flags)
    return np.stack(solvers)


def describe(flags):
    # Axes are solver, draw, maze, policy, slot and metric.
    native = flags[:, :, :, 0, :, 1]
    fresh = np.roll(native, -1, axis=1)
    missed = ~native.any(axis=-1)
    exact_missed = ~flags[:, :, :, 0, :, 0].any(axis=-1)

    def individual(mask):
        return dict(failures=int(mask.sum()), recovered=int((fresh & mask).sum()))

    def groups(answers):
        hits = missed & answers.any(axis=-1)
        return dict(attempts=answers.shape[-1], recovered=int(hits.sum()),
                    by_seed=hits.sum(axis=(1, 2)).tolist())

    return dict(job=audit.JOB, receipts=audit.RECEIPTS, exploratory=True,
                seeds=list(map(int, audit.SEEDS)), metric="strict", steps_per_attempt=42,
                groups=missed.size, attempts=native.size, missed=int(missed.sum()),
                missed_by_seed=missed.sum(axis=(1, 2)).tolist(),
                distinct_mazes_missed=int(missed.any(axis=(0, 1)).sum()),
                solver_maze_pairs_missing_all_draws=int(missed.all(axis=1).sum()),
                no_reference=int(exact_missed.sum()),
                alternative_valid=int((exact_missed & ~missed).sum()),
                same_slot_next_draw=dict(all=individual(~native),
                    another_solved=individual(~native & ~missed[..., None]),
                    all_failed=individual(~native & missed[..., None])),
                all_failed=dict(next_draw_first_four=groups(fresh[..., :4]),
                    next_draw_last_four=groups(fresh[..., 4:]), next_draw_eight=groups(fresh),
                    next_solver=groups(flags[:, :, :, 1, 4:, 1]),
                    previous_solver=groups(flags[:, :, :, 2, 4:, 1])),
                notes=["Draws and solver identities cycle in order. Each group uses eight starts.",
                       "The other solvers rerun slots 5 to 8 at the original noise.",
                       "Eligibility is known in hindsight. Resampling and steering are different interventions."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(describe(read_grades(cli.parse_args().folder)), indent=2, allow_nan=False))
