"""Fresh originals for timed comparisons, disjoint from the depth study."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.adaptive_clues.feasibility import select
from experiments.parallel_hypotheses_worlds.generate import sha
from experiments.proof_by_cases.audit import certify


def main():
    parser = argparse.ArgumentParser()
    for name in ("private", "matched", "enumerator", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.membership = args.matched / "cohort.json"
    args.training = args.matched / "residual/train.npz"
    args.source = args.private / "ph5-source.part"
    args.exclude = [args.private / name for name in
                    ("ph8-sudoku.npz", "ph8b-fresh.npz", "ph8c-clock.npz")]
    previous = Path(__file__).parents[1] / "conditional_response/cohort.json"
    allocation = Path(__file__).parents[1] / "continuation_value/cohort.json"
    old = Path(__file__).parents[1]/"workspace_synthesis/cohort.json"
    newest = old.with_name("confirmation.json")
    excluded = set(json.loads(newest.read_text())["ids"]) | set(json.loads(old.read_text())["ids"]) | set(json.loads(previous.read_text())["ids"]) | set(json.loads(allocation.read_text())["ids"])
    for path in (Path(__file__).parents[1] / "adaptive_clues/feasibility.json",
                 args.private / "proof-cases-final.json", args.private / "conditional-memory.json"):
        report = json.loads(path.read_text())
        excluded.update(row["id"] for row in report["rows"])
        excluded.update(report.get("fit_ids", []))
        excluded.update(report.get("calibration_ids", []))
    before = Path(__file__).parents[1]/"adaptive_depth/cohort.json"
    recent = before.with_name("replication.json")
    excluded.update(json.loads(recent.read_text())["ids"])
    excluded.update(json.loads(before.read_text())["ids"])
    rows = select(args, salt="clocked-trials/v1/", excluded_originals=sorted(excluded), count=4096)
    assert len(rows)==4096, len(rows)
    certify(args.enumerator, rows, node_limit=3_000_000)
    ids, boards, answers, families = zip(*rows)
    assert len(set(ids)) == 4096
    assert min(x.count(0) for x in boards) >= 17
    np.savez_compressed(args.out, x=np.array(boards, np.uint8)+1,
                        y=np.array(answers, np.uint8)+1, ids=np.array(ids),
                        family=np.array(families))
    metadata = dict(replication=sha(recent),adaptive=sha(before), source=sha(args.source), membership=sha(args.membership), previous=sha(previous), allocation=sha(allocation), development=sha(old), latest=sha(newest),
                    matched=sha(args.training), excluded=[sha(f) for f in args.exclude],
                    held_sha=sha(args.out), families=Counter(families), ids=ids,
                    enumerator=sha(args.enumerator), generator=sha(Path(__file__)))
    Path(__file__).with_name("cohort.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(metadata["families"], metadata["held_sha"])


if __name__ == "__main__":
    main()
