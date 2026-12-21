"""Audit both original Maze-Hard splits offline. Never import from a training run.

python -B -m experiments.normalized.tie_audit DIRECTORY_CONTAINING_TRAIN_AND_TEST
"""
import argparse
import json
from pathlib import Path

from experiments.maze_transfer import validate

TEST_SHA = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"
OUTPUT = Path(__file__).parent / "evidence" / "ties.json"


def audit(directory):
    """Keep row data, route counts and wall masks in memory only."""
    report = dict(dataset="sapientinc/maze-30x30-hard-1k",
                  revision="549754de3d67eebe57b6b22c7d226b9412d55b07",
                  move_priority="down, left, right, up")
    seen = set()
    for split, expected in (("train", validate.TRAIN_SHA), ("test", TEST_SHA)):
        # Reverse BFS counts all shortest routes. check_route also rejects labels
        # that differ from walking the first distance-decreasing move at each cell.
        summary, masks, _ = validate.audit_file(
            directory / (split + ".csv"), seen, rows=1000, expected_sha=expected)
        report[split] = {k: summary[k] for k in ("rows", "unique_shortest", "multiple_shortest")}
        report[split]["canonical_matches"] = summary["rows"]
        seen.update(masks)
    report["distinct_wall_masks_up_to_rotation_and_reflection"] = len(seen)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    data = audit(parser.parse_args().directory)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(data, indent=2)+"\n")
