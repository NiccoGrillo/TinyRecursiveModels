"""Prepare the fixed C3 generated Maze evaluation, without model inputs.

Run from the repository root with
    python3 -B -m experiments.cooperative.fresh ../ph-energy/cooperative/c3-eval
Only questions.bin and fresh.json belong on inference workers. Reserve test.csv
for post-seal grading. Pass --verify to check all three completed files.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

from experiments.maze_transfer import validate as audit
from experiments.robustness import maze_generate as maze


COUNT, SEED, BATCH = 32768, 62092117, 16
FITS = (17, 53)
CHALLENGE = "robustness/mz1/challenge.csv"
CHALLENGE_SHA = "2f8b377a41bb4cfe9c7045b8f539493da3620900a45ad7eb2b4d311c5c943243"
PILOT_SHA = "e5f2f993fa3a3a1602c5e167b046c8fa0b0cbaa74998c56735b6e3fa818ef694"
PREVIOUS_MASKS = 291864
PINNED = {
    maze.SOURCE: "a720352dfb619b3c55c19a0644b3c73fc0590422941e7caeb0f41d5d57cf16e5",
    Path(audit.__file__): "7201bc6d22574f56c33d1f7c1774ec8d1b1c914559579c9cbffacdf67e707cec",
    Path(maze.__file__): "1ac7a1ebba3514caafb965f222c8cfda2374193406b458fb41acb9e66d1e1112",
}


def draws(fit, batch):
    """Zero-based global batch index, never restarted at a shard boundary."""
    if fit not in FITS or type(batch) is not int or not 0 <= batch < COUNT // BATCH:
        raise ValueError("unregistered fit or global batch")
    donor = 231000000 + 1000000 * fit + 100 * batch
    # roll() uses recipient+7 and recipient+8 for early and late noise.
    return donor, donor + 20


def draw_manifest():
    rows = [[fit, b, *draws(fit, b)] for fit in FITS for b in range(COUNT // BATCH)]
    raw = json.dumps(rows, separators=(",", ":")).encode("ascii")
    return dict(batch=BATCH, fits=list(FITS), batches_per_fit=COUNT // BATCH,
                donor_start={str(fit): draws(fit, 0)[0] for fit in FITS},
                stride=100, recipient_offset=20, recipient_noise_offsets=[7, 8],
                columns=["fit", "global_batch", "donor", "recipient"],
                schedule_sha256=hashlib.sha256(raw).hexdigest())


def exclusions(root):
    """Use only the canonical wall geometry to exclude earlier examples."""
    for path, digest in PINNED.items():
        if maze.digest(path) != digest:
            raise ValueError(f"unregistered sampler or audit code in {path.name}")
    seen, counts = maze.exclude(root)
    if len(seen) != PREVIOUS_MASKS or counts.keys() != maze.EXCLUSIONS.keys():
        raise ValueError("incomplete historical wall exclusion set")
    raw = (root / CHALLENGE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHALLENGE_SHA:
        raise ValueError("unexpected challenge.csv digest")
    # The earlier pilot was the first 1,024 natural rows and all 1,024
    # variants. Verify containment without depending on scratch directories.
    lines = raw.splitlines(keepends=True)
    pilot = b"".join(lines[:1025] + lines[3073:])
    if len(lines) != 4097 or hashlib.sha256(pilot).hexdigest() != PILOT_SHA:
        raise ValueError("incomplete challenge or pilot coverage")
    for row in csv.DictReader(io.StringIO(raw.decode("ascii"), newline="")):
        seen.add(maze.key(row["question"]))
    if len(seen) != PREVIOUS_MASKS + 4096:
        raise ValueError("challenge wall coverage changed")
    counts[CHALLENGE] = 4096
    return seen, counts


def inspect_table(path, seen):
    """Independent BFS for every row, including single-route layouts."""
    # audit_file works with raw canonical wall masks. maze.exclude stores
    # SHA-256 digests of those same masks, so compare like with like here.
    report, masks, _ = audit.audit_file(path, set(), rows=COUNT)
    if len(masks) != COUNT:
        raise ValueError("incomplete candidate wall coverage")
    if any(hashlib.sha256(mask).digest() in seen for mask in masks):
        raise ValueError("D4 wall geometry overlaps an earlier split")
    return dict(seed=SEED, excludes=len(seen), **report)


def question_bytes(path):
    """Exactly 900 ASCII question bytes per layout in original table order."""
    data = bytearray()
    with path.open("rb") as src:
        if src.readline() != audit.HEADER:
            raise ValueError("unexpected test.csv header")
        for line in src:
            source, question, _, _ = line.split(b",")
            if source or len(question) != 900 or question.strip(b"# SG"):
                raise ValueError("unexpected question encoding")
            data.extend(question)
    if len(data) != COUNT * 900:
        raise ValueError("incomplete question extraction")
    return data


def receipt(path, questions, seen, counts):
    hashes = {**maze.EXCLUSIONS, CHALLENGE: CHALLENGE_SHA}
    return dict(test=inspect_table(path, seen),
                questions_sha256=hashlib.sha256(questions).hexdigest(),
                previous={name: [counts[name], sha] for name, sha in hashes.items()},
                pilot_subset_sha256=PILOT_SHA, d4_disjoint=True,
                min_vertices=audit.MIN_VERTICES, tie_order="DLRU",
                draws=draw_manifest(),
                code={**{p.name: sha for p, sha in PINNED.items()},
                      "fresh.py": maze.digest(Path(__file__))})


def prepare(dst, root=maze.DATA, workers=4, verify=False):
    table, inputs, record = dst / "test.csv", dst / "questions.bin", dst / "fresh.json"
    if not verify and any(p.exists() or p.is_symlink() for p in (table, inputs, record)):
        raise ValueError("use a new evaluation directory or --verify")
    if not 1 <= workers <= 256:
        raise ValueError("workers must be between 1 and 256")
    seen, counts = exclusions(root)
    if verify:
        result = receipt(table, question_bytes(table), seen, counts)
        if result != json.loads(record.read_text()) or maze.digest(inputs) != result["questions_sha256"]:
            raise ValueError("table, questions, draw schedule or exclusion receipt changed")
        return result
    dst.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst) as scratch:
        exe = Path(scratch) / "generate"
        subprocess.run(["c++", "-std=c++17", "-O3", "-pthread", str(maze.SOURCE),
                        "-o", str(exe)], check=True)
        candidate = Path(scratch) / "test.csv"
        with candidate.open("xb") as stream:
            subprocess.run([str(exe), str(SEED), str(COUNT), str(workers)],
                           check=True, stdout=stream)
        questions = question_bytes(candidate)
        result = receipt(candidate, questions, seen, counts)
        public = Path(scratch) / "questions.bin"
        public.write_bytes(questions)
        staged = Path(scratch) / "fresh.json"
        staged.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        # Publish only verified outputs, never replace an existing evaluation.
        candidate.chmod(0o600)
        os.link(candidate, table)
        os.link(public, inputs)
        os.link(staged, record)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--root", type=Path, default=maze.DATA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = prepare(args.destination, args.root, args.workers, args.verify)
    print(json.dumps(result["test"], sort_keys=True))
