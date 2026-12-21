"""Prepare the fixed C5 generated Maze evaluation, without model inputs.

Run from the repository root with
    python3 -B -m experiments.cooperative.c5_fresh ../ph-energy/cooperative/c5-eval
Only questions.bin and fresh.json belong on inference workers. Reserve test.csv
for post-seal grading. Pass --verify to check all three completed files.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from experiments.maze_transfer import validate as audit
from experiments.robustness import maze_generate as maze


COUNT, SEED, BATCH = 65536, 62122217, 16
FITS = (17,)
from experiments.cooperative import fresh as c3

C3 = "cooperative/c3-eval/test.csv"
C3_SHA = "7a0a6e90924ee3c041fa45512c65b364b6ca23df0175756c5289d5145c2597c1"
PINNED = {**c3.PINNED, Path(c3.__file__): "c05e908527f3840c3d46a30cceacd987264450e02320d78e920e09f42817067b"}


def draws(fit, batch):
    """Zero-based global batch index, never restarted at a shard boundary."""
    if fit not in FITS or type(batch) is not int or not 0 <= batch < COUNT // BATCH:
        raise ValueError("unregistered fit or global batch")
    donor = 411000000 + 100 * batch
    # roll() uses recipient+7 and recipient+8 for early and late noise.
    return donor, donor + 20, donor + 40, donor + 60


def draw_manifest():
    rows = [[fit, b, *draws(fit, b)] for fit in FITS for b in range(COUNT // BATCH)]
    raw = json.dumps(rows, separators=(",", ":")).encode("ascii")
    return dict(batch=BATCH, fits=list(FITS), batches_per_fit=COUNT // BATCH,
                donor_start={str(fit): draws(fit, 0)[0] for fit in FITS},
                stride=100, retry_offset=20, specialist_offset=40, adapted_eight_offset=60, specialist_noise_offsets=[7, 8],
                columns=["fit", "global_batch", "donor", "retries", "specialist", "adapted_eight"],
                schedule_sha256=hashlib.sha256(raw).hexdigest())


def exclusions(root):
    """Use only the canonical wall geometry to exclude earlier examples."""
    for path, digest in PINNED.items():
        if maze.digest(path) != digest:
            raise ValueError(f"unregistered sampler or audit code in {path.name}")
    seen, counts = c3.exclusions(root)
    previous = len(seen)
    path = root / C3
    if maze.digest(path) != C3_SHA:
        raise ValueError("unexpected C3 table")
    with path.open(newline="") as stream:
        counts[C3] = 0
        for row in csv.DictReader(stream):
            seen.add(maze.key(row["question"]))
            counts[C3] += 1
    if counts[C3] != c3.COUNT or len(seen) != previous + c3.COUNT:
        raise ValueError("incomplete or overlapping C3 exclusions")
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
    hashes = {**maze.EXCLUSIONS, c3.CHALLENGE: c3.CHALLENGE_SHA, C3: C3_SHA}
    return dict(test=inspect_table(path, seen),
                questions_sha256=hashlib.sha256(questions).hexdigest(),
                previous={name: [counts[name], sha] for name, sha in hashes.items()},
                pilot_subset_sha256=c3.PILOT_SHA, d4_disjoint=True,
                min_vertices=audit.MIN_VERTICES, tie_order="DLRU",
                draws=draw_manifest(),
                code={**{p.name: sha for p, sha in PINNED.items()},
                      "c5_fresh.py": maze.digest(Path(__file__))})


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
