import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from experiments.parallel_hypotheses_worlds.generate import canonical, digest
from experiments.parallel_hypotheses_worlds.independent_check import solve


def main():
    p = argparse.ArgumentParser()
    for k in ("source", "train", "membership", "private", "out", "manifest"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--exclude-evaluation", type=Path, help="Select the separate 768-parent reliability-fit/calibration sample")
    p.add_argument("--exclude-fitting", type=Path, help="Select 384 fresh orientation-confirmation puzzles outside the fit and evaluation samples")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1] / "parallel_hypotheses_worlds"
    prior = json.loads((root / "new-manifest.json").read_text())
    raw = a.source.read_bytes()
    assert sha256(raw).hexdigest() == prior["source_sha256"]
    assert sha256(a.train.read_bytes()).hexdigest() == '71e6fc688d917ed7b72f7de8c9e01cde89de2793c5f2fb4c3ccb274eeb3126af'
    membership = json.loads(a.membership.read_text())
    train = set(np.load(a.train, allow_pickle=False)["ids"])
    last_excluded = train.union(membership["dev_ids"], membership["heldout_ids"])
    blocked_forms = set()
    for prefix in ("", "new-", "training-"):
        for r in json.loads((a.private / (prefix + "worlds-private.json")).read_text()):
            blocked_forms.update(canonical(x) for x in (r["board"], *r["solutions"]))
    inputs = {}
    for row in csv.DictReader(raw[:raw.rfind(b'\n')+1].decode().splitlines()):
        q = list(map(int, row["question"].replace(".", "0")))
        i = sha256(bytes(q)).hexdigest()
        if i not in last_excluded:
            inputs[i] = (q, list(map(int, row["answer"])))
    previous = sorted(inputs, key=lambda i: digest("ph5-confirm/" + i))[:prior["counts"]["parents_considered"]]
    assert set(r["id"] for r in prior["rows"]).issubset(previous)
    eligible = set(inputs).difference(previous, membership["original_ids"])
    take, salt = 512, "ph6-guided/"
    if a.exclude_evaluation is not None:
        evaluation = json.loads(a.exclude_evaluation.read_text())
        main_manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
        assert sha256(a.exclude_evaluation.read_bytes()).hexdigest() == main_manifest["data_sha"]
        eligible.difference_update(r["id"] for r in evaluation)
        for r in evaluation:
            blocked_forms.update(canonical(x) for x in (r["board"],r["solution"]))
        take, salt = 768, "ph6-reliability-fit/"
    if a.exclude_fitting is not None:
        assert a.exclude_evaluation is not None
        fit_manifest = json.loads(Path(__file__).with_name("training-manifest.json").read_text())
        assert sha256(a.exclude_fitting.read_bytes()).hexdigest() == fit_manifest["data_sha"]
        for r in json.loads(a.exclude_fitting.read_text()):
            eligible.discard(r["id"])
            blocked_forms.update(canonical(x) for x in (r["board"], r["solution"]))
        take, salt = 384, "ph7-receiver-orientation/"
    rows = []
    for i in sorted(eligible, key=lambda i: digest(salt + i)):
        q, y = inputs[i]
        forms = [canonical(q), canonical(y)]
        if any(k in blocked_forms for k in forms):
            continue
        solutions, _ = solve(q)
        if solutions != [y]:
            continue
        rows.append(dict(id=i, board=q, solution=y))
        blocked_forms.update(forms)
        if len(rows) == take:
            break
    assert len(rows) == take
    a.out.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    a.manifest.write_text(json.dumps(dict(ids=[r["id"] for r in rows], source_sha=prior["source_sha256"],
        excluded_prior_prefix=len(previous), eligible=len(eligible), data_sha=sha256(a.out.read_bytes()).hexdigest(),
        membership_sha=sha256(a.membership.read_bytes()).hexdigest()), indent=2) + "\n")


if __name__ == "__main__":
    main()
