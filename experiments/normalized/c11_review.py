"""Read a local C11 snapshot and compact score receipts. Never connect or submit.

The remote snapshot verifies the bytes of all prediction banks and fit exports.
This second check binds their hashes to the score and replays its statistics.
A hold is an evidence problem, never a negative experimental result.
"""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import c11_snapshot as snapshot, c11_stats as stats
from .c9_matched import control_digest
from .c11_snapshot import require, is_digest, read, sha

HERE = Path(__file__).parent
EVIDENCE = HERE / "evidence"
JOBS = ("9914526", "9914528", "9914529", "9914524")
SCORE = "9915119"
DRAWS = [(s, r) for s in stats.SEEDS for r in range(stats.REPEATS)]
LIVE = set(stats.NAMES) - {"swap", "half"}


def ledger(note):
    jobs = {p["id"]: p for p in note["jobs"]}
    require(len(jobs) == len(note["jobs"]) == 5 and set(jobs) == {*JOBS, SCORE},
            "expected the four original C11 fits and score 9915119")
    for key, arm in zip((*JOBS, SCORE), (*snapshot.ARMS, "score")):
        row = jobs[key]
        require(row["arm"] == arm and row["state"] == "COMPLETED" and row["exit"] == "0:0"
                and row["verified"] is True and not row.get("error"),
                f"{key} ({arm}) has no verified completion in this snapshot")
        score = arm == "score"
        tag = "c11score1" if score else "c11fit1"
        require(row["tag"] == tag and row["code"] == sha(EVIDENCE / (tag + ".sha256"))
                and row["parent"] == (":".join(JOBS) if score else snapshot.PARENTS)
                and row["limit"] == (300 if score else 540) and is_digest(row["receipts"]),
                f"unexpected source, lineage or time limit for {key}")
        if not score:
            require(row["step"] == snapshot.STEPS and row["params"] == snapshot.PARAMS
                    and all(is_digest(row[k]) for k in ("config", "audit", "trace", "ema",
                                                       "weights", "schedule", "initial")),
                    "incomplete parent evidence")
    parents = [jobs[j] for j in JOBS]
    require(len({p["ema"] for p in parents}) == 4, "duplicated generator")
    return parents, jobs[SCORE]


def manifest(folder, score):
    path = folder / "receipts.sha256"
    require(sha(path) == score["receipts"], "score receipt changed")
    files = {}
    for line in path.read_text().splitlines():
        digest, name = line.split()
        require(is_digest(digest) and name not in files, "bad receipt entry")
        files[name] = digest
    needed = snapshot.SCORE_FILES | {f"bank-{s}-{r}.npz" for s, r in DRAWS}
    require(set(files) == needed and files["code.txt"] == score["code"],
            "expected exactly nine sealed banks and the four score files")
    for name in ("sealed.json", "aggregate.json", "outcomes.npz"):
        key = name.split(".")[0]
        require(sha(folder / name) == files[name] == score[key], "score artifact changed")
    return files


def deployment(seal, files, parents):
    c9 = read(EVIDENCE / "c9_results.json")["deployment"]
    require(seal["fit_code"] == parents[0]["code"]
            and all(seal[k] == c9[k] for k in ("test", "reader_job", "reader_source"))
            and seal["anchors"] == [a["original"] for a in c9["anchors"]]
            and seal["reader"] == {str(a["seed"]): a["reader"] for a in c9["anchors"]},
            "wrong test split, base checkpoints or reader")
    for fit, parent in zip(seal["fits"], parents):
        require(all(fit[k] == parent[k] for k in ("trace", "audit")), "fit audit or trace mismatch")
    rows = seal["records"]
    require((seal["depth"], seal["serial_depth"], seal["steps"]) == (42, 84, 336)
            and seal["seeds"] == list(stats.SEEDS) and seal["policies"] == list(stats.NAMES)
            and seal["readers"] == list(stats.READERS)
            and [(r["seed"], r["repeat"]) for r in rows] == DRAWS, "unexpected deployment")
    for i, (seed, repeat) in enumerate(DRAWS):
        row = rows[i]
        t = row["timing"]
        require(row["bank"] == files[f"bank-{seed}-{repeat}.npz"]
                and (t["seed"], t["repeat"], t["batch"]) == (seed, repeat, 16)
                and (t["logical_depth"], t["serial_depth"], t["per_policy_steps"]) == (42, 84, 336)
                and set(t["live"]) == LIVE, "bank or timing mismatch")
        for value in t["live"].values():
            ms = value["ms_per_layout"]["total"]
            require(value["layouts"] == stats.N and snapshot.number(ms) and ms > 0, "bad time")
        swap = t["swap"]
        following = rows[i + 1 if repeat < 2 else i - 2]["timing"]["swap"]
        require(swap["layouts"] == stats.N and swap["donor_repeat"] == (repeat+1) % 3
                and all(type(swap[k]) is int and 0 <= swap[k] <= stats.N
                        for k in ("donor_rows_changed", "field_rows_changed", "grid_rows_changed"))
                and is_digest(swap["swap_donors_sha256"])
                and swap["swap_donors_sha256"] == following["protected_sha256"], "swap mismatch")


def replay(result, flags, picks):
    stats._check(flags, picks, stats.NAMES, stats.READERS)
    fingerprint = read(EVIDENCE / "c9_matched.json")["controls_sha256"]
    require(control_digest(flags[:3], picks[:3, ..., 0]) == fingerprint,
            "control slot grades or local choices differ from C9")
    previous = result["replay"]
    require(previous["matches"] is True and previous["expected"] == previous["observed"],
            "scorer flagged a control mismatch")
    reference = stats.report(flags, picks, stats.NAMES, stats.READERS)
    require(all(result[key] == value for key, value in reference.items()),
            "aggregate does not replay from outcome arrays")
    for key, seed in reference["by_seed"].items():
        for group, names in (("original", ("original",)), ("ensemble", ("next", "previous"))):
            values = [[sum(get(seed[n][m]) for n in names) for m in stats.METRICS]
                      for get in (lambda x: x["available"], lambda x: x["readers"]["local"]["returned"])]
            require(values == previous["observed"][key][group], "replay counts disagree")
    return reference


def summary(report, seal):
    policies = {}
    for name, rates in report["rates"].items():
        strict = rates["strict"]
        local = strict["readers"]["local"]
        times = [r["timing"]["live"][name]["ms_per_layout"]["total"]
                 for r in seal["records"]] if name in LIVE else []
        policies[name] = dict(n=strict["n"], available=strict["available"],
                              available_pct=strict["available_pct"], returned=local["returned"],
                              returned_pct=local["returned_pct"], retrieval_pct=local["retrieval_pct"],
                              first_four_misses=strict["first_four"]["misses"],
                              rescued=strict["first_four"]["rescued"],
                              ms_per_maze=round(sum(times) / len(times), 4) if times else None)
    tests = {key: report[key] for key in ("positive_coverage", "positive_return", "system_passes")}
    main = report["contrasts"][stats.PRIMARY]["strict"]
    diagnostics = {f"peer_team_vs_{key}": report["contrasts"][f"peer_team_vs_{key}"]["strict"]["available"]
                   for key in ("peer", "solo_team", "swap")}
    swap = {k: sum(row["timing"]["swap"][k] for row in seal["records"])
            for k in ("donor_rows_changed", "field_rows_changed", "grid_rows_changed")}
    return dict(status="REPLAYED", job=seal["job"], metric="strict", steps=seal["steps"],
                serial_depth=seal["serial_depth"], reader="local", policies=policies, **tests,
                availability=main["available"], returns=main["readers"]["local"]["returned"],
                switches=main["readers"]["local"]["switches"], secondary=diagnostics,
                sole_success=main["slots"]["sole_last_four_success"], swap=swap)


def review(note, folder):
    parents, score = ledger(note)
    files = manifest(folder, score)
    snapshot.verify_score(folder, score.copy(), files, parents)
    seal = read(folder / "sealed.json")
    deployment(seal, files, parents)
    source = (EVIDENCE / "c11score1.sha256").read_text().splitlines()
    hashes = {f: h for h, f in map(str.split, source)}
    for name in ("c11_stats.py", "c10_stats.py"):
        require(sha(HERE / name) == hashes[name], "statistics source differs from deployment")
    with np.load(folder / "outcomes.npz", allow_pickle=False) as data:
        require(sorted(data.files) == ["flags", "picks"], "unexpected outcome arrays")
        report = replay(read(folder / "aggregate.json"), data["flags"], data["picks"])
    return summary(report, seal)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="directory with c11.json and four score artifacts")
    args = cli.parse_args(argv)
    try:
        note = read(args.folder / "c11.json")
        result = review(note, args.folder)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError, BadZipFile, EOFError) as exc:
        cli.exit(2, f"HOLD — {exc}\n")


if __name__ == "__main__":
    main()
