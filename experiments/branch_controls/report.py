"""Recompute paired Sudoku effects from correctness flags, confidence and recorded choices."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..decision_stability.model import sha256
from .policies import BATCH, COUNTS, DEV_ROOT, HALF, METHODS, N, RANDOM, TEST_ROOT
from .run import CFG, REPS, TIMED, TRAIN, WEIGHTS, require

HERE = Path(__file__).resolve().parent
STRATA = ("random26", "high_search24")
RIVALS = ("random", "serial26", "archive", "alternating", "views", "hybrid", "serial16")
DRAWS = 20000


def read(path):
    return json.loads(path.read_text())


def validate(flags, n=N):
    """Check all choices including the common raw parent outputs and temporal controls."""
    require(n > 0 and n % 2 == 0, "uneven strata")
    keys = set()
    for m in METHODS:
        k = COUNTS[m][0]
        for field, kind in (("hit_", bool), ("different_", bool), ("avg_", np.float32),
                            ("q_", np.float32), ("choice_", np.uint8), ("halt_", np.uint8)):
            key = field+m
            keys.add(key)
            dims = (n,) if field in ("choice_", "halt_", "different_") else (n, k)
            require(key in flags and flags[key].shape == dims and flags[key].dtype == kind
                    and np.isfinite(flags[key]).all(), "wrong array "+key)
        scores, hits = flags["avg_"+m], flags["hit_"+m]
        require(scores.min() >= 0 and scores.max() <= 1.00001, "invalid confidence")
        require(np.array_equal(scores.argmax(1), flags["choice_"+m]), "wrong confidence choice")
        require(np.array_equal(flags["q_"+m].argmax(1), flags["halt_"+m]), "wrong halt choice")
        require(not ((hits.any(1) & ~hits.all(1)) & ~flags["different_"+m]).any(),
                "mixed outcomes for identical grids")
    require(keys == set(flags), "unregistered field")
    for field in ("hit_", "avg_", "q_"):
        serial = flags[field+"archive"]
        for m in (*RANDOM, "uncertainty"):
            require(np.array_equal(flags[field+m][:, ::3], serial[:, [5, 9, 13]]),
                    "changed ordinary parent")
        require(np.array_equal(flags[field+"alternating"][:, ::2], serial[:, [5, 7, 9, 11, 13, 15]]),
                "changed alternating parent")
        for m, t in (("serial16", 16), ("serial26", 26)):
            require(np.array_equal(flags[field+m][:, 0], serial[:, t-1]), "changed serial control")
        require(np.array_equal(flags[field+"views"][:, :13], serial[:, :13])
                and np.array_equal(flags[field+"hybrid"][:, 0], serial[:, 8]),
                "changed identity view")


def selected(flags, field="choice_"):
    out = {}
    for m in METHODS:
        hit = flags["hit_"+m]
        if field == "available":
            out[m] = hit.any(1)
        else:
            out[m] = np.take_along_axis(hit, flags[field+m][:, None], 1)[:, 0]
    return out


def interval(groups):
    """Independent multinomial resampling within strata at fixed size, repeats kept together."""
    require(bool(groups) and all(g.ndim == 1 and len(g) for g in groups), "empty block")
    rng = np.random.default_rng(27611)
    draws = np.zeros(DRAWS)
    fluctuates = False
    for g in groups:
        vals, counts = np.unique(g, return_counts=True)
        if len(vals) == 1:
            draws += vals[0]
        else:
            fluctuates = True
            weights = rng.multinomial(len(g), counts/len(g), size=DRAWS)
            draws += (weights * vals[None]).sum(1)/len(g)
    if not fluctuates:
        return None, None
    return tuple(float(q) for q in np.quantile(100*draws/len(groups), [.025, .975]))


def comparison(a, b, separate=False):
    """Each row is one puzzle. Repeated control outcomes remain within that row."""
    a = a[:, None] if a.ndim == 1 else a
    b = b[:, None] if b.ndim == 1 else b
    require(len(a) == len(b) and a.ndim == b.ndim == 2 and a.dtype == b.dtype == bool
            and min(a.shape[1], b.shape[1]) == 1, "bad comparison")
    d = a.astype(float)-b.astype(float)
    one = d.mean(1)
    if separate:
        groups = [one]
    else:
        require(len(one) % 2 == 0, "two equal strata")
        groups = list(np.split(one, 2))
    lo, hi = interval(groups)
    return dict(puzzles=len(d), change_pp=float(100*one.mean()), low_pp=lo, high_pp=hi,
                gains=(d > 0).sum(0).tolist(), losses=(d < 0).sum(0).tolist(),
                trials=d.shape[1], by_trial_pp=(100*d.mean(0)).tolist(),
                positive=lo is not None and lo > 0.)


def accuracy(arrays, sl):
    ans = {m: dict(solved=int(v[sl].sum()), pct=float(v[sl].mean()*100)) for m, v in arrays.items()}
    avg = np.stack([arrays[k][sl] for k in RANDOM], 1).mean(1)
    ans["random"] = dict(expected_solved=float(avg.sum()), pct=float(avg.mean()*100))
    return ans


def results(flags, sl=slice(None), separate=False):
    inferred = selected(flags)
    halt = selected(flags, "halt_")
    available = selected(flags, "available")
    outcomes = {k: v[sl] for k, v in inferred.items()}
    outcomes["random"] = np.stack([outcomes[k] for k in RANDOM], 1)
    contrasts = {"uncertainty-"+m: comparison(outcomes["uncertainty"], outcomes[m], separate)
                 for m in RIVALS}
    contrasts["hybrid-views"] = comparison(outcomes["hybrid"], outcomes["views"], separate)
    contrasts["hybrid-archive"] = comparison(outcomes["hybrid"], outcomes["archive"], separate)
    coverage = {k: v[sl] for k, v in available.items()}
    coverage["random"] = np.stack([coverage[k] for k in RANDOM], 1)
    vs_available = {m: comparison(coverage["uncertainty"], coverage[m], separate) for m in RIVALS}
    diagnostics = {}
    for m in METHODS:
        hit = flags["hit_"+m][sl]
        distinct = flags["different_"+m][sl]
        all_wrong = ~hit.any(1)
        diagnostics[m] = dict(mixed=int((hit.any(1) & ~hit.all(1)).sum()),
                              missed_correct=int((hit.any(1) & ~inferred[m][sl]).sum()),
                              different=int(distinct.sum()),
                              diverse_failures=int((distinct & all_wrong).sum()),
                              correct_by_candidate=hit.sum(0).tolist())
    # Describe the *newly selected* successes over serial 26 without conditioning the primary test.
    hit = flags["hit_uncertainty"][sl]
    rescued = outcomes["uncertainty"] & ~outcomes["serial26"]
    parent, top, second = [hit[:, j::3].any(1) for j in range(3)]
    new = rescued & ~parent
    digit = dict(total=int(rescued.sum()), parent_available=int((parent & rescued).sum()),
                 top_only=int((new & top & ~second).sum()), second_only=int((new & ~top & second).sum()),
                 both=int((new & top & second).sum()), one_grid=int((rescued & (hit.sum(1)==1)).sum()))
    require(digit["total"] == sum(digit[k] for k in ("parent_available", "top_only", "second_only", "both")),
            "unaccounted gain")
    return dict(n=len(hit), accuracy=accuracy(inferred, sl), halt=accuracy(halt, sl),
                availability=accuracy(available, sl), contrasts=contrasts,
                availability_contrasts=vs_available, diagnostics=diagnostics, new_over_serial=digit)


def summarize(flags, n=N):
    validate(flags, n)
    overall = results(flags)
    strata = {name: results(flags, slice(j*n//2, (j+1)*n//2), True) for j, name in enumerate(STRATA)}
    wins = [overall["contrasts"]["uncertainty-"+m]["positive"] for m in RIVALS[:-1]]
    return dict(overall=overall, strata=strata, primary_pass=all(wins[:2]),
                broad_pass=all(wins), notes=[
                    "Each comparison averages paired differences within a puzzle before resampling.",
                    "Random reports a single-run expectation over three draws. Gains and losses are per draw.",
                    "The two strata have equal weight. Per-stratum intervals resample only within that stratum.",
                    "Null limits mean zero observed variance. Secondary intervals are descriptive.",
                    "Aggregate accuracy is conditional on a generated stress test and one frozen checkpoint.",
                    "Dependency depth assumes ideal concurrency. The recorded GPU timings execute paths serially."])


def timing(stats):
    require(set(stats) == set(TIMED), "timed methods")
    result = {}
    for k in TIMED:
        t = np.asarray(stats[k]["seconds"])
        p = np.asarray(stats[k]["extra_bytes"])
        require(t.shape == p.shape == (REPS,) and np.isfinite(t).all() and (t > 0).all()
                and (p > 0).all(), "invalid timing blocks")
        result[k] = dict(ms_per_board=float(t.mean()*1000/BATCH),
                         boards_per_second=float(BATCH/t.mean()),
                         peak_extra_bytes=int(p.max()), updates=COUNTS[k][1],
                         serial_dependency=COUNTS[k][2], candidates=COUNTS[k][0])
    return result


def report(job):
    meta = read(job/"done.json")
    frozen = read(job/"frozen.json")
    lock = read(job/"locked.json")
    receipt = meta["source"]
    require(frozen.items() <= meta.items() and not (set(frozen) & {"locked", "selected", "flags"})
            and lock["frozen"] == sha256(job/"frozen.json") and lock["choices"] == meta["locked"]
            and meta["flags"] == sha256(job/"flags.npz") and len(bytes.fromhex(lock["choices"])) == 32,
            "missing outcome lock")
    if (job/"choices.npz").exists():
        require(sha256(job/"choices.npz") == meta["locked"], "prediction digest")
    require(meta["job"].isdecimal() and "GH200" in meta["gpu"] and meta["test"] == N
            and meta["config"]["halt_max_steps"] == 16 and meta["config"]["forward_dtype"] == "bfloat16"
            and meta["counts"] == {k: list(v) for k, v in COUNTS.items()}
            and meta["methods"] == meta["parity"] == list(METHODS)
            and meta["random"] == list(RANDOM) and meta["stream"] == TEST_ROOT
            and meta["dev_stream"] == DEV_ROOT and meta["batch"] == BATCH and meta["blocks"] == REPS,
            "job configuration")
    manifest = read(HERE/"cohort.json")
    require(receipt["code"] == sha256(job/"code.txt") and receipt["cohort"] == sha256(HERE/"cohort.json")
            and manifest["n"] == N and [s["selected"] for s in manifest["strata"]] == [HALF, HALF]
            and [s["clues"] for s in manifest["strata"]] == [26, 24] and
            receipt["files"] == {"fresh.npz": manifest["files"]["fresh"], "step_16275": WEIGHTS,
                                 "train.npz": TRAIN, "all_config.yaml": CFG}, "data or code identity")
    names = {line.split(maxsplit=1)[1].lstrip("*").removeprefix("./"): line.split()[0]
             for line in (job/"code.txt").read_text().splitlines() if line}
    for path in [*map(lambda k: HERE/k, ("run.py", "policies.py", "PLAN.md", "cohort.json")),
                 HERE.parent/"grid_reader/panel.py", HERE.parent/"answer_archive/reader.py",
                 HERE.parent/"decision_stability/model.py", HERE.parents[1]/"models/recursive_reasoning/trm.py"]:
        require(names.get(str(path.relative_to(HERE.parents[1]))) == sha256(path), "code changed: "+path.name)
    with np.load(job/"flags.npz", allow_pickle=False) as rec:
        flags = dict(rec)
    result = summarize(flags)
    require(meta["selected"] == {m: result["overall"]["accuracy"][m]["solved"] for m in METHODS},
            "reported selections")
    return dict(result, job=meta["job"], timing=timing(meta["times"]),
                setup_seconds=meta["setup_seconds"], raw_eval_seconds=meta["scoring_seconds"],
                elapsed_seconds=meta["elapsed"], flags=meta["flags"], locked=meta["locked"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.job)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print("combined tests", result["primary_pass"], result["broad_pass"])
    for key in ("uncertainty-random", "uncertainty-serial26", "uncertainty-views", "uncertainty-hybrid"):
        print(key, result["overall"]["contrasts"][key])
