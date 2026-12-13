"""Post hoc checks on the archived Sudoku cohorts, with no new solver rollouts.

From the repository root, replay with the private arrays from anchor_revision:
PYTHONPATH=.:scripts python -m experiments.conditional_response.retrospective --cache ../anchor-revision
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from experiments.anchor_revision.trm_actions import describe, risk_head
from experiments.decision_stability.model import sha256


HERE = Path(__file__).parent
RECORDS = HERE.parent / "anchor_revision"


def read(name):
    path = RECORDS / name
    with (gzip.open(path, "rt") if name.endswith(".gz") else path.open()) as f:
        return json.load(f)


def rank_limits(logits, y, wrong, miss):
    """Best, deterministic and worst true-token ranks at a tie, over all 11 classes."""
    truth = np.take_along_axis(logits, y[..., None], axis=-1)
    tied = logits == truth
    first = 1 + (logits > truth).sum(-1)
    nominal = first + (tied & (np.arange(logits.shape[-1]) < y[..., None])).sum(-1)
    last = first + tied.sum(-1) - 1
    assert np.array_equal(nominal == 1, ~wrong)
    assert (first <= nominal).all() and (nominal <= last).all()
    result = {}
    for k in (1, 2, 3, 4, 5, 6):
        bounds = {}
        for rule, rank in (("allow_all_ties", first), ("token_order", nominal), ("exclude_boundary_ties", last)):
            covered = rank <= k
            bounds[rule] = dict(extra_boards=int((covered.all(-1) & miss).sum()),
                                available_wrong_cells=int((wrong & covered).sum()))
        result[k] = bounds
    return result


def compare_sites(z, x, y, detector):
    valid, features, prediction, confidence, _ = describe(z, x)
    assert valid.any(1).all()
    standardized = (features - detector["mean"]) / detector["sd"]
    risk = np.einsum("bpf,f->bp", standardized, detector["w"]) + detector["b"]
    assert np.isfinite(risk).all()
    selected = {name: np.where(valid, score, -np.inf).argmax(1)
                for name, score in (("risk", risk), ("confidence", confidence), ("minimum", -confidence))}
    wrong = prediction != y
    hit = {name: wrong[np.arange(len(y)), site] for name, site in selected.items()}
    return selected, dict(eligible_parents=len(y),
                          with_stable_wrong=int((valid & wrong).any(1).sum()),
                          with_stable_wrong_p90=int((valid & wrong & (confidence >= .90)).any(1).sum()),
                          wrong_selected={k: int(v.sum()) for k, v in hit.items()},
                          minimum_only_vs_risk=int((hit["minimum"] & ~hit["risk"]).sum()),
                          risk_only_vs_minimum=int((hit["risk"] & ~hit["minimum"]).sum()))


def summarize_cohort(data, detector, replication):
    x, y, z, ids = (data[key] for key in ("x", "y", "logits", "ids"))
    assert z.shape == (256, 5, 81, 11) and np.isfinite(z).all()
    blank = x == 1
    wrong = z.argmax(-1) != y[:, None, :]
    last = wrong[:, -1]
    errors = (last & blank).sum(-1)
    miss = last.any(-1)
    # These archived runs preserve givens at macro eight. Check instead of assuming.
    assert not (last & ~blank).any()
    assert np.array_equal(miss, errors > 0)
    archive = "relation-replication-rows.json.gz" if replication else "relation-rows.json.gz"
    original = read(archive)
    assert [r["id"] for r in original] == ids.tolist()
    for i, row in enumerate(original):
        baseline = row["policies"]["native8"]
        assert baseline["exact"] == (not miss[i])
        assert baseline["cells_correct"] == 81 - errors[i]
        assert baseline["blanks_correct"] == blank[i].sum() - errors[i]
    selected, detectors = compare_sites(z, x, y, detector)
    if replication:
        rows = read("trm-replication.json.gz")["rows"]
        native16 = np.array([r["native16"] for r in rows])
        assert np.array_equal(native16, data["native16"])
    else:
        rows = read("trm-actions-parents.json.gz")
        for key in ("risk", "confidence"):
            assert [r["sites"][key]["pos"] for r in rows] == selected[key].tolist()
            assert [r["sites"][key]["wrong"] for r in rows] == last[np.arange(len(ids)), selected[key]].tolist()
        native16 = np.array([r["arms"]["native"]["16"]["exact"] for r in rows])
    assert [r["id"] for r in rows] == ids.tolist()
    rescue = native16 & miss
    # The historical union uses one reported argmax per snapshot, without tie expansion.
    unavailable = wrong.all(axis=1)
    return dict(parents=len(ids), exact8=int((~miss).sum()), misses8=int(miss.sum()),
                wrong_givens8=int((last & ~blank).sum()), wrong_blanks8=int(errors.sum()),
                errors_on_misses_min_median_max=np.quantile(errors[miss], [0, .5, 1]).tolist(),
                historical_argmax_oracle_extra=int((miss & ~unavailable.any(1)).sum()),
                historical_argmax_oracle_extra_blanks_only=int((miss & ~(unavailable & blank).any(1)).sum()),
                native8_rank_ceiling=rank_limits(z[:, -1], y, last, miss),
                stable_site_detectors=detectors, exact16=int(native16.sum()), gains=int(rescue.sum()),
                losses=int((~native16 & ~miss).sum()), errors8_on_native16_gains=sorted(errors[rescue].tolist()))


def coordinated_settling(dev):
    long = read("trm-long.json.gz")
    rows = long["rows"]
    assert [r["id"] for r in rows] == dev["ids"][:24].tolist()
    recovered = []
    for i, row in enumerate(rows):
        assert row["exact"]["24"] == (dev["logits"][i, -1].argmax(-1) == dev["y"][i]).all()
        assert [c["cell"] for c in row["cells"]] == np.flatnonzero(dev["x"][i] == 1).tolist()
        if row["exact"]["24"] or not row["exact"]["432"]:
            continue
        settled = np.array([c["first_sustained"] for c in row["cells"]], dtype=int)
        end = int(settled.max())
        assert 24 < end <= 432
        recovered.append(dict(id=row["id"], blanks=len(settled), last_blank_settled=end,
                              final_update=int((settled == end).sum()),
                              last_three_updates=int((settled > end - 3).sum()),
                              last_nine_updates=int((settled > end - 9).sum())))
    return dict(parents=len(rows), exact24=sum(r["exact"]["24"] for r in rows),
                exact432=sum(r["exact"]["432"] for r in rows),
                still_wrong432=sum(not r["exact"]["432"] for r in rows), recovered=recovered)


def signed_audit():
    rows = read("trm-actions-parents.json.gz")
    result = {}
    for arm in ("native", "risk-dampen", "risk-null", "risk-strengthen"):
        result[arm] = sum(r["arms"][arm]["16"]["exact"] for r in rows)
        assert result[arm] == read("trm-actions.json")["arms"][arm]["16"]["exact"]
    return result


def witness():
    curve = read("fprm_witness_curves.json.gz")
    p = np.array(curve["stablemax"])
    old, new = curve["original_wrong_candidate"], curve["correct_candidate"]
    assert curve["actual_iterations"] == list(range(1, len(p) + 1))
    assert (p[1:270].argmax(1) == old).all() and (p[270:].argmax(1) == new).all()
    records = read("fprm_intervention_result.json.gz")
    assert records["completed"]
    trial, = [r for r in records["records"] if r["id"] == curve["id"] and r["site"] == curve["cell_zero_based"]]
    assert trial["valid"] and trial["arms"]["identity"]["first_board_exact"] == 271
    return dict(id=curve["id"], cell_zero_based=trial["site"],
                old_and_correct_stablemax={t: p[t-1, [old, new]].round(6).tolist() for t in (100, 200, 270, 271)},
                first_board_exact={k: v["first_board_exact"] for k, v in trial["arms"].items()},
                last_observed={k: v["stop"] for k, v in trial["arms"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "retrospective.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    extraction = read("trm-extraction.json")
    expected = dict(extraction["files"], replication=read("relation-replication-summary.json")["replication_sha"])
    checksums = {s: sha256(args.cache / (s + ".npz")) for s in ("fit", "dev", "replication")}
    assert all(v == expected[k] for k, v in checksums.items())
    with np.load(args.cache/"fit.npz") as fit, np.load(args.cache/"dev.npz") as dev, np.load(args.cache/"replication.npz") as rep:
        ids = np.concatenate([d["ids"] for d in (fit, dev, rep)])
        assert len(np.unique(ids)) == len(ids)
        detector = risk_head(fit)
        report = dict(
            status="Post hoc analysis of already scored development cohorts. Cells share puzzle-level dynamics.",
            cache_sha256=checksums, source_sha256=sha256(__file__), macros=extraction["macros"],
            notes=[
                "Whole-board oracles select independently per cell. They know the answer. Ranks use all 11 raw classes. Token-order ties favor lower token IDs.",
                "Stable sites are original blanks with a legal digit winning at macros 4, 6 and 8. Confidence is maximum 11-way StableMax. Minimum and confidence pick the lowest and highest. Position ties favor the first site.",
                "Site detection scores present wrongness. Minimum-confidence selections have no associated intervention trial. PH8b risk predictions are retrospective.",
                "The long run uses 24 PH8 parents and three high-state updates per macro. Settling uses future correctness through the fixed step-432 horizon. Censored failures are excluded from final-window counts.",
                "The FPRM witness was selected after observing a late switch. Its solver iterations and TRM high-state updates differ."
            ],
            ph8=summarize_cohort(dev, detector, False), ph8b=summarize_cohort(rep, detector, True),
            ph8_signed_exact16=signed_audit(), trm_long=coordinated_settling(dev), fprm_witness=witness())
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
