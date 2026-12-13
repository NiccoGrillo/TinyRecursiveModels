"""Descriptive replays of the saved outcomes. No model execution or fitting."""
from collections import Counter
import gzip
import json
from math import ceil

import numpy as np

from experiments.decision_stability.model import sha256
from .roll import HERE
from .score import bootstrap, paired, summarize


def replay(rows, schedule, fallback):
    """Count work actually requested by each policy, including failed probes.

    The unedited eighth readout is the fork's lane zero. A serial fallback
    resumes that state, keeping its ordinary history from six. This assumes
    that changing the batch shape leaves the logged trajectory unchanged.
    """
    assert schedule in ("serial", "sequential", "parallel")
    assert fallback in ("serial", "confidence")
    assert schedule != "serial" or fallback == "serial"
    work = []
    exits = Counter()
    gains = losses = solved = exit_correct = changed_vs_fallback = 0
    for r in rows:
        counts = r["counts"]
        cost = 6
        if r["ready"]:
            outcome = counts["six"]
        else:
            confidence = r["confidence"]
            if schedule == "parallel":
                cost += 6
                winner = max(range(3), key=confidence.__getitem__)
                stop = winner if confidence[winner] > .90 else None
            else:
                stop = None
                for lane in range(1 if schedule == "serial" else 3):
                    cost += 2
                    if confidence[lane] > .90:
                        stop = lane
                        break
            # Grid correctness enters only after the decision.
            if stop is None:
                cost += 10 if fallback == "serial" else 6
                outcome = counts[fallback]
            else:
                exits[stop] += 1
                outcome = r["at8"][stop]
                exit_correct += outcome == 81
        win = outcome == 81
        solved += win
        gains += win and counts["serial"] < 81
        losses += not win and counts["serial"] == 81
        changed_vs_fallback += win != (counts[fallback] == 81)
        work.append(cost)
    return dict(schedule=schedule, fallback=fallback, threshold=.90,
                exits_at_eight_by_lane=[exits[j] for j in range(3)],
                correct_exits_at_eight=exit_correct, exact=solved,
                changed_exact_vs_fallback=changed_vs_fallback,
                gains_vs_serial=gains, losses_vs_serial=losses,
                mean_macros=sum(work)/len(rows), peak_macros=max(work),
                macro_histogram=dict(sorted(Counter(work).items())))


def audit_parity(obj):
    timing = json.loads((HERE/"timing.json").read_text())
    audit = json.loads((HERE/"parity.json").read_text())
    assert timing["source"] == sha256(HERE/"deploy.py")
    assert timing["extracted"] == obj["test"]["cache"]
    assert audit["source"] == sha256(HERE/"parity.py")
    assert audit["timing"] == sha256(HERE/"timing.json")
    assert [c["id"] for c in audit["cases"]] == timing["parity_errors"]
    rows = {r["id"]:r for r in obj["rows"]}
    assert timing["active"] == sum(not r["ready"] for r in rows.values())
    for case in audit["cases"]:
        r = rows[case["id"]]
        assert case["offline_choice"] == r["decision"]["joint-17"]
        assert case["offline_correct"] == r["counts"]["joint-17"]
    return dict(policy="joint-17", active=timing["active"], cases=audit["cases"],
                timing=audit["timing"], parity=sha256(HERE/"parity.json"),
                changed_exact=sum((c["offline_correct"] == 81) != (c["live_correct"] == 81)
                                  for c in audit["cases"]))


def dissect(rows):
    exact = {k:np.array([r["counts"][k]==81 for r in rows]) for k in rows[0]["counts"]}
    ready = np.array([r["ready"] for r in rows])
    early = exact["any8"]
    serial = exact["serial"]
    decisive = np.array([not r["ready"] and min(r["options"])<81 and max(r["options"])==81 for r in rows])
    assert np.array_equal(early,exact["incumbent8"])
    weights = bootstrap(len(rows))
    by_method = {}
    for lane,key in enumerate(("unedited","fixed_top","fixed_runner_up")):
        solved = np.array([(r["counts"]["six"] if r["ready"] else r["options"][lane]) == 81
                           for r in rows])
        if key in exact:
            assert np.array_equal(exact[key],solved)
        exact[key] = solved
    for key in ("equal","confidence","reset","unedited","fixed_top","fixed_runner_up",
                "joint-17","joint-43","joint-107","oracle"):
        out = exact[key]
        def contrast(include):
            gains = int((include & out & ~serial).sum())
            losses = int((include & serial & ~out).sum())
            return dict(n=int(include.sum()),solves=int((out & include).sum()),
                        serial=int((serial & include).sum()),gains=gains,losses=losses,
                        net=gains-losses)
        by_method[key] = dict(exact=int(out.sum()), available=contrast(early),
                              active_available=contrast(early & ~ready), all_wrong=contrast(~early),
                              decisive=contrast(decisive),
                              all_vs_serial=paired(out[:,None]*1.,serial[:,None]*1.,weights))
    histogram = Counter(sum(k==81 for k in r["options"]) for r in rows if not r["ready"] and max(r["at8"])<81)
    # Once the step-eight incumbent is stored, every continuation preserves it on this cohort.
    all_saved = sum(not r["ready"] and max(r["at8"])==81 and min(r["options"])==81 for r in rows)
    assert ready.sum() == (ready & early).sum()
    assert all_saved == (early & ~ready).sum()
    misses = Counter("".join(str(j) for j,k in enumerate(r["at8"]) if k == 81)
                     for r in rows if not r["ready"] and max(r["at8"]) == 81
                     and r["counts"]["serial"] < 81)
    certain = int((exact["oracle"] & ~decisive).sum())
    target = int(serial.sum()) + ceil(.02 * len(rows))
    replays = [replay(rows,schedule,fallback)
               for schedule in ("serial","parallel","sequential")
               for fallback in ("confidence","serial")
               if schedule != "serial" or fallback == "serial"]
    assert all(r["peak_macros"] <= 18 or r["fallback"] == "serial" for r in replays)
    assert all(r["changed_exact_vs_fallback"] == 0 for r in replays
               if r["fallback"] == "confidence" or r["schedule"] == "serial")
    return dict(early_return=int(ready.sum()),additional_available_at_eight=int((early&~ready).sum()),
                all_options_preserve_incumbent=all_saved, serial_misses_already_available=int((early&~serial).sum()),
                serial_misses_by_exact_lane_set=dict(sorted(misses.items())),
                fixed_top_vs_confidence=dict(gains=int((exact["fixed_top"] & ~exact["confidence"]).sum()),
                                             losses=int((~exact["fixed_top"] & exact["confidence"]).sum())),
                selection_ceiling=dict(invariant_successes=certain, invariant_failures=int((~exact["oracle"]).sum()),
                                       guessed_options_disagree=int((exact["fixed_top"] != exact["fixed_runner_up"]).sum()),
                                       single_policy_target=target, required_decisive_solves=target-certain),
                locked_mean_macros=6+12*float((~ready).mean()), cost_replays=replays,
                neither_available_nor_in_any_continuation=int((~exact["oracle"] & ~early).sum()),
                successful_continuation_count_among_initial_failures=dict(sorted(histogram.items())),
                decisive_parents=int(decisive.sum()),serial_success_inaccessible_to_menu=int((serial&~exact["oracle"]).sum()),
                by_method=by_method)


def main():
    archive = HERE/"ledger.json.gz"
    obj = json.loads(gzip.decompress(archive.read_bytes()))
    summary = json.loads((HERE/"summary.json").read_text())
    assert sha256(archive)==summary.pop("archive")
    assert obj["fit"]==sha256(HERE/"fit.json")
    assert obj["source"]==sha256(HERE/"score.py")
    assert obj["review"]==sha256(HERE/"REVIEW.md")
    assert all(sha256(HERE/k)==v for k,v in obj["test"]["sources"].items())
    assert [r["id"] for r in obj["rows"]]==json.loads((HERE/"cohort.json").read_text())["ids"]
    assert summary == summarize(obj["rows"])
    result = dissect(obj["rows"])
    result.update(source=sha256(__file__), archive=sha256(archive), parity_check=audit_parity(obj),
                  status="Post-result descriptive decomposition. Work assumes reusable states and batch invariance. No live timing for the replay policies.")
    (HERE/"decomposition.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("verified",len(obj["rows"]),result["decisive_parents"])


if __name__=="__main__":
    main()
