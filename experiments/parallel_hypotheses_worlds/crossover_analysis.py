"""Summarize the registered all-parent donor and target contrasts."""
import argparse
import gzip
import json
from pathlib import Path

from experiments.decision_stability.clock import paired_binary_interval


def summarize(rows):
    assert len({r["id"] for r in rows}) == len(rows)
    endpoints = ("target", "opposing")
    arms = rows[0]["outcomes"]
    outcomes = {arm: {key: [all(r["outcomes"][arm][key]) for r in rows] for key in endpoints}
                for arm in arms}
    def difference(arm, baseline, endpoint):
        return paired_binary_interval(outcomes[arm][endpoint], outcomes[baseline][endpoint])
    return dict(n=len(rows), counts={arm: {key: sum(x) for key, x in v.items()} for arm, v in outcomes.items()},
                donor_swap_H_minus_L=difference("swap_H", "swap_L", "opposing"),
                target_reset_H_minus_warm=difference("reset_H", "warm", "target"),
                donor_norm_swap_H_minus_L=difference("swap_H_norm", "swap_L", "opposing"),
                target_reset_H_minus_cold12=difference("reset_H", "cold12", "target"),
                donor_events_with_both_donors_initially_correct=sum(a and b for a, b in
                    zip(outcomes["cold12"]["target"], outcomes["swap_H"]["opposing"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    with gzip.open(args.results, "rt") as src:
        print(json.dumps(summarize(json.load(src)["rows"]), indent=2))
