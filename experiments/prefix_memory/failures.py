"""Descriptive follow-up. The four witnesses were chosen after seeing outcomes."""
import json

import numpy as np

from .report import ARMS, EVIDENCE, SEEDS, counts, curve, load


def summary(results):
    clocks = {a: [curve(results, a, "main", d, "strict")[8] for d in (42, 84, 168)]
              for a in ARMS}
    panels = {a: rows[-1] for a, rows in clocks.items()}
    e, p = [panels[a] for a in ("exchange", "private")]
    common = np.logical_and.reduce([~curve(results, a, "main", 168, "strict")[1]["selected"]
                                    for a in ("exchange", "private")])
    data = {}
    for arm, final in panels.items():
        earlier = clocks[arm][0]["available"] | clocks[arm][1]["available"]
        data[arm] = dict(earlier_only=counts(earlier & ~final["available"]),
                         never_found_on_three_reads=counts(~earlier & ~final["available"]),
                         common_root_miss_available=counts(common & final["available"]),
                         common_root_miss_selected=counts(common & final["selected"]))
    for better, worse, name in ((e,p,"exchange"), (p,e,"private")):
        win = better["selected"] & ~worse["selected"]
        data[name].update(only_one_available_win=counts(win & ~worse["available"]),
                          both_available_win=counts(win & worse["available"]))
    witnesses = {}
    for layout in (259, 142, 342, 6163):
        case = {}
        for arm in ARMS:
            records = []
            for j, seed in enumerate(SEEDS):
                strict = results[arm, seed][1]["main"]["strict"][:, layout]
                final = panels[arm]
                records.append(dict(valid_at_each_read=strict.sum(-1).tolist(),
                                    final_valid_indices=np.flatnonzero(strict[-1]).tolist(),
                                    distinct=int(final["unique"][j,layout]),
                                    winner=int(final["winner"][j,layout]),
                                    selected=bool(final["selected"][j,layout])))
            case[arm] = records
        witnesses[str(layout)] = case
    return dict(note="Retrospective counts by fit. Indices start at zero. Reads at 42, 84, 168.",
                seeds=SEEDS, both_roots_failed=counts(common), counts=data, examples=witnesses)


if __name__ == "__main__":
    _, records = load(EVIDENCE)
    print(json.dumps(summary(records), indent=2, allow_nan=False))
