"""Descriptive decomposition of the locked live Maze runs by solver checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..live_budget import report as live


def partition(hit):
    """Use the archive's original 8 lanes and only the extra 8 lanes of the wide run."""
    if hit.ndim != 2 or hit.shape[1] != 128 or hit.dtype != np.bool_:
        raise ValueError("expected native boolean bank")
    early, middle, late = hit[:, :24].reshape(-1, 3, 8).transpose(1, 0, 2)
    extra = hit[:, 32:40]
    initial, m, l, w = [part.any(1) for part in (early, middle, late, extra)]
    d = m | l
    no = ~initial
    masks = {
        "failed_at_42": no,
        "first_hit_84": no & m,
        "first_hit_168": no & ~m & l,
        "lost_all_by_168": initial & ~l,
        "only_depth": no & d & ~w,
        "only_restarts": no & ~d & w,
        "both": no & d & w,
        "neither": no & ~d & ~w,
    }
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    if sum(counts[k] for k in ("both", "neither", "only_depth", "only_restarts")) != no.sum():
        raise ValueError("incomplete partition")
    counts.update(depth=int((no & d).sum()), restarts=int((no & w).sum()),
                  lanes_wrong_at_42=int((~early).sum()), lanes_recovered_at_168=int((~early & late).sum()),
                  lanes_lost_at_168=int((early & ~late).sum()),
                  wide_prefix_hit_changes=int((initial ^ hit[:, 24:32].any(1)).sum()))
    # Signed *unconditional* per-layout availability effects. No conditioning on
    # a post-intervention success event in a comparison between checkpoints.
    effects = dict(extra_42=no & w, extra_126=no & d, extra_42_same_lanes=no & m,
                   depth_minus_restarts=no.astype(float)*(d.astype(float)-w),
                   equal_work_depth_minus_restarts=no.astype(float)*(m.astype(float)-w))
    return counts, effects


def paired(a, b):
    # Every solver used the same consecutive groups of 16 puzzles. The same
    # released run enters both paired comparisons, never as independent data.
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] % live.BATCH:
        raise ValueError("inconsistent layout blocks")
    def block(x):
        return x.reshape(len(x), -1, live.BATCH).mean(-1)
    result = live.paired(block(a), block(b))
    return {k: result[k] for k in ("change_pp", "low_pp", "high_pp", "by_fit_pp")}


def analyze(data, metric):
    summary, effects = {}, []
    for seed in (17, 53, "released"):
        item = data[seed]
        counts, delta = partition(item["bank_"+metric])
        values = item[metric]
        for method in ("short", "depth", "full", "wide"):
            delta["selected_"+method] = values[:, live.INDEX[method]].mean(-1)
        for method in ("full", "depth"):
            delta["selected_"+method+"_minus_wide"] = delta["selected_"+method]-delta["selected_wide"]
        effects.append(delta)
        summary[str(seed)] = counts
    intervals = {}
    for key in effects[0]:
        cont = np.stack([e[key] for e in effects[:2]])
        release = np.broadcast_to(effects[2][key], cont.shape)
        intervals[key] = paired(cont, release)
    return dict(counts=summary, continued_minus_released=intervals)


def report():
    jobs, _, _ = live.ledger()
    expected = live.code()
    data = {s: live.load(s, job, seconds, expected)[0] for s, (job, seconds) in jobs.items()}
    return dict(jobs={str(s): j for s, (j, _) in jobs.items()}, layout_count=live.N, sha256=live.TABLE,
                strict=analyze(data, "strict"), exact=analyze(data, "exact"), notes=[
                    "Exploratory analysis conditional on three checkpoints and their different random streams.",
                    "Each count is per layout except lanes, which count 8 attempts per layout.",
                    "Depth reads at 84 and 168 after retaining step 42. Restarts add eight attempts of 42.",
                    "Equal work uses the 84 reading only in addition to the retained 42 reading.",
                    "Recombine the original first eight answers with the last eight from wide for availability.",
                    "Selected rates use actual standalone banks. Each reader makes a separate choice.",
                    "Intervals use 20000 draws resampling 512 common blocks of 16 layouts.",
                    "No inference about the population of checkpoints, training recipes or unseen random streams."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True)+"\n")
