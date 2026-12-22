"""Exploratory C8 checks against sealed predictions and outcome flags.

Run with Python 3.6+ and NumPy from the normalized root. No model calls,
re-ranking or prediction edits. Emits only counts, summary statistics and hashes.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


JOB = "9851709"
AGG = "ad57ca008e801b60a7b43693979ee6f6332d6ba5dfa9509c67ef6e5136dcb2ce"
RECEIPTS = "155c77b7218ef6b20568c85e23dfd0fa81314125c862531db44c0624412e529d"
TEST = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"
N = 1000
ARMS = ("tied_mean", "tied_pair", "split_mean", "split_pair")
METRICS = ("exact", "strict", "shortest")
NAMES = ("padding", "wall", "blank", "start", "goal", "path")


def check(ok):
    if not ok:
        raise ValueError("C8 audit integrity failure")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_grids(path):
    raw = path.read_bytes()
    header = b"source,question,answer,rating\n"
    check(hashlib.sha256(raw).hexdigest() == TEST and raw.startswith(header))
    table = np.zeros(256, np.uint8)
    table[list(b"# SGo")] = np.arange(1, 6)
    cells = np.frombuffer(raw, np.uint8, offset=len(header)).reshape(N, 1807)
    x, y = table[cells[:, 1:901]], table[cells[:, 902:1802]]
    check(x.min() == y.min() == 1 and x.max() == 4 and y.max() == 5)
    return x, y


def changes(before, after):
    """Inputs [..., selector] where each last index is availability."""
    check(before.dtype == after.dtype == np.bool_)
    before = np.broadcast_to(before, after.shape)
    a, b = before[..., -1], after[..., -1]
    x, y = before[..., 0], after[..., 0]
    check(not ((x & ~a) | (y & ~b)).any())
    both = a & b
    new, lost = ~a & b, a & ~b
    gained, displaced = both & ~x & y, both & x & ~y
    out = dict(n=int(b.size), new=int(new.sum()), new_selected=int((new & y).sum()),
               lost=int(lost.sum()), lost_selected=int((lost & x).sum()),
               both=int(both.sum()), both_gained=int(gained.sum()),
               both_displaced=int(displaced.sum()),
               net_selected=int(y.sum())-int(x.sum()))
    check(out["net_selected"] == out["new_selected"]-out["lost_selected"]
          + out["both_gained"]-out["both_displaced"])
    return out


def corruption(x, grids, flags, choices):
    """One draw. x [maze, cell], grids [maze, 8, cell], flags [maze, 8, metric]."""
    bad = (grids != x[:, None]) & ~((x[:, None] == 2) & (grids == 5))
    valid, shortest = flags[..., 1], flags[..., 2]
    check(np.array_equal(valid, shortest & ~bad.any(-1)))
    row = np.arange(len(x))
    rejected = shortest & ~valid
    picked = rejected[row, choices]
    mask = bad[row, choices] & picked[:, None]
    pred = grids[row, choices]
    transitions = np.bincount(6*x[mask] + pred[mask], minlength=36)
    per_board = mask.sum(-1)
    check(int(transitions.sum()) == int(per_board.sum())
          and np.array_equal(per_board > 0, picked))
    counts = dict(n=len(x), shortest_slots=int(shortest.sum()), damaged_slots=int(rejected.sum()),
                  first_slot_damaged=int(rejected[:, 0].sum()), picked_damaged=int(picked.sum()),
                  strict_also_available=int((picked & valid.any(-1)).sum()),
                  one_cell_only=int((per_board == 1).sum()), bad_cells=int(mask.sum()))
    counts.update({NAMES[i//6]+"_to_"+NAMES[i%6]:int(v)
                   for i, v in enumerate(transitions) if v})
    return counts


def role_rows(grids, energy, choices, flags):
    """Two mixed orders [maze, order, slot, ...]. Return raw vectors for pooling."""
    # Orient AB and BA such that A is always before B, but preserve the
    # actual selected slot, including original tie-breaking.
    def align(x):
        return np.concatenate([x[:, 0], np.roll(x[:, 1], 4, axis=1)], 0)
    y, e, f = align(grids), align(energy), align(flags)
    index = np.concatenate([choices[:, 0], (choices[:, 1]+4) % 8], 0)
    row = np.arange(len(y))
    chosen = y[row, index]
    appears = (y == chosen[:, None]).all(-1).reshape(len(y), 2, 4).any(-1)
    check(appears[row, index//4].all())
    solved = f.reshape(len(y), 2, 4, 3).any(2)
    return dict(energy=e.reshape(len(y), 2, 4), index=index,
                appears=appears, solved=solved, picked=f[row, index])


def preference(parts):
    fields = {k:np.concatenate([v[k] for v in parts], 0) for k in parts[0]}
    e, index, appears = fields["energy"], fields["index"], fields["appears"]
    shared = appears.all(1)
    out = dict(n=len(index), median_energy_by_role=np.median(e, axis=(0, 2)).tolist(),
               median_paired_min_energy_A_minus_B=float(np.median(e[:, 0].min(1) - e[:, 1].min(1))),
               chosen_slot_A=int((index < 4).sum()), chosen_grid_shared=int(shared.sum()),
               chosen_grid_A_only=int((~shared & (index < 4)).sum()),
               chosen_grid_B_only=int((~shared & (index >= 4)).sum()))
    for i, metric in enumerate(METRICS[:2]):
        a, b = fields["solved"][..., i].T
        picked = fields["picked"][:, i]
        out[metric] = dict(A_only=int((a & ~b).sum()), B_only=int((b & ~a).sum()),
                           A_only_selected=int((a & ~b & picked).sum()),
                           B_only_selected=int((b & ~a & picked).sum()))
    return out


def audit(root):
    folder = root/"c8"/"jobs"/JOB
    check(sha(folder/"receipts.sha256") == RECEIPTS and sha(folder/"aggregate.json") == AGG)
    files = {}
    for line in (folder/"receipts.sha256").read_text().splitlines():
        digest, key = line.split()
        check(Path(key).name == key and key not in files and sha(folder/key) == digest)
        files[key] = digest
    d = json.loads((folder/"aggregate.json").read_text())
    check(d["deployment"]["job"] == JOB and d["deployment"]["test"] == TEST
          and files["outcomes.npz"] == d["outcomes"] and d["sealed"] == files["sealed.json"]
          and json.loads((folder/"sealed.json").read_text()) == d["deployment"]
          and tuple(d["arms"]) == ARMS and tuple(d["metrics"]) == METRICS
          and d["policies"] == ["aa", "ab", "ba", "bb"]
          and d["selectors"] == ["local", "vote", "energy", "available"])
    x, y = test_grids(root/"evaluate"/"data"/"test.csv")
    with np.load(folder/"outcomes.npz", allow_pickle=False) as data:
        banks = dict(zip(ARMS, data["roles"]))
        banks["original"] = data["original"]
    check(len(banks) == 5)
    errors, roles, seen = {}, {"split_pair":[], "split_mean":[]}, set()
    for rec in d["deployment"]["records"]:
        key, r = rec["name"], rec["repeat"]
        check((key, r) not in seen and key in banks and r in range(3))
        seen.add((key, r))
        name = "{}-{}.npz".format(key, r)
        check(files[name] == rec["bank"] and "grade-"+name in files)
        with np.load(folder/name, allow_pickle=False) as data:
            g, choices, energy = data["grids"], data["choices"], data["energy"]
        with np.load(folder/("grade-"+name), allow_pickle=False) as grades:
            flags = grades["flags"]
            check(np.array_equal(choices, grades["choices"]))
        n = 1 if key == "original" else 4
        check(g.shape == (N, n, 8, 900) and g.dtype == np.uint8 and g.max() <= 5
              and choices.shape == (N, n, 3) and choices.dtype == np.uint8 and choices.max() < 8
              and flags.shape == (N, n, 8, 3) and flags.dtype == np.bool_
              and np.array_equal(flags[..., 0], (g == y[:, None, None]).all(-1)))
        for j, p in enumerate(d["policies"][:n]):
            f = flags[:, j]
            picks = f[np.arange(N)[:, None], choices[:, j]]
            outcomes = np.concatenate([picks, f.any(1)[:, None]], 1)
            check(np.array_equal(outcomes, banks[key][j, r]))
            if j == 0 or key.startswith("split"):
                counts = corruption(x, g[:, j], f, choices[:, j, 0])
                bucket = errors.setdefault(key if not key.startswith("split") else
                                           key+"_"+("mix" if j in (1, 2) else p), {})
                for field, value in counts.items():
                    bucket[field] = bucket.get(field, 0) + value
        if key in roles:
            roles[key].append(role_rows(g[:, 1:3], energy[:, 1:3], choices[:, 1:3, 0], flags[:, 1:3]))
    check(len(seen) == 15)
    utility = {}
    for arm in roles:
        for j, p in ((0, "aa"), (3, "bb")):
            key = arm+"_mix_vs_"+p
            utility[key] = {}
            for i, metric in enumerate(METRICS[:2]):
                c = changes(banks[arm][j:j+1, ..., i], banks[arm][1:3, ..., i])
                ref = d["contrasts"][key]
                av, selected = ref["available_"+metric], ref["local_"+metric]
                check(c["new"] == av["gains"] and c["lost"] == av["losses"]
                      and c["new_selected"] + c["both_gained"] == selected["gains"]
                      and c["lost_selected"] + c["both_displaced"] == selected["losses"])
                utility[key][metric] = c
    return dict(exploratory=True, job=JOB, aggregate=AGG, test=TEST, receipts=RECEIPTS,
                outcomes=d["outcomes"], damage=errors, utility=utility,
                preference={k:preference(v) for k,v in roles.items()},
                notes=["Damage counts paper-shortest grids failing strict preservation. Token transitions count changed cells in such reader outputs only.",
                       "Original and tied use AA once. Mix pools AB and BA. Utility compares both orders to each homogeneous role repeated twice.",
                       "A/B are weight roles. Slot counts retain the original lowest-energy representative per repeated grid, first slot on ties.",
                       "Shared means the selected grid occurs in both halves. A_only and B_only count reference or valid route availability in just that half.",
                       "Energy summaries are descriptive. No rescaling, new decision or causal interpretation. All 1000 layouts recur across draws."])


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), indent=2, allow_nan=False))
