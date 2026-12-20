"""Offline opportunities in the original history-control 8 x 42 panels.

python -u opportunity.py SCORING RUN

This diagnostic uses shortest-route rules and the previously recorded strict
labels. It is not a candidate generator, a reader, or an inference procedure.
Output contains counts, distances and row numbers only, never raw puzzles.
"""
import argparse
from collections import deque
import csv
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import time

import numpy as np


TABLE = "f0d362f4438d94284859b25d570c2c0efabed45b14adb340099eb0763eee8a35"
SHARDS = {
    "9685004": (17, 0, "c3f957e70873355e84964101cb94dba43181193c4ad8391083a0a790b0bba32c"),
    "9685349": (17, 8192, "e4e401e5a8696554c99c5f2418b537cdca64925537a0d86b081ae4173970ada4"),
    "9685343": (53, 0, "129ba7eb339dfc07cb9f8c49ee49cb4de424e7869a236dd0095385ffb74525f6"),
    "9685353": (53, 8192, "de787cfb1463b06ea36fb8b1ceb7088bdbb22dadfc9b73e8e16c286a42390958"),
}
HALF, SIDE = 8192, 30
ALPHABET = "# SGo"
WALL, EMPTY, START, GOAL, PATH = range(1,6)
PAIRS = tuple(itertools.combinations(range(4), 2))


def cycles():
    """Distinct undirected edge sets of uniformly permuted four-source cycles."""
    out = set()
    for q in itertools.permutations(range(4)):
        ids = [PAIRS.index(tuple(sorted((q[i],q[i-1])))) for i in range(4)]
        out.add(tuple(sorted(ids)))
    return tuple(sorted(out))


CYCLES = cycles()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(path):
    check(digest(path) == TABLE, "wrong original held-out table")
    keys = ("question","answer")
    lut = bytes(ALPHABET.find(chr(i))+1 for i in range(256))
    with path.open(newline="") as fp:
        encoded = b"".join(row[k].encode("ascii") for row in csv.DictReader(fp) for k in keys)
    data = np.frombuffer(encoded.translate(lut), np.uint8).reshape((2*HALF, 2, SIDE*SIDE))
    check(data.min() > 0 and data[:,0].max() <= GOAL, "invalid symbols")
    return data[:,0], data[:,1]


def archive(root, job):
    seed, offset, sha = SHARDS[job]
    check(digest(root/"score.json") == sha, "wrong archive receipt")
    meta = json.loads((root/"score.json").read_text())
    check((meta["job"], meta["seed"], meta["offset"], meta["n"], meta["table"]) ==
          (job, seed, offset, HALF, TABLE), "wrong archive location")
    for name, key in (("private", "grids_sha"), ("groups", "groups_sha"),
                      ("selections", "selections_sha")):
        check(digest(root/(name+".npz")) == meta[key], f"{name} checksum mismatch")
    with np.load(root/"private.npz", allow_pickle=False) as f:
        grids = f["grids"][:,:8].copy()
    with np.load(root/"selections.npz", allow_pickle=False) as f:
        e = f["e"][:,:8].copy()
    with np.load(root/"groups.npz", allow_pickle=False) as f:
        strict, exact = (f[k][:,:8].copy() for k in ("strict", "exact"))
        check(np.array_equal(e, f["e"][:,:8]), "different energies after scoring")
    check(grids.shape == (HALF,8,SIDE*SIDE) and grids.dtype == np.uint8 and
          grids.max() <= PATH and e.shape == exact.shape == strict.shape == (HALF,8)
          and exact.dtype == strict.dtype == np.bool_ and np.isfinite(e).all(), "archive shape")
    return grids, e, strict, exact


@lru_cache(maxsize=8)
def edges(n):
    return tuple(tuple(i+di for di, legal in ((-n,i>=n), (n,i+n<n*n),
                   (-1,i%n>0), (1,i%n<n-1)) if legal) for i in range(n*n))


def graph(x):
    """Topologically ordered shortest-path DAG with incoming edges."""
    n = math.isqrt(len(x))
    check(x.ndim == 1 and n*n == len(x) and x.min() >= WALL and x.max() <= GOAL,
          "expected square maze")
    s, t = np.flatnonzero(x == START), np.flatnonzero(x == GOAL)
    check(len(s) == len(t) == 1, "expected one start and goal")
    s, t = int(s[0]), int(t[0])
    adj = edges(n)
    blocked = (x == WALL).tolist()
    d = [-1]*len(x)
    d[s] = 0
    queue, seen = deque([s]), []
    while queue:
        u = queue.popleft()
        seen.append(u)
        if u == t:
            break
        for v in adj[u]:
            if not blocked[v] and d[v] < 0:
                d[v] = d[u]+1
                queue.append(v)
    check(d[t] > 0, "disconnected endpoints")
    needed = {t}
    reverse = []
    for v in reversed(seen):
        if v != s and v in needed:
            pred = tuple(u for u in adj[v] if d[u] == d[v]-1)
            reverse.append((v,pred))
            needed.update(pred)
    return s, t, reverse[::-1]


def vote(grids, energy):
    """Four plurality drafts. Rotate the energy order to break ties four ways."""
    ordered = np.argsort(energy, kind="stable")
    weights = (grids[:,None] == grids[None,:]).sum(1)
    k, l = grids.shape
    result = []
    for i in range(k):
        priority = np.roll(ordered, -i)
        ids = priority[weights[priority].argmax(0)]
        result.append(grids[ids,np.arange(l)])
    return np.stack(result)


def costs(values, grids, votes, y):
    """Cellwise costs for a proposed value array, before shortest-path DP."""
    miss = grids != values
    pairs = np.stack([miss[a] & miss[b] for a,b in PAIRS])
    four = miss[:4].all(0, keepdims=True)
    ordinary = np.vstack((miss, votes != values, y != values))
    # Among minimum-invention completions, find the smallest possible Hamming
    # distance to each parent separately. Different ties can attain the two minima.
    by_endpoint = miss[np.array(PAIRS)].transpose(1,0,2)
    lex = (len(y)+1)*pairs.astype(np.int32)[None] + by_endpoint
    return np.vstack((pairs, four, ordinary, lex.reshape(-1,len(y)))).astype(np.int32)


def shortest(x, on, off, count):
    """Minimize each additive cost and count all minimizers for the first rows.

    Start with every position unmarked. Using an interior vertex replaces its
    local cost by the cost of the path token. Other positions keep their cost,
    including walls and both endpoints. Counts use arbitrary precision ints.
    """
    s,t,dag = graph(x)
    delta = (on-off).T.copy()
    delta[x != EMPTY] = 0
    distance = {s: off.sum(1, dtype=np.int32)}
    ways = {s: [1]*count}
    for v,pred in dag:
        a = pred[0]
        best, how = distance[a], ways[a]
        for u in pred[1:]:
            other, alt = distance[u], ways[u]
            how = [how[j] if best[j] < other[j] else
                   alt[j] if best[j] > other[j] else how[j]+alt[j] for j in range(count)]
            best = np.minimum(best, other)
        distance[v], ways[v] = best+delta[v], how
    return distance[t], ways[t]


def opportunity(x, y, grids, energy):
    """Evaluate the observed eight and the counterfactual first-four support."""
    check(grids.shape == (8, len(x)) and x.shape == y.shape and energy.shape == (8,),
          "misaligned problem and panel")
    sources = grids[:4]
    votes = vote(sources, energy[:4])
    off = costs(x, grids, votes, y)
    on = costs(PATH, grids, votes, y)
    n = len(PAIRS)
    # An optimistic path-union test ignores every off-path position, including
    # erroneous marks that neither donor can remove. It is not recombination.
    raw, ways = shortest(x, np.vstack((on, on[:n])),
                        np.vstack((off, np.zeros_like(off[:n]))), n)
    pair, all4 = raw[:n], raw[n]
    single, plurality = raw[n+1:n+9], raw[n+9:n+13]
    check(raw[n+13] == 0, "the archived label is not a strict shortest route")
    union = raw[-n:]
    lex = raw[n+14:-n].reshape(2,n)
    check(np.array_equal(lex//(len(x)+1), np.stack((pair,pair))), "lexicographic costs")
    changes = lex % (len(x)+1)
    # Of the changes to A, exactly d_AB require a symbol supplied by neither.
    # The rest must copy B. Repeat for the reverse direction.
    borrowed = changes - pair
    parent = single[np.array(PAIRS)].min(1)
    check((pair >= 0).all() and (pair >= all4).all() and (union <= pair).all()
          and (pair <= parent).all() and (borrowed >= 0).all(), "unsupported distance order")
    widths = np.array([np.sum(sources[a] != sources[b]) for a,b in PAIRS])
    uniform = np.array([count/(1 << int(h)) if d == 0 else 0.
                        for count,h,d in zip(ways,widths,pair,strict=True)])
    check((uniform >= 0).all() and (uniform <= 1).all(), "invalid crossover probability")
    ref = np.array([((sources[a] != y) & (sources[b] != y)).sum() for a,b in PAIRS])
    check((pair <= ref).all(), "reference distance")
    return dict(single=single, pair=pair, all4=all4, union=union, votes=plurality,
                borrowed=borrowed, reference=ref, disagreements=widths, uniform=uniform,
                low_energy=np.int8(energy[:4].argmin()))


def summaries(data, mask):
    """Summarize solver-layout records. All feasibility tests are hindsight."""
    def take(name):
        return data[name][mask]
    def hist(values):
        bins,counts = np.unique(values, return_counts=True)
        return {str(int(b)):int(c) for b,c in zip(bins,counts,strict=True)}
    own = take("single")[:,:4]
    fresh = take("fresh")
    pair = take("pair")
    minimum = pair.min(1)
    best = own.min(1)
    four = take("all4")
    exact = pair == 0
    good = exact.any(1)
    votes = take("votes")
    sums = lambda z: int(z.sum())
    cyc = exact[:,np.array(CYCLES)].any(2)
    random_p = take("uniform")[:,np.array(CYCLES)]
    # One independent fair crossover per cycle edge. Stable for very small p.
    total = np.zeros_like(random_p[:,:,0])
    for p in random_p.transpose(2,0,1):
        total += (1.-total)*p
    union = (take("union") == 0).any(1)
    voter = (votes == 0).any(1)
    borrow = take("borrowed").min(1)
    return dict(records=len(own), unique_layouts=len(np.unique(take("layout"))),
        four_fresh=sums(fresh), first_vote=sums(votes[:,0] == 0), four_votes=sums(voter),
        path_union=sums(union), union_but_impossible=sums(union & ~good),
        any_pair=sums(good), pair_01=sums(exact[:,0]), supported_pairs=sums(exact),
        by_supported_pair_count=hist(exact.sum(1)),
        canonical_pair=sums((take("reference") == 0).any(1)),
        expected_cycle_oracle=float(cyc.mean(1).sum()),
        expected_uniform_crossover=float(total.mean(1).sum()),
        four_way_only=sums((four == 0) & ~good), any_four=sums(four == 0),
        novel_needed=sums(four > 0), beyond_vote=sums(good & ~voter),
        four_way_beyond_vote=sums((four == 0) & ~voter),
        both_fresh_and_pair=sums(fresh & good), pair_only=sums(good & ~fresh),
        fresh_only=sums(fresh & ~good), neither=sums(~fresh & ~good),
        beats_nearest_distance=sums(minimum < best),
        best_nearest_vote_distance=hist(votes.min(1)), best_nearest_single_distance=hist(best),
        low_energy_single_distance=hist(own[np.arange(len(own)),take("low_energy")]),
        best_pair_distance=hist(minimum), four_way_distance=hist(four),
        gap_to_best_single=hist(best-minimum),
        supported_pair_min_borrow_from_either=hist(borrow[exact]))


def summarize(d):
    n = len(d["layout"])
    m = np.ones(n,dtype=bool)
    groups = {"all":m, "fresh_failed":~d["fresh"], "fresh_solved":d["fresh"]}
    groups.update({str(s):d["seed"] == s for s in (17,53)})
    return {name:summaries(d,k) for name,k in groups.items()}


def main(root, run):
    tic = time.monotonic()
    run.mkdir(parents=True, exist_ok=True)
    check(not (run/"summary.json").exists(), "use a new directory")
    x,y = table(root/"test.csv")
    observations = []
    for job,(seed,offset,_) in SHARDS.items():
        grids,e,strict,exact = archive(root/"shards"/job, job)
        ix = np.flatnonzero(~strict[:,:4].any(1))
        check(np.array_equal((grids == y[offset:offset+HALF,None,:]).all(2),exact),
              "panel order changed")
        for j in ix:
            i = offset+j
            row = opportunity(x[i], y[i], grids[j], e[j])
            check(np.array_equal(row["single"] == 0, strict[j]), "regraded strict bits differ")
            check((row["borrowed"][:,row["pair"] == 0] > 0).all(), "single-parent success")
            row.update(seed=seed, layout=i, fresh=bool(strict[j,4:].any()))
            observations.append(row)
        print("checked", job, len(ix), "initial failures", round(time.monotonic()-tic,2))
    d = {k:np.stack([r[k] for r in observations]) for k in observations[0]}
    check(len(observations) == 1121 and int(d["fresh"].sum()) == 334, "historical coverage changed")
    summary = summarize(d)
    path = run/"opportunities.npz"
    np.savez_compressed(path, **d)
    info = dict(script=digest(Path(__file__)), table=TABLE, shards=SHARDS,
                seconds=time.monotonic()-tic, python=platform.python_version(), numpy=np.__version__,
                pairs=PAIRS, cycles=CYCLES, records_sha=digest(path),
                solver_layouts=4*HALF, layouts=2*HALF, results=summary,
                interpretation="Reused archive. Exact offline opportunity only. No learned recovery measured.")
    tmp = run/"summary.tmp"
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    tmp.replace(run/"summary.json")
    print("summary", json.dumps(summary["all"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scoring", type=Path)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    main(args.scoring, args.run)
