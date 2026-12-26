# Can fresh starts replace a different solver?

26 December 2026 · Exploratory reanalysis of [C9](C9_RESULTS.md) · [Counts and intervals](evidence/c9_matched.json) · [Code](c9_matched.py)

**On mazes where all eight attempts failed, a different EBR recovered 48.89% of groups with four fresh attempts. The original EBR recovered 10.28% on exactly the same fresh starts.** This estimates how much a second set of weights can help after a known failure. At inference we do not know which groups failed. The relevant gain for an unconditional eight-attempt system was **1.64 percentage points in availability** and **1.28 points in reader returns**.

## What was measured

We used only the original EBR controls in Isambard job 9870774. The learned A and B roles in C9 are excluded. Each of three independently trained EBRs (training seeds 17, 53, 107) ran 50,000 updates on the original 1,000 Maze-Hard training mazes. For each of 1,000 public test mazes, each solver produced three draws of eight attempts at 42 steps. A strict solution is any shortest route preserving all other cells. Availability means at least one such grid among the candidates. The [local reader](A3_RESULTS.md) picks one grid for the returned score. Recovery below uses availability alone.

The [earlier replay](evidence/c9_recovery.json) compared a fresh draw of the same solver with a different solver using the original failed draw. That answers a practical retry question. Here we change **only the weights** between retries. For each of the 360 failed groups, take slots 5–8 of each of the two remaining draws. Run both comparisons at the original solver's [stream](c9_live.py), where [the deployments](mix_roll.py) already paired the initial states and all 42 noise updates. Each retry costs 168 additional solver steps. No solver was run again.

| How we identify a hard case | Distinct mazes | Same solver | Different solver | Paired gain in points, descriptive 95% interval |
|---|---:|---:|---:|---:|
| Eight misses in one draw, test each other draw | 97 | 74 / 720 (10.28%) | 704 / 1,440 (48.89%) | +38.61 [30.73, 47.27] |
| Eight misses in each of two draws, test the remaining draw | 71 | 14 / 295 (4.75%) | 267 / 590 (45.25%) | +40.51 [31.48, 50.83] |

Each target quartet has two possible partners. We average their individual outcomes, giving the same-solver control weight two. We never pick the better partner. In the first row partners won 605 paired comparisons and lost 49. The second row is a sensitivity check on overlapping data. It never uses the target draw for eligibility. Screening all three draws would make a same-solver recovery impossible by construction.

| Failing solver | Same, four fresh | Next seed, same starts | Previous seed, same starts |
|---|---:|---:|---:|
| 17 | 29 / 266 | 125 / 266 (53) | 162 / 266 (107) |
| 53 | 26 / 256 | 134 / 256 (107) | 101 / 256 (17) |
| 107 | 19 / 198 | 91 / 198 (17) | 91 / 198 (53) |

A screen favors replacing the solver that just failed. Even a uniformly stronger solver would benefit from that comparison. The following test removes the screen.

## What fits in the original 336 solver steps?

Keep the first four attempts, then use four from the same or another solver on every maze. Each attempt has depth 42. We ran two groups in sequence for depth 84, plus one reader call. Each mixed row pools both orders, three draws and 1,000 mazes. A second EBR costs another full training and checkpoint. The reader belongs to the first solver.

| Training seeds | First solver alone, eight | Second alone, eight | Four each, either order |
|---|---:|---:|---:|
| 17 and 53 | 2,867 / 3,000 | 2,872 / 3,000 | 5,833 / 6,000 (97.22%) |
| 53 and 107 | 2,872 / 3,000 | 2,901 / 3,000 | 5,871 / 6,000 (97.85%) |
| 107 and 17 | 2,901 / 3,000 | 2,867 / 3,000 | 5,872 / 6,000 (97.87%) |

All three pairs beat both constituents on observed strict availability. Pooling pairs gave 17,576 / 18,000 (97.64%) versus 8,640 / 9,000 (96.00%). There were 357 gains and 61 losses across the 18,000 paired comparisons, **+1.64 points [1.25, 2.07]**. The reader returned 17,304 / 18,000 (96.13%) versus 8,537 / 9,000 (94.86%). These two systems do not exchange any information while solving.

**Why mixing can help.** Fix a maze. Let $q_s$ and $q_t$ be the probabilities that four native attempts by each solver find a valid answer. With independent, exchangeable quartets, the mixed advantage over averaging the two homogeneous eight-attempt systems is

$$
\frac{(1-q_s)^2+(1-q_t)^2}{2}-(1-q_s)(1-q_t)
=\frac{(q_s-q_t)^2}{2}.
$$

This is an expectation for the unscreened comparison. It does not imply a gain over the better constituent. If one solver were always better, using it alone would be at least as good in expectation. The observed pair results motivate examining which solver succeeds on which maze.

## How far could changing noise dependence alone go?

Fix **one maze and one trained solver**. Suppose its eight native attempts are independent with the same strict success probability $p$. A procedure could make their noise dependent while preserving each attempt's distribution. More generally, suppose the changed group still has at most $8p$ expected successes for this specific maze and solver. No independence is required for the changed group. The [pass-at-k union bound in QuasiMoTTo, `3](https://arxiv.org/html/2607.01179#S3) limits availability to $\min(8p,1)$.

We can estimate a conservative ceiling from three independent native draws without estimating $p$ separately for every layout. Put $r=(1-p)^8$. The improvement over native sampling satisfies

$$
\Delta \le \min(8p,1) - (1-r)
\le r\min(8p,1)
\le \frac{r(1-r^2)}{1-(7/8)^{16}} .
$$

The middle inequality follows from $(1-r)(1-\min(8p,1))\ge0$. For the last step, $1-(1-p)^{16}$ is concave, hence above the chord from 0 to $1/8$, and increasing thereafter. The numerator is the probability that a given group misses and at least one of two independent groups succeeds. This makes the right side estimable even with few draws. The same argument applies to width $K$ with $R$ independent panels by replacing 8 with $K$, 16 with $K(R-1)$ and $r^2$ with $r^{R-1}$.

* **Preserve each attempt's success probability.** Of 9,000 native groups, 93 missed while another draw succeeded (360 misses minus 89 solver–maze pairs missing three times). The estimated upper bound is **1.17 points [0.86, 1.51]**. The mixed gain minus this estimate is **+0.47 [0.05, 0.90]**.
* **Preserve the full law of each quartet.** Let $q$ denote four-attempt success. The gain from correlating two otherwise unchanged quartets is at most $\min(q^2,(1-q)^2)\le q(1-q)$. The final expression is half the probability that two independent native quartets disagree on success. They disagreed 176 times in 9,000 pairs, giving **0.98 points [0.77, 1.19]**. The mixed gain minus this estimate is **+0.67 [0.27, 1.08]**.

These are estimated bounds in expectation. Positive dependence within the native baseline or replaying the same noise across panels could invalidate them. The implementation uses separate random streams and disjoint noise slices. The 93 informative events come from only 65 solver–maze pairs. The fits are fixed, strict was secondary in C9 and we developed these analyses after examining the public test. The small lower margin needs independent confirmation. A policy can preserve **overall** accuracy while changing success probabilities for particular solver–maze pairs. The estimate leaves that possibility open, including for repulsion or steering.

## What C11 can distinguish

In 106 solver–maze pairs, all three first quartets missed. On their 318 decisions the native second quartet succeeded 23 times. The partners succeeded 303 times across both choices, for a net $303-2\times23=257$ of the 296 gains. The other 39 came from mazes where the first quartet sometimes succeeded for that solver. This retrospective subdivision uses outcomes from all three draws.

A generator may therefore benefit from seeing a recurring error even when replacing the four donors with another draw on the same maze changes little. Under independent draws and fresh auxiliary noise, write $M(P)$ for failure of donor group $P$ and $a(P)$ for the conditional success probability of its guided quartet. At a fixed maze and solver, expected availability with intact versus independently swapped donors differs by $\operatorname{Cov}(M(P),a(P))$. When donor failure is nearly constant, the swap has little room to detect a benefit. The observed cyclic swap can fluctuate. Keep the [C11 decision rule](C11_LOCK.md) unchanged and report both its Solo Team and swap contrasts, including how often donor grids actually changed.

## Reproduce

From the repository root with NumPy installed, run `python -m experiments.normalized.c9_recount`. It reproduces both screens, the full gain, both estimated ceilings, their differences and paired intervals using only [61 anonymous count patterns](evidence/c9_layout_counts.csv). Each pattern has a frequency in layouts. No private files, models or GPU are needed. The patterns retain the dependence among comparisons within each layout. They cannot verify raw predictions or solver identities.

With access to the private directory of nine grade files and their original receipt, verify the count patterns independently and replay the full analysis.

```sh
python -m experiments.normalized.c9_recount --grades "$C9_GRADES"
python -m experiments.normalized.c9_matched "$C9_GRADES" > /tmp/c9_matched.json
diff -u experiments/normalized/evidence/c9_matched.json /tmp/c9_matched.json
```

We resample the 1,000 whole mazes 50,000 times, preserving all fits, draws, partners and paired counts. Recompute the denominator in every resample for the screened ratios. The intervals cover layout variation conditional on these fits. They do not account for training randomness, repeated test inspection or choosing this analysis after the fact. The saved control fingerprint covers all ordered per-slot grades and local picks, without saving any grid in Git.
