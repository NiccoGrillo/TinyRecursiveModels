# C9 · Complementary search persisted, but the complete system lost

23 December 2026 · [Protocol](C9_LOCK.md) · [Jobs](C9_RUN.md) · [Verified results](evidence/c9_results.json) · [Scoreboard](../../docs/parallel_hypotheses/results.html)

**One network can learn roles that help on different mazes. Both roles lost individual accuracy on average, and the transferred reader often chose the weaker answer.** The generation criterion required gains over each role and the original EBR in every seed. Seed 107 missed the last comparison. The complete system returned fewer references than the original EBR in all three seeds.

## What was held constant

All four jobs finished 50,000 updates on the original 1,000 Maze-Hard training puzzles. C9 gives A and B separate attention and feed-forward output matrices in both energy blocks. It retains the [C8 architecture](C8_LOCK.md) and restores the original EBR loss, independent rows and independent stopping decisions. Each attempt uses the same role throughout. This stores 2.30 million parameters and activates 1.77 million per attempt. A separate seed-17 control shared all weights and returned 88.97% exact and 95.43% strict.

We used the final moving averages. On each of the 1,000 public test mazes, each method generated eight attempts of 42 steps. The first solver's [local reader](A3_RESULTS.md) for that seed selected one answer. It trained only on original EBR outputs, which may favor that model. Three training seeds and three draws gave 9,000 decisions per homogeneous policy. We averaged both role orders or both donor choices for mixed policies, giving 18,000 decisions. Intervals resample whole layouts with all predictions together. They describe these fits on a repeatedly examined benchmark.

| Source of eight attempts | Exact found | Exact returned | Strict found | Strict returned | GH200 ms / maze |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original EBR | 92.67% | 88.59% | 96.00% | 94.86% | 45.62 |
| C9 A only | 91.38% | 86.87% | 95.43% | 94.57% | 45.68 |
| C9 B only | 90.70% | 84.58% | 94.59% | 91.54% | 45.63 |
| C9 four A and four B | 93.81% | 84.86% | 96.89% | 91.77% | 45.62 |
| Four each from two separately trained EBRs | 95.09% | 89.85% | 97.64% | 96.13% | 45.62 |

Found means at least one grid among eight passed. Returned measures the reader's choice. Strict accepts any shortest route with all other cells intact. Times include warm generation and selection, batch 16 and padding, two serial groups of four, 84 sequential and 336 total solver steps. Two separate EBRs require twice the solver training and storage.

## What replicated

| Training seed | Mixed minus A only, exact found | Mixed minus B only | Mixed minus original | Exact returned minus original |
| --- | ---: | ---: | ---: | ---: |
| 17 | +2.45 | +3.25 | +1.48 | −8.13 |
| 53 | +1.78 | +3.58 | +2.68 | −0.38 |
| 107 | +3.05 | +2.48 | −0.75 | −2.67 |
| Mean and paired 95% interval, points | +2.43 [1.87, 3.02] | +3.11 [2.50, 3.75] | +1.14 [0.34, 1.96] | −3.73 [−4.79, −2.67] |

Mixing gained 2.77 points over the average of A-only and B-only. That average was 1.63 points below the original solver. At seed 107 the loss of 3.52 points exceeded the 2.77-point benefit of combining roles. Averaging one attempt at a time across seeds and noise slots, exact rates were 85.03% for original EBR, 81.46% for A and 78.46% for B.

The [cross-draw analysis](evidence/c9_audit.json) repeats the C8 procedure on each fit. On four matched starts where only A found the reference, A found it on 79–88% of fresh groups and B on 25–36%. Where only B succeeded, B repeated at 83–84% and A at 26–34%. These are repeated observations of the same layouts. This shows stable differences in which puzzles the roles solve. It does not identify a semantic strategy or establish communication.

## Why selection lost

C9 made 711 references newly available and lost 506 against the original EBR across 18,000 paired decisions. That is a net gain of 205. The reader missed 1,610 available references against 734 for the repeated original baseline, giving 671 fewer exact returns overall. Of the 1,610 misses, 724 were other valid routes and 886 failed strict. At seed 17 all 355 selected shortest routes failing strict changed the goal. Another strict solution was available in 353 cases.

At seed 53 only A supplied the reference 328 times and only B supplied it 202 times. The reader recovered 5 and 162 respectively. Median energies were 389 and 204. The [reader](../answer_archive/budget.py) uses energy in its features, scoring and handling of repeated grids. On the exact same grids, all original choices replayed. Replacing every energy by 600 yielded 84.76% exact and 92.53% strict. Equalizing the two group means per puzzle while keeping within-group differences raised exact returns to 86.58% (+1.72 points [1.09, 2.35]) and strict to 94.06% (+2.29 [1.77, 2.84]). Exact decreased at seed 107. These secondary results isolate a ranking problem and leave a gap to the baseline.

## Earlier numbers and next test

The first baseline draw at seed 17 reproduced 884 exact answers, the same as the [earlier one-draw comparison](evidence/mix.json). The [C8 comparison](C8_RESULTS.md) averaged three draws at seed 17, giving 88.10%. C9 repeated these and added seeds 53 and 107. The [width study](WIDTH_RESULTS.md) used newly trained readers and different draws. Its strongest 32 × 42 result used four times the solver work. C8's 95.12% found and 86.88% returned compare to C9's 93.78% and 79.97% at the same seed. The C8 ordinary-loss fit gave 94.70% and 86.95%. These comparisons change the training schedule. One fit per condition cannot separate causal effects.

After scoring, we recombined saved slot grades across the original EBR and one C9 role, averaging A and B and both orders. Reference availability was 94.77% (+0.96 points [0.47, 1.47] over mixed C9) and strict availability was 97.41%. This exploratory comparison needs two trained solvers and supplies no deployed selection or speed result. It motivates keeping an intact original trajectory alongside a small learned, puzzle-conditioned modification. Compare that modification with static and shuffled codes before increasing the number of roles.

Run [c9_audit.py](c9_audit.py) with the two C8 audit modules in the normalized Isambard root to reproduce the additional checks. Recomputing from the saved slot grades reproduced all point estimates, primary intervals, decisions and reader replays. Across NumPy versions 1.26.4 and 2.2.6, the upper bootstrap bound for the secondary ensemble-minus-original availability comparison moved by 0.006 points. The report retains the cluster estimate.
