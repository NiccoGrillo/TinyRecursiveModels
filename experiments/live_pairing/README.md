# Two cells once under a live Sudoku work limit

**Decision on 17 December 2026.** The two-cell action passed the planned comparisons. A learned advantage over simpler rules did not. Read the [six-page explanation](../../docs/parallel_hypotheses/notebook.pdf) for intuition. The [protocol](PROTOCOL.md), [raw job ledger](evidence/live-cluster.json), [paired report](evidence/report.json) and [reproduction guide](REPRODUCE.md) are the technical record.

We tested 49,152 fresh certified training-set originals using one frozen public step 16275 TRM. This is a whole-puzzle comparison, separate from the [fixed-site study](../symbol_pairing/README.md). No new fitting. Each pool of 64 starts with six ordinary steps per row and has 640 further active row-steps, including all guesses. Exit easy puzzles early. Charge all eligible puzzles, with at most 126 steps apiece. The [previous work schedule](../clocked_trials/PROTOCOL.md) tries the leader and runner at a single cell, advancing the original four steps between these pairs. At the second funded pair only, the candidate reader scores the two earlier released attempts separately and averages the scores. It chooses two of the four most ambiguous blanks and assigns the same two leading digits at each site in one of two groupings. Both copies get one conditional and one released step. Following trials use the ordinary schedule and the parent stays protected. All policies start with every clue. No decision sees a solution.

## Results

All 49,152 final grids count. 35,590 puzzles retired at six and 7,298 were funded at the changed action. The 50 eligible puzzles with an already exact saved grid remain included. The separate readers are the three frozen shared-map `add` models from the preceding study. Results average their individual performances, each operating on its own. We use 10,000 paired resamples of the 48 full execution waves, each with sixteen independent pools. Intervals quantify variation across the new puzzles conditional on three fits. All reported differences use unrounded scores.

| Policy | Whole grids solved | Accuracy | Active steps per puzzle | Physical steps per puzzle | Seconds per 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating single | 46,368 | 94.336% | 14.543 | 18.336 | 6.268 |
| Repeat a one-cell pair | 46,385 | 94.371% | 14.678 | 17.482 | 5.962 |
| Separate scores, two cells once | 46,442 | 94.486% | 14.615 | 17.404 | 5.957 |
| Two cells using current probabilities | 46,446 | 94.495% | 14.617 | — | — |

![Final exactness as a function of active solver steps and elapsed time](performance.svg)

Physical steps include padding every dispatch to multiples of 64. Timing includes data transfer, scheduling, reading the trials and returning host answers after warmup, with CUDA synchronization. The table shows medians across waves, averaged across seeds for the two-cell policy. The 1,024-step ceiling covers active TRM work per pool. The reader has additional cost. The single policy used fewer active steps than the learned policy and more padded steps. There is no established wall-clock improvement over repeat. Only the principal comparisons were timed independently. Other policies shared the unedited parent calculations.

| Paired comparison with separate reader | Extra grids, seeds 17 / 47 / 83 | Mean gain in points | 95% interval |
| --- | ---: | ---: | ---: |
| Repeat a one-cell pair | 62 / 59 / 50 | +0.116 | [0.031, 0.203] |
| Alternating single | 79 / 76 / 67 | +0.151 | [0.019, 0.286] |
| First selected cell alone | 61 / 51 / 50 | +0.110 | [0.025, 0.195] |
| Second selected cell alone | 70 / 63 / 59 | +0.130 | [0.070, 0.189] |
| One leader per copy at different sites | 63 / 44 / 48 | +0.105 | [0.041, 0.168] |
| Opposite grouping, same cells | 46 / 33 / 21 | +0.068 | [−0.018, 0.151] |
| Same cells, untrained trial products | 11 / 4 / 7 | +0.015 | [−0.026, 0.053] |
| First trial only | 4 / 8 / −3 | +0.006 | [−0.033, 0.050] |
| Trained parent without trial inputs | −12 / 4 / −28 | −0.024 | [−0.071, 0.024] |
| Parent with non-query digits locally shuffled | −18 / −12 / −30 | −0.041 | [−0.084, 0.004] |
| Untrained trial products selecting sites | 2 / −1 / −10 | −0.006 | [−0.070, 0.058] |
| Current probabilities selecting sites | 1 / −2 / −11 | −0.008 | [−0.075, 0.060] |

The paired gains/losses vs repeat were 187/125, 184/125 and 174/124. Against alternating singles they were 551/472, 553/477 and 545/478. All three seeds gained on 142 of the same puzzles and lost on 110 of the same puzzles vs repeat. These are net improvements with individual costs. The direction held against both selected sites tested separately and the split leaders. The benefit of the specific learned grouping remains unresolved.

## What could explain the effect?

**Simpler rule.** For two cells let A ≥ a and B ≥ b be their leading and second probabilities. The difference between the aligned and crossed sums of products is (A − a)(B − b) ≥ 0. So the current-probability rule need only select the pair maximizing AB + ab and put the leaders together. All 7,298 decisions were aligned. It chose the same action as the separate reader just 22.7%, 24.1% and 24.8% of the time. This prespecified rival used no earlier trial response for this decision. Its secondary comparisons gave +61 solves vs repeat and +78 vs alternating. It still runs the first pair and retains the best answer. The difference from the learned model is uncertain. We favor it as a simple benchmark, without claiming it is optimal.

**Two counterexamples found in review.** On original 1,582 (`43e31d2bb9082ac2`), every trained seed crossed sites three and four, missing after 86, 70 and 78 active steps. Keeping the leaders together at those same sites solved at step 18. On original 1,588 (`5414bda53a156ddb`), all seeds successfully crossed sites two and four at 18. The current rule grouped leaders together and failed after 74. The first-trial-only reader also solved that second case. Both ordinary baselines missed both puzzles.

**Retirement.** The immediate advantage vs repeat was +64, +36 and +57 saved grids. Later changes added −2, +23 and −7. Work changed on 2,511, 2,566 and 2,563 puzzles, all within the funded subset by construction. The fixed per-puzzle allowance diagnostic lost 0.977 points vs repeat. It asymmetrically prevents recovery on puzzles that repeat happened to solve early. In an exploratory audit, repeat saved an exact grid that the learned action missed immediately on 635, 644 and 632 puzzles. Of those, 618, 625 and 615 had only 18 steps under repeat. The live reader recovered 536, 544 and 536, vs only 11, 13 and 11 when capped. This explains nearly the entire live-minus-capped difference. The cap is a diagnostic of denied work. It does not estimate a pure causal contribution of reallocation.

## Boundaries and resources

The positive result concerns changing one action with adaptive retirement. Neither the primary comparison nor the diagnostics demonstrate learned communication or lasting revision of the parent. There is no native leaderboard or cross-domain comparison. Exclude these new originals from future assessment. The previous 896 reserved puzzles remain sealed. The next mechanism test must let an unsuccessful attempt alter later computation while matching whole answer access and retaining the simple probability rule.

All four Isambard jobs 9529440–9529443 ran successfully on one GH200 120 GB each, with PyTorch 2.8 development build nv25.05. They used 2,352 allocated GPU-seconds (0.653 GPU-hours) and 6,193,664 physical backbone row-steps including warmup and the shared control execution. Peak allocated tensor memory 4.95 GiB. Maximum four concurrent jobs. Each requested one hour and the longest used 598 seconds. Every one of the 48 waves matched independent execution for all four checked paired policies. See the [reproduction notes](REPRODUCE.md) for what was shared and the exact checks.
