# W1 · What should another 168 solver steps buy?

22 December 2026 · [Protocol](WIDTH_LOCK.md) · [Run record](WIDTH_RUN.md) · [Verified results](evidence/width_results.json) · [Notebook](../../docs/parallel_hypotheses/results.html#next)

Take eight 21-step attempts on a Maze-Hard puzzle. Either give them 21 more steps each, or start eight more attempts. Each policy spends 336 solver steps. The reader chooses one completed grid. Exact match requires the supplied reference. Strict success also accepts another shortest path when all other cells remain intact.

Each of three EBR solvers trained for 50,000 updates on the original 1,000 training mazes. We trained one new local reader per solver for 9,600 updates on predictions from ten checkpoints and 800 of those mazes. These readers saw 21-step grids during training and never see a step count. The baseline uses the new reader too. We ran three matched draws on the same 1,000 public test mazes, giving 9,000 decisions per single-model schedule.

## Primary comparison

| Attempts × steps | Exact available | Exact returned | Strict returned | GH200 ms / maze |
| --- | ---: | ---: | ---: | ---: |
| 4 × 84 | 91.06% | 88.43% | 94.16% | 49.21 |
| 8 × 42 | 92.61% | 89.04% | 95.01% | 48.92 |
| 16 × 21 | 93.51% | 89.44% | 95.48% | 48.42 |

Sixteen short attempts improved exact returns by **0.40 percentage points** over eight longer attempts (paired 95% interval +0.07 to +0.74). The changes by solver were −0.27, +0.87 and +0.60 points. This missed the prespecified requirement for a gain on every solver. Exact availability rose for all three.

Among 714 cases where the first eight attempts missed the reference at step 21, only restarting recovered 106, only continuing recovered 30, both recovered 24 and neither recovered 554. Continuing lost five references already present. The net benefit of restarting was 81 more available references. The reader delivered 36 extra exact returns. This supports a search benefit. It provides little evidence for widespread destruction of correct answers with depth.

All three schedules executed groups of four in sequence, giving 84 sequential updates. Times average warmed generation and selection over 136 layouts per solver on draw one at batch 16 including padding. Shorter individual trajectories gave little wall-clock advantage here.

## What changes with two independently trained solvers?

We replaced the second half of the attempts, held the noise and first solver's reader fixed, and used all six ordered pairs. That gives 18,000 decisions on the same 1,000 mazes. This costs a second set of solver weights and training. At 8 × 42, exact returns rose from **89.04% to 90.38%** (+1.33 points, interval +0.88 to +1.81). At 16 × 21 they went from **89.44% to 89.17%** (−0.27 points, interval −0.81 to +0.27).

The exploratory [decision audit](evidence/width_choices.json) separates two ways an exact return can change. If only one panel contains the reference, did the reader use it? When both contain it, did a different choice help or hurt?

| Change after replacing half the attempts | 8 × 42 | 16 × 21 |
| --- | ---: | ---: |
| Newly available references / actually selected | 571 / 337 | 541 / 222 |
| References removed / previously selected | 109 / 54 | 82 / 29 |
| Both panels contained the reference | 16,561 | 16,750 |
| Within those cases, exact returns gained / lost | 237 / 280 | 237 / 479 |
| Net change in available references | +462 | +459 |
| Net change in exact returns | +240 | −49 |

Of the 479 displaced exact answers at 16 × 21, 267 became other valid shortest routes and 212 failed the strict test. At 8 × 42 those counts were 222 and 58. Thus alternatives that satisfy the task explain part of the gap.

The effect of adding a second solver on exact returns was 1.61 points larger at 8 × 42 than at 16 × 21 (interval +0.94 to +2.28). The difference in availability gains was +0.02 points (−0.27 to +0.30). Holding attempt count at 16 and increasing depth from 21 to 42 also increased the benefit of mixing by 1.11 points (+0.47 to +1.77), at twice the solver work. Reader transfer and the quality of competing answers remain possible explanations.

## How much can the reader improve?

At 16 × 21 with two solvers, 17,668 of 18,000 decisions included a strict solution and 17,198 returned one. The difference of 470 decisions (2.61 points) is an upper bound on the improvement available from choosing among those grids. At 8 × 42 the corresponding gap was 213 decisions (1.18 points).

The [reader error counts](evidence/width_choices.json) separate choosing a different shortest route from failing the strict check. Among 1,240 missed references at 16 × 21, the reader chose a different valid route 794 times and failed strict validity 446 times. Another 24 decisions had a valid alternative but no reference and the reader failed the strict check. Thus 446 + 24 = 470.

For the next test, train otherwise identical readers on the same training grids from two solvers. Group grids by solver for one reader and mix them within each set for the other. Match the mazes, grid counts, labels, depths and updates. Compare both with the original reader on identical held-out candidates. Track strict and exact returns, incorrect switches and latency. This would test the effect of mixing while controlling for exposure to the second solver.

## Larger budget

At 1,344 steps, one solver at 32 × 42 beat 8 × 168 by 0.76 points on exact returns, with gains on every fit. Two solvers at 32 × 42 reached 90.98% exact and 97.43% strict, the highest observed rates in this sweep. These are secondary observations on a repeatedly examined test set.

Run [width_choices.py](width_choices.py) in the normalized Isambard root to reproduce the audit from the verified Boolean outcomes. All intervals resample 1,000 layouts 50,000 times keeping fits, donors and draws together. Only the original primary comparison was decisive. [C8](C8_LOCK.md) was fixed before these scores arrived. If its mixed roles improve availability only, test a reader trained on both roles using training predictions before changing the solver again.
