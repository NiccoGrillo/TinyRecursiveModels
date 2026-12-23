# C10 · Can learned changes recover missing routes?

23 December 2026 · [Protocol](C10_LOCK.md) · [Design and training](C10_RUN.md) · [Verified jobs](evidence/c10.json) · [Evaluation 9899059](evidence/c10_results.json) · [Interactive results](../../docs/parallel_hypotheses/results.html#benchmark)

**Slots missed both criteria.** It made strict solutions available in 13 more decisions and returned 20 fewer than ordinary sampling. The paired change in availability was +0.43 percentage points (95% interval −0.17 to +1.07). The change in returns was −0.67 points (−1.30 to −0.03), negative in each draw. Intervals resample whole mazes and describe one generator fit on a repeatedly examined test set.

## Matched Maze-Hard comparison

All four generators finished 50,000 updates on the original 1,000 training mazes. Each trained through ten frozen checkpoints of EBR seed 17. The local reader trained on that EBR's predictions. Evaluation used three matched draws on the same 1,000 public test mazes, or 3,000 decisions per row. Every decision used eight starts of 42 steps, 336 total in two successive groups, with the first four starts unchanged. Only the last four vary. Strict success requires any shortest route preserving all other cells. The reader chooses one grid. The original and two-solver controls reproduced the earlier scores and the protected predictions matched.

| Last four attempts | Strict found | Strict returned | Retrieved when available | Exact returned | GH200 ms / maze |
| --- | ---: | ---: | ---: | ---: | ---: |
| EBR 17 again | 95.57% | 94.13% | 2,824 / 2,867 (98.50%) | 88.10% | 45.95 |
| Static · one fixed query | 95.63% | 93.07% | 2,792 / 2,869 (97.32%) | 87.30% | 50.18 |
| Board · one maze-conditioned query | 95.30% | 94.00% | 2,820 / 2,859 (98.64%) | 87.70% | 50.14 |
| Codes · four fixed queries | 95.70% | 93.87% | 2,816 / 2,871 (98.08%) | 88.07% | 50.14 |
| Slots · four maze-conditioned queries | 96.00% | 93.47% | 2,804 / 2,880 (97.36%) | 87.67% | 50.14 |
| Independent EBR 53 | 97.30% | 95.87% | 2,876 / 2,919 (98.53%) | 89.53% | 45.99 |
| Independent EBR 107 | 97.90% | 95.63% | 2,869 / 2,937 (97.68%) | 89.77% | 45.99 |

Batch 16 times include live selection. Slots cost an extra 4.19 ms per maze (+9.1%). An independent EBR requires a second set of solver weights. The 8 × 42 comparisons use our deployment on the original split.

## When the first four failed

The first four supplied a strict solution in 2,831 decisions. Of the remaining 169, ordinary sampling solved 36 and Slots solved 49. The local reader returned 18 and 12 respectively. Independent EBRs 53 and 107 solved 88 and 106. Individual strict success in the last four dropped from 91.04% to 86.58% with Slots.

Against the complete eight-start control, Slots added 32 opportunities and removed 19. The reader recovered nine of the 32. It had returned eleven of the 19. Where both groups had a solution, it gained eleven and lost 29. This accounts for all 20 fewer returns. In 28 decisions the only ordinary success belonged to a changeable attempt. Slots retained it in twelve and replaced it in one, leaving fifteen without a solution.

The prespecified reader control fixed all energy values at 600 on the same grids. This also changes how duplicates are handled. For Slots, retrieval on the 49 rescues rose from 12 to 47, but misses when the first four held a solution rose from 39 to 80. Overall strict returns fell to 93.27%. On the two-solver grids this control returned 97.10% with partner 53 and 97.67% with partner 107, versus 95.20% for ordinary sampling. These secondary readouts have no independent live timing.

## Did the proposed mechanisms help?

* Supplying another maze to the generator alone reduced coverage by one decision, from 2,880 to 2,879. Mixing four queries versus repeating one across regroupings of identical proposals yielded 11,507 versus 11,506 successes in 12,000 correlated decisions. These controls give little support for maze-specific complementarity.
* The stability rule at steps 7 and 21 found 95.27% and returned 93.50%, versus 95.43% and 93.73% for random protection. Of 120 ordinary attempts that failed at 21 but succeeded at 42, Slots retained 86, stability retained 88 and random protection retained 90. Losing such a trajectory removed the last solution in two, one and zero decisions respectively. This subset uses ordinary trajectories in hindsight. The protection rule saved no steps.

Prioritize learning to recover a missing route while preserving sole successes. C10 rewarded individual solves. A future test could train directly on the additional solutions contributed to a fixed group, with matched fresh starts and the frozen reader as controls. The present evidence does not justify scaling the stability rule.
