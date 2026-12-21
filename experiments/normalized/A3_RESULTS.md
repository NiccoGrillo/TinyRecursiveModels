# What the ten-checkpoint reader learned · 21 December 2026

**Learned selection helped on the original data. The proposed multiscale architecture lost its registered comparison.** Three independent EBR solvers trained on the original 1,000 Maze-Hard training examples. Each supplied training panels from ten moving averages at 5,000-update intervals. Three readers per solver trained on those cached panels for 9,600 updates apiece, using 800 training layouts and reserving the same other 200 for a final diagnostic. All used exact reference supervision. Only the final 50,000-update EBR model generated benchmark answers. [Protocols](LOCK.md) · [Reader training](A3_TRAIN.md) · [Implementation](SELECTION.md)

## Which rule returned the best answer?

On the separate 1,000 public test mazes, each solver produced eight attempts with outputs at steps 42, 84 and 168. This gives five rules the same 24 choices. The first three rules were trained on the same labels and identical samples. The multiscale model uses 1 × 1, 3 × 3 and 7 × 7 features and spatial residual blocks. The local model has one 3 × 3 stem, pointwise blocks and global pooling. Both use matched dense projection work. Counts uses a position-free input–output symbol histogram. All three have clock and energy inputs.

| Rule | Exact by seed 17 / 53 / 107 | Mean exact | Strict shortest | Any shortest | Scorer ms | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Multiscale | 88.4 / 87.4 / 89.8 | 88.53% | 94.43% | 94.47% | 0.250 | 178.45 |
| Local patches | 87.9 / 87.7 / 91.4 | 89.00% | 94.97% | 95.00% | 0.302 | 178.49* |
| Counts | 87.6 / 88.1 / 89.5 | 88.40% | 94.40% | 94.50% | 0.080 | 178.27* |
| Lowest energy | 85.6 / 84.8 / 86.8 | 85.73% | 91.53% | 91.53% | 0.035 | 178.22* |
| Whole-grid voting | 87.0 / 85.7 / 87.2 | 86.63% | 92.10% | 92.10% | 0.042 | 178.23* |

Exact requires the supplied grid. Strict requires any shortest route and preservation of all other cells. The published shortest-path metric allows some additional changes. All rows use depth 168 and 1,344 solver updates per layout. Synchronized GH200 time per maze uses batch 16 and includes final padding. Multiscale was measured directly end to end. Asterisks mark sums of measured generation and separately timed cached selection. CUDA warned that the container could not create a persistent kernel cache. All warmup replays and cached multiscale choices matched. Keep the 336-step, five-start reproduction at batch 1,000 in its [own table](evidence/evaluate.json).

## Interpretation

* The registered multiscale-minus-local exact difference was −0.467 percentage points. Fifteen answers improved and 29 worsened out of 3,000 paired decisions. Gains by seed were +0.5, −0.3 and −1.6 points. The 95% paired interval was [−0.900, −0.033] over 50,000 resamples of the 1,000 mazes keeping the fits together. The sign across fresh training runs is uncertain. Six strict gains and 22 losses explain the negative direction. Switching between two valid paths contributed only one net exact gain.
* Against minimum energy the multiscale reader gained 2.80 exact points with 96 gains and 12 losses. The strongest observed mean belonged to local, +3.27 points with 108 gains and ten losses. Local also beat voting by 2.37 points. The local comparisons are post hoc. Counts alone was within 0.13 points of multiscale. These data support learning to rank but give little evidence for needing extended spatial context.
* The bank contained the reference in 2,787 of 3,000 decisions. Local missed 117 of those. For strict success the ceiling was 2,886 and local missed only 37. In the other 114 strict failures, choosing a different answer from the same bank could not help. This motivates investigating how to generate better alternatives.
* Among the eight grids at step 42, 2,779 decisions already had the reference and 2,881 already had a strict solution. The later readings added only eight and five opportunities respectively. This is a retrospective upper bound. An early reader may still fail to recognize a good answer. Time and score the same frozen readers at early depth before inferring deployment efficiency.

Training job 9787808 used 798 seconds and scoring job 9789165 used 594 seconds on one GH200 each, 0.387 GPU hours together. The previously completed audit job 9774300 cost 5,293 seconds including all thirty solver banks. A fair comparison with equal additional solver training should charge the appropriate per-fit bank creation and deployed reader training. Extra controls and evaluation cost should remain visible separately.

[Training records](evidence/selector.json) · [Benchmark](evidence/score.json) · [Independent replay and exploratory contrasts](evidence/opportunity.json). To repeat the arithmetic, use `python -m experiments.normalized.verify_selection PRIVATE_SCORE_DIR` with the three private outcome files and the committed summary. No individual answers or weights are published.
