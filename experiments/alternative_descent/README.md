# Can energy descent use two partial answers?

[Fourteen-page notebook](../../docs/parallel_hypotheses/notebook.pdf) · [Architecture](DESIGN.md) · [Critics and alternatives](REVIEW.md) · [Locked comparison](LOCK.md) · [Replay](REPRODUCE.md)

The goal is better whole-problem performance with a recurrent architecture that learns which guesses to try and which parts of the results to keep. This is the first whole-model Maze-Hard continuation in this line. All 1,910,476 parameters of each interacting model, including the 1,773,064-parameter EBR backbone, can change. Earlier [Sudoku gains](../parked_trial/README.md) were on a frozen TRM with learned guidance.

**First verdict.** The 808-maze comparison failed. The complete [primary scores and early interventions](evidence/progress.json) give 87.31% opposed, 87.50% free direction, 88.68% continued serial and 87.62% released. The gap versus serial is −1.36 points [−2.91, +0.15]. The [five starts](evidence/availability.json) have at least one correct answer in 89.88% of opposed trials versus 91.71% of serial trials. The conditional architecture lost candidate coverage. Suppressing messages traded 36 gains against 38 losses. Additional replays are in flight.

At 168 steps per start the continued serial solver beat the release by 1.55 points [0.37, 2.72] in a planned secondary comparison with one fit. We are testing this separately on [independently generated mazes](../maze_transfer/LOCK.md).

![Training recovery and controls](training.svg)

**Training correction.** All five initial fits completed. Every arm recorded zero exact answers in its last 100 training segments. A [training-only audit](evidence/labels.json) reproduced all 1,000 labels using the directional priority described in [EBR Appendix D](https://arxiv.org/pdf/2611.08977#page=20). Transforming the supplied labels disagreed with that rule on 6,062 of 8,000 examples, despite preserving valid shortest routes. [AS-TRM Table 15](https://arxiv.org/pdf/2612.19383#page=27) reports a related failure. We retained the failed snapshots. All five [corrected fits](RECOVERY.md) finished on original labels before the first evaluation. See the [complete training history](evidence/history.json).

1. Begin with the released EBR solver. Run 27 ordinary steps.
2. Learn which positions to emphasize. At each position, construct two updates favoring opposite answers and retain a neutral comparison. Move all three memories under the same noise for two steps, restoring the original conditioning for the second.
3. Learn which changes to bring back at each position. The updated state decides the next interventions. Repeat the two-step round and take three ordinary recovery steps. The loss at the end can change the very first proposal.
4. Repeat for eight passes. Choose the lowest-energy of five final answers. Each puzzle costs 1,680 core updates plus additional learned computations, decoding and selection. All models get five starts and the same core work. Elapsed time is a separate comparison.

[GPU checks](evidence/checks.json) establish native replay, final-loss gradients and an exact neutral replay. They also show that a large visible initial change can disappear after release. These are engineering checks only. The [first manifest](evidence/manifest.json) and [corrected manifest](evidence/recovery.json) pin job IDs, hashes, parameters, training recipe and the locked comparison. The first 192 test mazes have earlier project exposure. The remaining 808 decide the result.
