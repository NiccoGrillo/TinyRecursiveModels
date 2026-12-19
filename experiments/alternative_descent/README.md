# Can energy descent use two partial answers?

[Fourteen-page notebook](../../docs/parallel_hypotheses/notebook.pdf) · [Architecture](DESIGN.md) · [Critics and alternatives](REVIEW.md) · [Locked comparison](LOCK.md) · [Replay](REPRODUCE.md)

The goal is better whole-problem performance with a recurrent architecture that learns which guesses to try and which parts of the results to keep. This is the first whole-model Maze-Hard continuation in this line. All 1,910,476 parameters of each interacting model, including the 1,773,064-parameter EBR backbone, can change. Earlier [Sudoku gains](../parked_trial/README.md) were on a frozen TRM with learned guidance.

**Verdict.** The 808-maze comparison failed. The complete [scores and interventions](evidence/original.json) give 87.31% opposed, 87.50% free direction, 88.68% continued serial and 87.62% released. The gap versus serial is −1.36 points [−2.91, +0.15]. The [five starts](evidence/availability.json) have at least one correct answer in 89.88% of opposed trials versus 91.71% of serial trials. The conditional architecture lost candidate coverage. Suppressing messages traded 36 gains against 38 losses.

At 168 steps per start the continued serial solver beat the release by 1.55 points [0.37, 2.72] in a planned secondary comparison with one fit. We are testing this separately on [independently generated mazes](../maze_transfer/LOCK.md).

![Measured cost and accuracy](performance.svg)

![Training recovery and controls](training.svg)

**Training correction.** All five initial fits completed. Every arm recorded zero exact answers in its last 100 training segments. A [training-only audit](evidence/labels.json) reproduced all 1,000 labels using the directional priority described in [EBR Appendix D](https://arxiv.org/pdf/2611.08977#page=20). Transforming the supplied labels disagreed with that rule on 6,062 of 8,000 examples, despite preserving valid shortest routes. [AS-TRM Table 15](https://arxiv.org/pdf/2612.19383#page=27) reports a related failure. We retained the failed snapshots. All five [corrected fits](RECOVERY.md) finished on original labels before the first evaluation. See the [complete training history](evidence/history.json).

1. Begin with the released EBR solver. Run 27 ordinary steps.
2. Learn which positions to emphasize. At each position, construct two updates favoring opposite answers and retain a neutral comparison. Move all three memories under the same noise for two steps, restoring the original conditioning for the second.
3. Learn which changes to bring back at each position. The updated state decides the next interventions. Repeat the two-step round and take three ordinary recovery steps. The loss at the end can change the very first proposal.
4. Repeat for eight passes. Choose the lowest-energy of five final answers. Each puzzle costs 1,680 core updates plus additional learned computations, decoding and selection. All models get five starts and the same core work. Elapsed time is a separate comparison.

[GPU checks](evidence/checks.json) establish native replay, final-loss gradients and an exact neutral replay. They also show that a large visible initial change can disappear after release. These are engineering checks only. The [first manifest](evidence/manifest.json) and [corrected manifest](evidence/recovery.json) pin job IDs, hashes, parameters, training recipe and the locked comparison. The first 192 test mazes have earlier project exposure. The remaining 808 decided the result. All 1,000 have now informed decisions.

![Paired effects and message interventions](comparison.svg)

## What the interventions changed

Withheld alternatives still cost the full amount of work. All copies execute with the same perturbations. The reader receives a neutral record in place of each withheld alternative. In the displacement test the messages are delivered at the wrong positions. The following contrasts are intact minus replay, measured in percentage points on 808 mazes, two training seeds and two draws, with paired 95% intervals.

| Replay | Exact | Difference | Interval | Gains / losses |
|---|---:|---:|---:|---:|
| Both withheld | 87.38% | −0.06 | [−0.65, +0.53] | 36 / 38 |
| A withheld | 87.41% | −0.09 | [−0.40, +0.22] | 12 / 15 |
| B withheld | 87.59% | −0.28 | [−0.87, +0.31] | 29 / 38 |
| Displaced | 87.10% | +0.22 | [−0.28, +0.71] | 31 / 24 |

Among 407 observations where the selected start lacked any correct answer immediately before the final write, the full system finished correctly four times. All four were also solved by the replay withholding both messages. The complete trajectory differs under replay. The evidence cannot identify the effect of just the final write.

The [post-hoc pool check](evidence/final_pool.json) looks at every start. Across 3,232 observations, 2,914 sets contained an exact answer in one of the last fifteen guesses. The five final guesses contained an exact answer 2,905 times. Nine sets lost the opportunity. No new set gained one. At half depth seven lost and three gained, with two selected. Even retaining both recorded depths and the final pre-merge answers gives 2,933/3,232, or 90.75% exact availability. Fully independent continued serial attempts had 91.71% at the longer depth. A better selector still needs better source material.

**Cases picked after inspection.** Indices refer to zero-based official data rows. On row 609, serial had ten exact answers across both draws. Neither opposing fit found even a strict shortest route in any of its twenty combined endpoints. On 660 there were five exact pre-merge opportunities and again no strict final answer. On 255 neither serial draw had a strict candidate. Both opposing models selected exact answers in both draws, as did their neutral replays. Approaches can fail differently even without useful communication.

## The stronger rivals

The [serial depth analysis](evidence/depth.json) found that extending the five serial starts from 168 to 336 steps produced no new sets with an exact answer and lost two. Energy selection gained seven correct answers and lost 17. On these puzzles the same work in ten independent 168-step starts gave 725/808 exact after selection. This was an exploratory pooling of the two draws, with ten energy readings.

At the shorter clock in 31 of the 50 observations won by continued serial over the release, both pools contained the exact answer. The same was true of 10 of the 25 losses. The scores and candidates both changed. On row 817 both methods had four exact and one other valid shortest answer in the same start positions, yet only continued serial chose an exact one. Row 897 reverses the selection. This is consistent with selecting available exact answers more often. A causal claim about the scoring function would require identical candidates.

A [mixed bank](evidence/mixed_pool.json) of five attempts from each solver at the shorter clock used opposite draw streams to avoid coupling their starts. Over the two assignments it contained an exact answer 94.00% of the time. A bank retaining only each solver's local winner could reach at most 91.09%. Neither percentage is deployable accuracy. On row 621 the release supplied a solution that the other model did not, but its final energy was higher than those of the unsuccessful model. Comparing the raw values of different energy functions would discard the answer. That led to a [trained judge common to all candidates](../trajectory_reader/LOCK.md).

## Failed protocol and cost

The [earlier D4 training](evidence/d4.json) produced zero exact answers in every trained arm on the 808 puzzles at both clocks. Even strict shortest was zero at full budget for serial and opposed. Free width had one strict success across 3,232 repeated trials. This is a failure of that training recipe. The two protocols changed both the inputs and the target convention. The audit identifies a source of inconsistency, with no causal isolation of the entire collapse.

The [accounting](evidence/accounting.json) covers four checks including one startup failure, ten complete fits and 27 evaluations. Total 40,300 GPU-seconds, about 11.19 GPU-hours. The longest single request used 3,090 seconds. The peak was five outstanding jobs. The shared release is charged once. Checkpoints, underlying puzzles and prediction grids remain private. All reported policies use one GH200 per evaluation.
