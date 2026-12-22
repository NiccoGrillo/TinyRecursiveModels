# Which eighth answers help, and where should we test them?

22 December 2026 · [Analysis](coverage_audit.py) · [Aggregate results](evidence/c6_coverage.json) · [Notebook](../../docs/parallel_hypotheses/results.html#cooperative/coverage)

**Recommendation.** Put the original Maze-Hard training regime first for the next prototype. Measure what a reader can return from two independently trained solvers before introducing another communication mechanism. Retain generated layouts for a fresh replication, diagnosis of rare failures and a separate extra-data study. These are exploratory analyses of previously scored files. No new training or evaluation on the reserved C6 confirmation set occurred.

## First review · Does the private correction avoid repeats?

[The private model](c6_model.py) replaces all seven histories with copies of its own early predictions. The model cannot look up what the team just proposed. During [training](c6_objective.py), six of eight examples are failures of the frozen team. On those cases a same-noise original solver provides a preservation or repair target. The remaining two have a small retention loss. There is no penalty for matching another grid. The training distribution can teach a bias toward routes that help this particular team.

Compare the private grid to the original eighth Energy-Based Reasoner (EBR) grid, at fixed noise, on all 272 development layouts where the same first seven attempts failed. A repeat is an exact match to any of the seven full grids. Thus every repeat here is wrong.

| Original EBR → private | Repeated error | Different error | Valid route | Total |
|---|---:|---:|---:|---:|
| Repeated error | 95 | 24 | 26 | 145 |
| Different error | 6 | 44 | 5 | 55 |
| Valid route | 5 | 8 | 59 | 72 |
| Total | 106 | 76 | 90 | 272 |

Private gained 26 valid routes from repeats and lost five in the reverse direction, a net +21. Changes between two answers both distinct from the seven cost three net. This explains the entire +18 rescue difference arithmetically. It cannot identify what caused the model to change. Among 169 layouts where both attempts failed, there were 24 repeat-to-different-error switches and six in reverse. The proportion of different answers that were valid was 90/166 for private and 72/127 for EBR. These subsets differ, so that comparison is descriptive.

On the other 65,264 layouts the team already had a route. Private produced 5,425 distinct wrong grids compared with 3,382 for EBR. Extra variation can burden selection. The [frozen reader](evidence/c6_results.json) missed nine available solutions compared with six, leaving 15 extra returned solutions overall. The private advantage emerged in follow-up comparisons after the full model failed. One training seed cannot establish replication.

## Second review · What changes with standard training?

We used [standard EBR checkpoints](../normalized/LOCK.md) trained from scratch on the original 1,000 unaugmented mazes, 50,000 updates each, seeds 17, 53 and 107. These are separate from C6, which also used generated training data and a route verifier. All numbers below measure whether any of eight step-42 outputs contains the desired answer on the 1,000 public test mazes. No learned selector was evaluated on the proposed combinations. The [published EBR protocol](https://arxiv.org/html/2611.08977v1#A4) reports exact agreement and any shortest path. Our strict measure additionally requires unchanged non-route cells. All 2,000 [original mazes](../normalized/evidence/ties.json) admit multiple shortest routes.

| Eight starts at 42 steps | Exact available | Difference, 95% interval in points | Strict available | Difference, 95% interval in points |
|---|---:|---:|---:|---:|
| One fit | 92.63% | Reference | 96.03% | Reference |
| Seven from one fit, one from another | 94.30% | +1.67 [1.22, 2.13] | 97.37% | +1.33 [0.93, 1.75] |
| Four from each of two fits | 94.98% | +2.35 [1.83, 2.88] | 97.68% | +1.65 [1.22, 2.12] |

For each ordered pair of distinct fits keep the first four or seven attempts of A and take the other positions from B. Contrast with A alone. All six ordered pairs count equally. Each single-fit baseline appears twice. The 6,000 paired decisions cover only 1,000 distinct mazes. Each of 50,000 bootstrap resamples keeps all decisions for a maze together. Intervals condition on those fits and draws. Different fits used different noise streams. Averaging over all four-of-eight subsets from each fit gives 95.02% exact availability and 97.69% strict. This checks sensitivity to slot order. No measurement here establishes a latency gain or a change in returned accuracy.

There is an unusual training constraint. All three final EBRs supplied the exact answer somewhere among eight starts at step 42 for every one of their 1,000 training mazes. The [ten-checkpoint audit](../normalized/evidence/reader.json) finds one exact miss across 15,000 panels from checkpoints 30k–50k. Most earlier failures come from very immature or unstable solvers. A reader can train on mixed panels, but an eighth specialist needs failures of the retained group. Mining only memorized layouts from final solvers risks an empty training signal. Earlier checkpoints alone can select atypical errors.

## Priority order · proposed experiments

1. **Benchmark the actual decision.** Use the three existing fits and the same frozen local reader for all arms within each pairing. Compare eight starts from A with four from A and four from B at 42 steps, plus a seven-and-one diagnostic. Match each slot's initialization and noise across choices, preserve original order and deduplicate only the visible answers. Use A's reader throughout each ordered pair. Include two separate four-start calls to A as a packing control. Cross-fit energy scales could confound the reader, so also report an energy-free voting control. Measure one returned exact match per maze per configuration, then strict and any shortest, coverage and reader errors. Time end to end on the same GH200, same batch size. Charge both 50k fits and the reader. Include the official 1 × 336 and 5 × 336 energy policies separately and a 4 × 84 depth control. Never compare availability with a paper's returned score.
2. **Learn specialization inside one solver.** If the reader can capture a reproducible gain, try a shared recurrent backbone with a small role-specific correction to its energy function. Preserve an unmodified role. Give the second role independent noise and train on cases where the first role tends to miss the supplied answer. Obtain failures on original training mazes using held-out folds, with a predeclared train-only pilot to measure signal. If the role learns from multiple solvers, use aligned probabilities at the interface, since latent coordinates may vary across fits. Compare the same correction with matched training on ordinary examples, a shuffled assignment of which cases receive extra weight, and a noise-only control calibrated on training data to produce similar variation. Compare with the independent two-fit system at equal inference work and report parameter and training cost. If added coverage fails to reach the final answer, prioritize selection and calibration before widening. If the gain disappears under matched noise, reconsider the diversification hypothesis.
3. **Use fresh generated data to test generalization.** Freeze models and policy before one disjoint natural replication, initially 8,192 layouts for a point-scale effect, revisiting power with the observed paired discordance. Use a much larger sample for a C6-sized effect. Keep the 262,144 C6 confirmation layouts reserved. The public test is a repeatedly inspected benchmark. Avoid optimizing over its cases. For the private mechanism, test a separately trained constant-strength correction near 0.66 and compare with ordinary hard-example training on matched data. Evaluate on a second team to separate general hard-maze ability from specialization to one team's mistakes.

The two-fit system is an ensemble baseline. [Stochastic multiple choice learning](https://arxiv.org/abs/1606.07839) already trains groups to cover alternatives. [BatchEnsemble](https://arxiv.org/abs/2002.06715) already uses low-cost member-specific modifications. A useful research contribution would demonstrate that a shared recurrent solver can learn to cover its own failures and return the extra solutions under a controlled budget.

## Reproduce

From the repository root run `python -B -m experiments.cooperative.coverage_audit C6_ROOT A3_SCORE_DIR` with the private C6 root containing eval-dev and mirror-dev, and the original A3 directory containing the three sealed outcomes files. This is CPU scoring of saved predictions. It checks hashes, original selections, time ordering and the C6 route grades before building aggregate tables. The public calculation uses only saved correctness flags. It cannot recover new reader decisions.
