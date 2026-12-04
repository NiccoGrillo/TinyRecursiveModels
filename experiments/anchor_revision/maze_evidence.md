# Maze-Hard fixed-point replay

Four of four registered boards were fully correct at their last observation. Only two reached the prespecified step-100 gate. They had 1,150 traversable, nonendpoint cells between them. All 225 on-path and 925 off-path predictions were correct and unchanged for steps 81–100. All exceeded 0.95 at step 100 under both the six-token training StableMax and conventional softmax readouts. None subsequently switched. The denominator for recovery of a wrong anchor is zero. These rows support a statement about stability on already-solved boards and give no estimate of the benefit of anchoring. The 1,150 cells are nested within two mazes.

| Official test row | Open cells | On path | Final update | Terminal full-board exact | Terminal normalized residual | Next stepsize |
|---|---:|---:|---:|---|---:|---:|
| 0 | 586 | 110 | 97, native halt | Yes | 0.09424 | 0.99609 |
| 1 | 581 | 117 | 274, native halt | Yes | 0.09912 | 0.92578 |
| 2 | 569 | 108 | 400, audit cap | Yes | 0.39453 | 0.93359 |
| 3 | 514 | 118 | 29, native halt | Yes | 0.09619 | 1.00000 |

At step 100 row 2 was already fully correct, with normalized residual 0.89453. Its decisions remained stable as its hidden state continued to evolve. A single evaluation iteration applies the native two-block tied map once, computes the maximum tokenwise relative infinity-norm proposal residual and then blends proposal and old state with the current board's stepsize. Patience determines the subsequent damping. Class readouts follow that update and do not influence it. Model-card accuracy (87.0%, best restart seed of six) used 1,000 boards with batch-level stopping and a 35,000-step cap. The replay used the first four rows, identical restart seed per board, batch size one, MPS BF16, and a 400-step observation window. GPU and CPU generators need not give identical initial tensors.

## Reproduction

Use official [FPRM source at b291252](https://github.com/nilskiKonjIzDunava/fprm/tree/b291252387b2656d7a7bc2719d9317e6d812b283), with the [released Maze checkpoint and all_config.yaml](https://huggingface.co/fixed-point-reasoners/fprm/tree/63d448e82a5649700a22b0d4bafd97893667e1b6/maze) and [official test.csv](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/tree/549754de3d67eebe57b6b22c7d226b9412d55b07) placed in its root. The configuration names its legacy wrapper. The released GitHub source uses the current wrapper name and separate train/eval damping parameters; the replay explicitly sets the latter. Weight loading is strict. On the audit host the checkout and checkpoint are in work/maze-fprm-native, and the per-step logits in work/maze-fprm-traces. File SHA-256 values are recorded in maze_results.json. Reproduce with:

```sh
python maze_trace.py /path/to/fprm /path/to/maze-traces --device mps
python maze_score.py /path/to/maze-traces maze_results.json
```

## Consecutive follow-up on 60 additional official test parents

The follow-up used every original CSV row from 4 through 63 inclusive, as registered before those runs. All 60 traces and all prescribed landmark analyses completed. Fifty-three terminated natively and seven reached the observation cap. At the endpoint, 49/60 outputs matched every reference token and 33,400/33,859 passable nonendpoint cells matched. An input space character is the only eligible cell. Counts include 6,675 on-route and 27,184 off-route reference targets. The cohort excludes the initial four. The file is the released test split; this deterministic contiguous slice does not sample puzzles at random or establish independence from prior benchmark tuning.

The table conditions on boards with at least one subsequent update. An initially wrong cell may approach the reference temporarily and then leave it. The endpoint columns use its last observed token. A sustained correction requires 20 consecutive correct reads strictly after the landmark. Median delay describes the first sustained run among qualifying cells. All cell outcomes use the reference route.

| Update | Eligible boards | Route cells | Correct / wrong | Correct → wrong at end | Wrong → correct at end | Wrong with 20-step opportunity | Sustained correction | Earliest onset step / median delay |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 60 | 33,859 | 33,408 / 451 | 55 | 47 | 451 | 46 | 9 / 1 |
| 20 | 56 | 31,663 | 31,210 / 453 | 8 | 2 | 411 | 1 | 21 / 1 |
| 100 | 34 | 19,357 | 18,930 / 427 | 2 | 12 | 427 | 8 | 101 / 1 |

The confidence filter adds two conditions: unchanged argmax throughout the preceding 20 observations (all eight at step 8) and a top-token score of at least 0.95. Compare readout definitions within the same landmark and board. The six token logits enter both normalizations.

| Update | Score | Stable correct / wrong | Correct ever switched | Wrong ever reached reference | Correct → wrong / wrong → correct at end |
|---:|---|---:|---:|---:|---:|
| 8 | StableMax | 22,508 / 35 | 1 | 7 | 0 / 7 |
| 8 | Softmax | 22,538 / 36 | 7 | 8 | 6 / 8 |
| 20 | StableMax | 21,027 / 28 | 0 | 0 | 0 / 0 |
| 20 | Softmax | 21,028 / 28 | 0 | 0 | 0 / 0 |
| 100 | StableMax | 18,897 / 343 | 1 | 0 | 0 / 0 |
| 100 | Softmax | 18,915 / 370 | 1 | 1 | 0 / 0 |

All seven early sustained StableMax corrections persisted to the endpoint. Onset could be as early as update 9, with median delay three updates. Six were on row 40 and one on row 62. The 35 early reference mismatches occurred across ten boards. The late 343 stable high-confidence mismatches occurred across ten boards, with as many as 78 on one board. At step 20, 26/28 stable wrong cells had 20 later observations; at steps 8 and 100 the opportunity counts were 35/35 and 343/343. Step 100 had 26 already halted boards. Counts across time therefore concern different board populations and different prior stability windows. Randomness used one fixed restart seed per board. Cells sharing a board and update share a trajectory.

### Route validity and the interpretation of a changed cell

A post-hoc graph check evaluated whether the terminal predictions themselves were shortest routes. Breadth-first search computed distance and counted distinct shortest routes in each input. A candidate had to preserve walls and endpoints, label every open cell as space or route, and mark exactly one connected, branch-free start-to-goal path of minimum length. All 60 reference solutions passed. Every board in this cohort admitted multiple shortest routes. There were 52/60 geometrically valid terminal shortest routes, including three that missed the released reference (rows 25, 40 and 50). Six of the seven early StableMax reference corrections belonged to row 40, which ended on a valid alternative route. Freezing its earlier cells might change other predictions and even the final route. These traces measure agreement with a particular route and cannot determine the effect of freezing a cell.

The Sudoku setting has a different interpretation when its clues uniquely determine a solution. Maze-Hard can reveal learned persistence and revisions under the same FPRM family, but multiple good paths can disagree locally. A prospective Maze intervention would need both reference-exact and geometric-validity endpoints and a path-level matched control. Enforcement of permanent early commitments is unsupported by the Maze follow-up. Learned score calibration and causal viability of provisional commitments remain separate questions.

### Comparison with released solvers

FPRM trained on the nonaugmented Maze-Hard 1,000-board training split. Its model card reports 86.6% mean and 87.0% best over six evaluation-restart seeds on all 1,000 test boards, evaluated in two batches with an up-to-35,000-update budget. Small batches change the maximum-residual stopping condition. Neither 49/60 nor 52/60 reproduces that number. FRM v3's separate Maze-Unique benchmark has unique paths, and its previous endpoint-prediction carry is trained using detached inference rollouts. Table 1 reports peak Maze-Unique 99.9% and Sudoku-Extreme 99.5%; Table 2 reports three-seed means 98.0% and 99.2% respectively. The Maze-Hard and Maze-Unique percentages cannot be ranked against one another. [FPRM card](https://huggingface.co/fixed-point-reasoners/fprm/tree/63d448e82a5649700a22b0d4bafd97893667e1b6/maze) · [Flow Reasoning Models v3, §§2–4 and Appendices A–B](https://arxiv.org/pdf/2606.29150v3)

The FPRM Sudoku and Maze checkpoints also differ in learned weights, convolution dimensionality, outer memory dynamics through their learned map, output vocabulary, evaluation damping, soft confidence thresholds in the two audits, and characteristic stopping depths. For Sudoku the causal question is whether a registered intervention can preserve the capacity for useful changes on unique answers. For Maze it is whether an intervention preserves a connected shortest route. Per-cell recurrence traces on either task do not establish a parallel-hypothesis mechanism or distinguish a learned commit/revoke controller from self-conditioning and recurrent damping.

Reproduce the follow-up with the same files and environment as the first run:

```sh
python maze_trace.py /path/to/fprm /path/to/maze-followup --device mps --followup
python maze_followup.py /path/to/maze-followup maze_followup_results.json.gz
python maze_path_validity.py /path/to/maze-followup maze_followup_validity.json
```

### Independent assessment across experiments

At the Sudoku FPRM step-100 landmark, five highly concentrated, stable reference mistakes came from two parents. Three matched the reference at the endpoint and one had an observed ten-update continuous correction. A local write on an outcome-identified witness can test sensitivity of that specific trajectory. It cannot estimate how often a deployable rule would choose the right site or direction on a new board. On the 256-board TRM comparison, the primary paired effect was −3/256 with an interval from −10/256 to +3/256, and the learned relation scorer matched its unary, zero-message and donor controls on the exact endpoint. Agreement with a naive confidence baseline and transportability to an independently trained checkpoint are distinct empirical claims. Together the studies document particular revisions and constrain a hard commitment rule. They provide no positive task-level evidence that a learned anchor should control a larger training run.
