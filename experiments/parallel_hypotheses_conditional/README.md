# Learned conditional propagation on Sudoku

**Decision, 28 November 2026.** On 256 previously unused original puzzles, the two-hypothesis solver and the equally trained, equal-factor-update serial solver each solved the same six boards in all three seeds. Every one of the six was already solved before training, and ordinary naked/hidden singles solved all six in two or three sweeps. The 113-parameter model missed the registered 5% minimum capability threshold (6/256 = 2.34%). This experiment therefore gives no reason to extend this solver to a GH200 run.

## Computation and evidence

Each variable stands for “this digit fills this cell.” The model receives four sets of mutually exclusive propositions from the Sudoku cell, row, column and box constraints. An update computes each proposition's strongest competitor in each set, then passes it through learned linear coefficients, a nonlinear residual, and a damping gate. After four iterations the case policy chooses an unresolved blank and proposes its two most probable digits. Two conditional executions share parameters, apply their own hypothetical digit for three updates, and predict branch viability. Their weighted message states form the starting point for four more updates on the original puzzle. The serial competitor uses all fourteen updates on the original puzzle, including the same early-readout and verifier supervision. Its intermediate loss occurs after ten total updates rather than seven on each conditioned path. Both arms use the same 113 parameters, initial weights, training batches and number of updates. Their gradients, state distributions, selection overhead and elapsed latency differ. The provisional digit is a strong finite unary bias, so an execution can in principle override it.

The engine encodes the supplied exactly-one relations and starts with competitive inhibitory messages. These are substantial domain priors. Only a proposal matching the source answer receives a positive-branch completion loss; both proposals receive a viability target derived from that single answer. This assumes each original board has a unique solution. This experiment did not verify uniqueness. With multiple completions an endpoint mismatch alone cannot establish incompatibility. Wrong branches are not assigned invented target completions. The top-two proposals need not be exhaustive. Index-based tie resolution in proposal selection can break permutation symmetry of the policy.

| Seed | Case exact | Serial exact | Blank accuracy, case | Blank accuracy, serial | No-clamp exact | Select then continue exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 6 | 6 | 43.55% | 40.80% | 6 | 6 |
| 43 | 6 | 6 | 44.13% | 40.80% | 6 | 6 |
| 107 | 6 | 6 | 44.40% | 40.80% | 6 | 6 |

All comparisons have 256 boards. A cheap label-free branch selector scored 6, 6, and 4 exact; a pre-refinement weighted posterior mixture also scored 6, 6, and 4. For seed 107, selecting one branch then continuing also recovered the missing two. Every final exact board was already present in at least one individual branch at all seeds. Across the candidate bank there were two exact first branches and four exact second branches per seed. The actual matched exact differences are 0 gains and 0 losses. The identically zero paired-bootstrap interval is degenerate. For any one fixed seed, under independent sampling of new boards, the exact one-sided 95% upper bound on the probability of a discordant board is 1.16%; counting the three shared-seed samples as 768 independent boards would understate uncertainty.

The structure learned to change digits without crossing the whole-board threshold. Removing the temporary digit clamps changed at least one predicted digit on 250, 246, and 249 boards and lost a net 559, 616, and 655 correct blank cells. All nine trained parameter tensors received positive gradient norms in every arm on the first update and moved between initialization and checkpoint. All supplied clues survived in every final prediction. On a fixed 128-board training subset, blank-cell accuracy after 256 updates was 40.96–41.53% for case and 39.52% for serial. The registered improvement threshold between 128 and 256 updates was missed, so all six trained models stopped at 256. This bound is specific to the model and regime. Low training performance does not distinguish inadequate optimization from limited representational capacity.

The independent post-result singles control solved 33/256, including all six learned successes. They had 46–48 blanks; all other dev originals had at least 53. For example, board 5efd34ba had 47 blanks, was correct at initialization, and required two synchronous singles sweeps. Board 91bd3586 had 48 blanks and required three. Predictions and checks for every solved board are in results/audit.json.

## Reproduction

Take the full unaugmented training-source archive and cohort manifest from the authorized project data staging. The script verifies both against the previous GH200 report, reconstructs the registered exclusions and uses only original train-source IDs. It reads neither validation/test NPZs nor the old sealed cohort. There are 4,632 eligible training boards and 256 new development boards. Separate the scratch checkpoint directory from the tracked record.

```sh
python -m experiments.parallel_hypotheses_conditional.study \
  --data /project/staging/sudoku/train.npz --cohort /project/staging/matched-cohort/cohort.json \
  --prior experiments/parallel_hypotheses_sudoku/intervention-gh200.json \
  --out runs/ph-c/results --weights runs/ph-c/weights
python -m experiments.parallel_hypotheses_conditional.audit \
  --data /project/staging/sudoku/train.npz --cohort /project/staging/matched-cohort/cohort.json \
  --prior experiments/parallel_hypotheses_sudoku/intervention-gh200.json --weights runs/ph-c/weights
python -m pytest -q experiments/parallel_hypotheses_conditional/test_study.py
```

The audit reads registered per-board outcomes and writes results/audit.json. Exact counts and error counts per puzzle/condition are in results/rows.csv. Frozen split membership and hashes are in results/split.json. Results/summary.json records the software, private checkpoint hashes, curves, train step count, readout timings and elapsed training. Source SHA-256 in the training summary fingerprints the executed working-tree file; its git base is the preregistered revision and did not contain the executable. A single Apple M6 CPU thread ran all six trainings (2,048 sampled boards per arm/seed); total active training time was 9.73 seconds as recorded by the runtime, batch-one forward latency approximately 0.60–0.65 ms, batch-16 approximately 6.2–6.7 ms and full-process peak RSS 325,238,784 bytes. No GPU time was used.
