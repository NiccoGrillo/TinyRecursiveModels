# Can observed consequences change the next useful guess?

18 December 2026. Locked before model fitting or new evaluation. The [prefix](BANK.md) freezes the first guided pair and reserves the same next trial in every mechanism arm. On all 81,920 full Sudoku-Extreme inputs the second reader should raise **final exact-grid accuracy** over the frozen two-round solver and both matched fits that lack released predictions. The specific reason would be that a released computation supplies usable evidence about an attempted digit that was expensive to reconstruct from the guesses and ordinary predictions alone. The solver is deterministic. A gain would concern the usefulness of a computed feature within a budget, not acquisition of an external observation.

## What is new

The previous reader predicted a digit distribution from the original history and converted five guesses into two temporary inputs. Here those inputs have already been executed. Preserve the predictions at depths 6, 8 and 10, the step-six proposal probabilities, the step-ten frozen logits, the original clues, and both actual interventions. Each copy had one step with extra clues and one released step. Its 81 × 9 released masses are compared to those of the original at **eight**, the same elapsed depth. No archive, winner label, solution, correctness filter, problem ID or future response is an input.

For each copy encode the attempted cell and digit, whether that assignment was unique to the copy and the change in probability at attempted digits. Broadcast the change at its unique guess to all positions in the corresponding memory. Let the network use that number locally and multiplied by the response change elsewhere. A purely pointwise product of differences of the two guesses and responses would vanish off the single disputed cell. Keeping the association at other cells is the motivation for the broadcast.

For a three-position illustration, A tried 1 and B tried 2 at a pivot. Before their interventions the two choices each have probability .5. Suppose the respective releases give (.9,.1) and (.4,.6) at the pivot, and .8 and .2 to a distant 6. The changes on the respective attempted digits are +.4 and +.1. The difference in these changes times the difference in the two masses for 6 is +.18. Reassigning only the releases gives −.18. The two guesses, mean response and pointwise spread are all unchanged. The sign itself has no presumed interpretation. A solver may persist in a bad guess. This example separates representations, without asserting that such an intervention is a legitimate new solver trajectory.

The [reader](model.py) starts from its own initialized features and revises the **frozen logits** by adding learned corrections. Use two 9 × 81 × 32 hidden arrays and the same four fixed training-only position maps as parent-17. Use four tied gated updates, a symmetric nonlinear decoder at rounds 2 and 4, and inject the current corrected private probabilities back into the next round. All lanes share parameters. Exchanging complete matched guess–response pairs reverses the lanes and leaves the fused output unchanged. Relabeling every digit axis commutes with the linear maps, symmetric pooling, cell averaging and softmax in exact arithmetic. Ties and floating-point reduction order can affect an actual choice. The upstream solver has no such guarantee.

## Matched fits

The following ten variants receive identical clues, attempted tokens and parent evidence. Their archive and scheduler never change before the new proposal. Derive every response feature **after** applying the information control.

| Arm | Observation or change |
|---|---|
| paired | Correct association of each trial with its computed release |
| guesses | Untouched step-eight probabilities in both response slots |
| proxy | Two views of the untouched step-eight prediction, raised to 0.5 and 1.5 powers while preserving digit mass. A pre-fit critic added this rival because exact duplication produces inactive difference channels |
| first, second | Only the specified response copied into both slots |
| winner | Choose the response with fewer attempted-digit disagreements, then greater mean leading mass over original blanks, then A. Use it twice |
| mean | The pointwise mean in both slots |
| range | Pointwise larger and smaller masses. Both numbers at every digit are available but the source paths are lost |
| unbound | Independently randomize which response goes to which guess for each puzzle and epoch. At test use fixed random bits independent of labels |
| late | Correct association, but use the preceding private state for each message. Fuse only after private processing |

Also test **crossed**, a fixed response-only swap of the trained paired fit without retraining. A deliberately reversed association throughout training is invertible. A reader could infer correspondence from the released probabilities even under randomization. Thus an unresolved effect does not establish that the associations are irrelevant. Swapping both guesses and responses together is a numerical negative control.

## Training and decision

Use new seed values 101, 151 and 211, paired initialization and shuffle order per seed. All trained readers start from the same frozen proposals. The prefix uses only the old seed 17. The units of replication are the new fits, conditional on that one upstream checkpoint and first-proposal fit. Train on all funded puzzles in the training split, with no error filter. Use 24 epochs, batch 128, the prior AdamW learning-rate schedule with warm-up and a second decay after epoch 16, weight decay .02, norm clip 1, BF16 autocast with FP32 masters. Independent validation uses FP32. Fit only the new network. The recurrent decoder's final weights start at 2% of their initialized scale to preserve a useful prior.

For each original average cross-entropy over blanks (80%), the five attempted positions (10%) and their single pivot (10%). Supervise the fused prediction (80%) and both private logits (10% apiece), at round 2 (30%) and round 4 (70%). The intervention loss puts more weight on the few ambiguous choices without exposing labels at inference. Select the epoch with lowest ordinary final fused calibration blank cross-entropy, ties early. Run even a weak fit as specified, comparing directly to the frozen policy in the final evaluation. Retain the full curves, gradient checks and rounded changes. The test only opens after fitting, selection and the live comparison specification.

**Primary endpoint.** Final native whole-grid success on all 81,920 originals. For paired over frozen, guesses and proxy require a positive mean two-sided 95% paired lower bound and gains in all three seeds for all three contrasts. Average seeds within puzzle and resample 80 full waves of 1,024 with replacement 10,000 times, generator seed 18181. The waves contain intact 64-puzzle budget groups. Recompute subset denominators. Show actual wins and losses and all seed totals. A 0.10 percentage point change would be 82 extra grids at this size. Tiny effects may remain unresolved. No test-set tuning, selective extensions or multiple-comparison discovery claim.

**Stronger claims.** For use of two releases also require gains over first, second, winner and mean. For use of identity also require gains over range, unbound and crossed. For a benefit of early interaction require a gain over late. In each case use the same consistent-seed and interval rule and require a positive immediate effect on common failures where the prior archive and both released grids were wrong. Track changes to actual proposals, new correct releases and retention. Correctness is an offline diagnostic. If only guesses improve, investigate additional supervised refinement. If either single-release fit suffices, drop the two-response claim. If a deliberately broken pairing performs comparably, do not claim binding.

**Capability rivals.** Include a non-repetition rule, a second frozen reader for diversity at step ten and a serial first trial that saves B if A already crossed the ordinary retirement threshold. Charge all calls, including both readers. Report paired accuracy, active and physical work, and independent synchronized timings. A gain at a common active TRM cap need not save wall time.
