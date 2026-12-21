# C4 · Can a worker choose useful advice?

21 December 2026 · [Interactive analysis](../../docs/parallel_hypotheses/results.html#cooperative/c4) · [Frozen screen](C4_LOCK.md) · [Training and outcomes](evidence/c4.json) · [Replay checks](evidence/c4_replay.json)

**The learned choice missed the screening threshold.** On cases where all four earlier answers were wrong, turning off writes returned 509 correct answers in 560 continuations. C4 returned 508. Even giving an oracle the outcomes of every possible joint choice only gets 511. The maximum possible gain over no write for this set of six actions is 0.36 percentage points. The bound is specific to this writer, these starting states and the sampled continuations.

## From C3 to C4

C3 adapted both the solver’s energy layers and its controller. All three seed-17 variants rescued 114 of 128 difficult development mazes. In a separate [source substitution](c3_probe.py) on 128 ordinary development layouts, swapping in a second set of histories for the same maze changed both interventions for all 512 workers. It changed only four final grids. Merely reordering the first set changed four as well. Exact replay changed none. All 256 protected-panel decisions in the substitution comparison were already correct.

All [six C3 training runs](evidence/jobs.json) finished at update 6,000. Each result below counts rescues among 128 layouts where all four donors failed in that seed’s diagnostic sample. “Off” disables both writes with the same adapted weights. Within each seed, the arms use matched layouts and noise.

| C3 training condition | Seed 17 on / off | Seed 53 on / off |
|---|---:|---:|
| Four histories | 114 / 114 | 104 / 104 |
| One history | 114 / 113 | 103 / 103 |
| Private | 114 / 114 | 100 / 101 |

The four-history model led private by four rescues for seed 53. Three remained when writes were disabled for both. The four-history model's own rescue total was unchanged on both seeds with writes disabled. Aggregate ties could conceal different winners. Separately trained weights can differ even when guidance makes little difference during deployment. The fresh C3 test compares all three trained arms independently.

C4 fixes the solver at C3’s private seed-17 checkpoint after 6,000 updates and removes its controller. It fixes the existing reader as well. That isolates the effect of a learned intervention on an already adapted solver. It cannot say whether the private solver itself outperforms the original EBR, or which component made C3 improve during training.

The task is generated 30 × 30 Maze with multiple possible shortest routes and extra training data. A strict solution preserves the rest of the board and uses any shortest route. Four frozen EBR attempts from the released solver continued for 12,000 updates supply earlier answers and histories. The final reader selects one answer among these and four new attempts. Each of the eight attempts has 42 solver steps.

At step 6 each new worker may leave its input unchanged, use its own history or use one of the four earlier histories. Eight learned queries and local differences between symbol probabilities produce a change at up to 72 positions for steps 7–18. Then the original input returns. No route checker or target is available at inference.

[The writer](c4_model.py) has 69,514 parameters. It trained for 3,200 updates at batch four from a pool of 40,960 training layouts with extra sampling of failures. After freezing the writer, [the router](c4_learn.py) with 28,803 parameters learned the expected gain of each action relative to the private write from 2,048 layouts, two noise draws and 24 epochs. Only the routing head was cross-fitted. The writer uses the same fitting pool. Individual worker success varied on 236 training layouts. Returned success varied on 29, and only two varied on both draws.

## What we measured

The first two groups use reserved rows from the training file. The third uses ordinary development rows. These groups have been used diagnostically before. Each layout appears twice with the same four protected grids, worker prefixes and action choices but independent future noise. All conditions share each noise draw. Counts are correct final returns, followed by cases with a solution anywhere among the eight candidates.

| Evidence or action | All four failed · 280 × 2 | Some succeeded · 280 × 2 | Ordinary · 256 × 2 |
|---|---:|---:|---:|
| Learned choice | 508 / 509 | 560 / 560 | 512 / 512 |
| No write | 509 / 510 | 560 / 560 | 512 / 512 |
| Fixed private write | 509 / 509 | 560 / 560 | 512 / 512 |
| Private observations in all roles | 509 / 510 | 560 / 560 | 512 / 512 |
| One history repeated | 510 / 511 | 560 / 560 | 512 / 512 |
| Final snapshots repeated | 508 / 509 | 560 / 560 | 512 / 512 |
| Shuffle donor scores | 510 / 511 | 560 / 560 | 512 / 512 |
| Uniform action | 508 / 508 | 560 / 560 | 512 / 512 |

All rows reuse one fit. Private replaces all donors with the worker’s own history while retaining the action codes. Shuffling changes donor assignments and the associated codes. These controls do not isolate donor information from the codes. Each would need a matched separately trained rival to establish an architecture gain.

On the first group the learned choice returned 90.71%. Against private it had 1 gain and 2 losses (-0.18 percentage points, 95% layout interval -1.07 to 0.54). Against shuffled scores it had 0 gains and 2 losses (-0.36 percentage points, 95% layout interval -1.07 to 0.00). Intervals use 50,000 resamples of the 280 layouts keeping the paired draws together. Very few differences make these intervals unstable. The two primary comparisons both missed the predeclared requirement of at least 12 net additional correct returns with an improvement on both draws. With only five distinct layouts showing a change in returned correctness under any combination, the minimum of 20 informative layouts was missed as well. This one fit cannot establish equivalence.

## Where the benefit disappears

Each draw produces six endings per worker at common noise. We can combine these 24 endings into 6⁴ = 1,296 four-worker choices. Duplicate handling and the four originals stay fixed. These combinations are alternatives on one case, never independent samples.

* The learned router selected a donor on 439 of 1,120 worker decisions, skipped 681 and chose the designated private slot zero times. Worker correctness varied across the six choices on 27 of 280 layouts. Correctness varied among just the four donor slots on 21 layouts. Donor slots include action codes.
* Relative to no write, at least one failing worker could become correct in 14 of the 560 cases. In 13 another answer was already correct. **Only one of the 50 cases without a solution could acquire one.**
* With writes off, the reader missed one existing answer. Across all combinations, 49 cases had no valid answer anywhere. An ideal selector of both actions and final answers could recover at most two of the 51 incorrect returns. A poor set of actions could spoil 4 existing successes.
* Hindsight can choose each action after seeing each random continuation. The deployed router chooses once before that randomness. A separate diagnostic chose each worker’s best action averaged over all 216 teammate combinations on one draw. It returned 511 on those same draws and 509 when moved to the opposite draws, summing both directions. This ties no write on the second measure.

## Separating the evidence from the choice

This extra diagnostic uses the same saved outcomes. Hold all four actions fixed at the choices made with private evidence, including each slot’s code. Replace the private evidence at those slots with actual donor histories. Then let the full router change its decisions. Each step uses the same noise. This order matters. We do not have private counterfactuals for every possible action, so this is one decomposition of the measured difference.

| Starting control | Control returns | Restore full histories at the same slots | Then allow new choices |
|---|---:|---:|---:|
| Private histories | 509 | 510 (+1, −0) | 508 (+0, −2) |
| One history repeated | 510 | 508 (+0, −2) | 508 (+0, −0) |
| Final snapshots only | 508 | 508 (+0, −0) | 508 (+0, −0) |

At the private choices, actual donor evidence changed 10 individual worker outcomes (3 gains, 7 losses) and added one correct return. Changing the decisions then lost two returns. Starting with repeated evidence gives a different pattern. Replacing final snapshots with full histories changed 10 individual outcomes (5 gains, 5 losses) even though every group return stayed unchanged. This establishes that the writer responds to the evidence on some cases. The count of decisive cases is too small to infer a reliable benefit.

[Offline verification](c4_verify.py) checked private record digests, independently reconstructed availability from worker flags for all combinations, and checked the reported comparisons against stored outcomes. Returned correctness uses cached reader decisions. The GPU job separately checked the recombination against direct solver and reader calls.

## Decision and cost

The next experiment should make the writer learn what the other attempts miss. Train a donor-conditioned writer and an equally trained private writer with the same codes. Rotate a target worker and emphasize training examples where the other seven answers all fail. Keep the reader frozen. Compare new solutions under fresh noise across both writers and independent restarts at matched cost. Measure how often a fixed decision works again on new draws. Require enough additional solutions to permit the intended gain before spending more compute on routing. This is a proposal, with no extra C4 seeds submitted.

Isambard job 9790543 completed in 65.0 minutes on one GH200. Deployment took 65.27 ms per maze averaged over 256 inputs at batch eight after a warmup. The timed path includes live donor computation, its unused energy calculation, writing and reading. Depth is 84 steps and work is 336 solver steps. Offline counterfactual replay and grading are separate. See [the protocol](C4_LOCK.md) for the extra training and diagnostic costs. The two-seed C3 test of 32,768 fresh layouts and the public Maze-Hard benchmark are separate experiments.
