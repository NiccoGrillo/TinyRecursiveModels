# Which eighth attempt adds a solution?

22 December 2026 · [Interactive results](../../docs/parallel_hypotheses/results.html#cooperative/c5) · [C3 protocol](LOCK.md) · [C5 protocol](C5_LOCK.md)

**Keep the mixture of checkpoints as the deployment baseline. Retire this version of C5 at the eight-attempt budget.** The trained peer model improves the eighth attempt in isolation and damages the team's ability to cover missing answers. The first comparison failed in both studies.

## What was measured

Both tests use unseen generated 30 × 30 mazes with at least 110 vertices on the shortest path. All have multiple shortest routes. Strict requires a shortest route with all other cells preserved. Exact requires a match to the one stored reference, so it can penalize a valid solution. The two test sets have disjoint wall layouts even under rotation and reflection. The studies use extra generated data and verified training routes. Keep these results separate from public Maze-Hard.

The common backbone is the released Maze Energy-Based Reasoner (EBR). A continued checkpoint has another 12,000 updates on generated data. The reader scores final grids against the maze without solver energy, retaining the first occurrence of duplicates. All evaluated deployments use 8 × 42 = 336 solver updates. Timings are synchronized averages per maze at batch 16 on an NVIDIA GH200, including the reader after warmup. The paired intervals use 50,000 whole-layout resamples and condition on the trained fits.

## C3 · Four protected starts and four recipients

Two fits used the same 32,768 held-out layouts. The denominator is 65,536 decisions, with both fits kept together when resampling. Native uses the continued solver for all eight starts. Each C3 variant separately trains the last four starts' energy layers and their controller for 6,000 updates on the same 40,960-layout pool. The first four remain frozen. Recipients can read evidence at steps 6 and 24. The pairing script executes two waves, depth 84, even when private or native starts could run concurrently. Timing covers all 4,096 batches per method.

| Evidence for the four recipients | Strict correct | Strict | Exact | Correct returns when first four failed / 2,280 | ms / maze |
|---|---:|---:|---:|---:|---:|
| Eight continued EBR attempts | 63,876 | 97.467% | 93.304% | 628 | 44.94 |
| C3 fitted with own history | 65,286 | 99.619% | 90.550% | 2,035 | 45.47 |
| C3 fitted with one donor each | 65,282 | 99.612% | 89.938% | 2,032 | 45.48 |
| C3 fitted with four donors | 65,269 | 99.593% | 90.068% | 2,019 | 45.48 |
| Same four-donor fit with writes disabled | 65,271 | 99.596% | 90.071% | 2,020 | 44.94 |

Four donors versus one gained 20 correct returns and lost 33, a change of −0.020 percentage points (95% interval −0.041 to +0.002). The first comparison failed. Versus private it gained 27 and lost 44. Relative to disabled writes the controller gained 304 individual correct recipient grids and lost 318, but only two decisions became correct and four became incorrect. Private versus native gained 1,459 and lost 49 (+2.151 points, 95% interval +2.013 to +2.292). Reference agreement fell 2.754 points. That descriptive gain combines changes in training and checkpoint composition.

[Paired scores and job receipts](evidence/c3_results.json) · [Intervention replay](evidence/c3_flow.json)

## C5 · Seven protected starts and one specialist

One fit seed, 65,536 separate new layouts. Keep four continued EBR answers and three adapted C3 private answers with the controller disabled. Those seven provided a correct candidate on 65,263 mazes. The eighth attempt can improve coverage only on the remaining 273. In all but the last row, its initial noise and the earlier seven attempts are matched. The release uses the original public EBR weights. C5 adds a learned energy term at steps 7–30, followed by 12 clean steps. The three trained specialists used 3,600 matched updates. The private specialist reads its own early predictions. Equal weighting removes the extra emphasis on failed cases.

| Eighth attempt | Rescues / 273 | Strict returns | Strict | Exact | Available but missed | ms / maze |
|---|---:|---:|---:|---:|---:|---:|
| Original release | 76 | 65,330 | 99.686% | 90.790% | 9 | 52.86 |
| C5 with seven histories | 17 | 65,269 | 99.593% | 90.752% | 11 | 53.93 |
| Private specialist | 45 | 65,297 | 99.635% | 90.324% | 11 | 53.50 |
| Equal weighting | 21 | 65,275 | 99.602% | 90.771% | 9 | 53.51 |
| Fourth adapted C3 worker | 14 | 65,268 | 99.591% | 90.544% | 9 | 52.87 |
| Eight concurrent adapted C3 starts | — | 64,343 | 98.180% | 86.040% | 6 | 43.53 |

C5 versus private gained 7 rescues and lost 35. The primary difference was −10.26 percentage points on 273 opportunities (paired 95% interval −14.89 to −5.79). On all layouts the returned difference was −0.043 points. The sequence stops here. All later contrasts are descriptive. Two waves require logical depth 84. The implementation executes the two different first-wave checkpoints separately for measured depth 126. Eight concurrent adapted starts run at depth 42. Each row times 32 live batches, 512 mazes, separate from shared evaluation work.

Replacing an adapted C3 attempt in slot eight with the release gained 70 returns and lost eight. The exploratory difference is +0.095 points (interval +0.069 to +0.122). Comparing that mixture to eight adapted starts gains 1,019 and loses 32 (+1.506 points) with longer sequential execution and different starts. The first comparison isolates the changed eighth checkpoint better. The second is a practical cost comparison. The equal 65,269 correct counts for full C3 and C5 are coincidental on different samples.

[Registered results](evidence/c5_results.json) · [Completed jobs and training traces](evidence/c5.json)

## What the saved predictions distinguish

1. **Worker success versus coverage.** C5 individually solves 63,550 and release 60,490. The difference is +3,119 on already covered layouts and −59 on missing ones. The reader returned all 17 C5 rescues and all 76 release rescues. C5 caused two additional losses on covered layouts.
2. **Limit of better selection.** On missing layouts C5 gains four over release and loses 63. Even an oracle choosing between these two eighth grids can add only four solutions over release (+0.0061 points of total coverage). This uses both outputs and would cost extra. It bounds selection between those particular candidates, without limiting future generators.
3. **Changing visible histories.** Keeping the same C5 weights, replace the last three histories with the worker's own. Rescues rise to 69, with 57 gains and five losses relative to full. Replacing all seven gives 67. Repeating the first gives 50. Repeating only the final time point of each gives 17. The last three carry a strong effect. The layouts do not identify whether group identity, information content, slot position or unfamiliar inputs cause it.
4. **Shared mistakes.** Of 63 release successes lost under C5, 23 wrong grids match only the final three, 32 match both groups, zero match only the first four, and eight match neither. Hiding the last three restores 48 of the 63. On the 193 opportunities where C5 and release both fail, C5 matches a protected mistake 157 times and release 137. Agreement can arise independently. These observations support an investigation of excess agreement without identifying copying.
5. **Training exposure.** Replaying all 120 logged windows across three fits shows that 2,414 of 3,600 updates contained no rescue case. There were 1,363 rescue visits to 159 distinct layouts. Extra weighting increased their share of normalized loss coefficients from 4.73% to 23.76%. This measures coefficients only. In the training bank, three retries still left 292 of 3,038 first-four failure draws unsolved (9.61%). In the independent sample they left 273 of 2,459 (11.10%). The training draws share layouts and earlier starts. These percentages alone do not establish distribution shift.

[Paired rescues and mixture comparisons](evidence/c5_diagnostic.json) · [Grid overlap](evidence/c5_overlap.json) · [Training exposure](evidence/c5_exposure.json)

## Proposed scaling decision

Scale the supply of distinct failures first. Mine training-only layouts unseen by the fixed solvers, running three more starts only when all four fail. For a first target of 2,000 distinct failures, the observed natural rate implies around 480,000 original layouts in expectation. Measure throughput and prevalence on an initial collection before budgeting the rest. Hold back new natural development and confirmation data. The test samples above are closed.

At the current width, make each batch include rescue opportunities. Separate cases where an untouched release succeeds from those where the release also fails. Test a learned gate at step six that can leave the original trajectory unchanged. Train the correction on missing solutions and teach preservation on original-only successes. Covered cases should give no extra reward for repeating a peer. Correctness is training-only. Compare against identically trained private and ungated fits and against the unchanged mixture. A gate alone has little room to help with this existing candidate pair.

Before adding workers, require gains over private and release on a fresh paired evaluation with at least 20 discordant layouts per comparison and positive 95% lower bounds for conditional rescue, together with a positive change in actual returned success. Check reference agreement and time and repeat a promising configuration on a second training seed. Then compare one, two and four specialists with equal-budget independent retries at each width (336, 378, 462 steps with seven retained starts). Test diminishing returns per additional worker and per millisecond. Public Maze-Hard remains a separate evaluation with its own training rules. These proposals have not been submitted.
