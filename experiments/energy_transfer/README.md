# Continued training improves the complete solver

[Question and decision rule](LOCK.md) · [Data and checkpoints](REPRODUCE.md) · [Full results](evidence/report.json) · [Individual switches](evidence/switches.json) · [Costs](evidence/accounting.json)

**The improvement in strict shortest routes replicated. Changing the scorer alone hurt.** On 25,000 new mazes, ordinary continuation raised the strict score from 95.676% to 96.062%, +0.386 percentage points [0.206, 0.570]. Both training seeds improved. Five starts of 168 descents cost about 108 ms per maze in all three native systems, in batches of 20 on one GH200. The improvement costs additional training. There is no demonstrated speedup.

![Strict and reference accuracy, time per maze, and fixed-candidate contrasts with intervals](comparison.svg)

## What repeated

The [12,800-maze test](../maze_transfer/README.md) found an encouraging secondary result for ordinary continued training after its primary hypothesis about disrupted starts failed. We made strict shortest the primary endpoint on an independent set, with the [rule committed before generation](https://github.com/NiccoGrillo/TinyRecursiveModels/blob/134bf86527698066e2279f77a57316e8eccc71c1/experiments/energy_transfer/LOCK.md). Each cell outside the predicted path must be preserved. The released energy model and both 8,000-update fits are unchanged since the previous test. The replication concerns new layouts and new random starts for these same weights. It tells us little about variation across independent initial models.

| Solver with its own energy | Single attempt average | Strict available among five | Available but missed | Selected strict | Selected exact |
|---|---:|---:|---:|---:|---:|
| Release | 93.070% | 96.828% | 1.152% | 95.676% | 89.036% |
| Continued 17 | 93.030% | 97.116% | 0.968% | 96.148% | 89.240% |
| Continued 53 | 91.870% | 96.164% | 0.188% | 95.976% | 89.656% |
| Continued mean | 92.450% | 96.640% | 0.578% | 96.062% | 89.448% |

For strict shortest the release solved 23,919 of 25,000. The fits solved 24,037 and 23,994. They gained 808 and lost 615 **in total** over 50,000 matched observations. The same 25,000 layouts occur twice. We averaged fits per layout, then resampled whole layouts 20,000 times for paired percentile intervals. The release appears once per problem in this analysis. The gains were +0.472 and +0.300 points respectively. Both clear the precommitted sign condition.

Exact matches to the reference also improved here, by +0.412 points [0.148, 0.680], 1,596 gains and 1,390 losses. This was secondary. Each maze has at least 12 shortest routes. Matching a specific route and finding any valid shortest route differ substantially. The official shortest evaluator without our additional preservation check gave 95.676% and 96.062% on the selected boards. These are [independently generated examples](evidence/validation.json) with no repeated wall mask, even after rotation and reflection, across the required exclusion sets. These measurements do not update a public benchmark score.

## Why weaker guesses could still give a better answer

Strict accuracy equals the fraction of groups containing an acceptable answer minus the fraction that contained one but returned a failure. Both fractions use all groups as denominator. Averaged over the two fits, individual starts fell 0.619 points. Five-way availability fell 0.188 points [−0.350, −0.026]. Missed opportunities fell by 0.574 points [−0.710, −0.442]. Subtracting these effects gives +0.386. The two fits differ. Fit 17 found answers in more groups. Fit 53 found them in fewer groups and used a far larger fraction of them.

This accounting alone cannot show whether the scorer improved. The states it saw also changed. For the second test, the generator ran all 168 steps and decoded five answers. We held both the final states and those answers fixed. Each scorer measured energy with its own input embeddings and normalization, then selected the first minimum from **that same set**. No value from one network was compared numerically with the value from another. The training-input checks reproduced the original candidate tokens, energies and winner indices exactly.

* **Locked transfer test.** On the release's original candidates, changing to the continued energy reduced strict success to 95.228%. The difference was −0.448 points [−0.530, −0.368], with seven gains and 231 losses across both fits. Reference exact fell by 0.328 points. The transfer claim failed.
* **Reverse direction.** On continued candidates, using released energy gave only 94.722% strict. Returning to the native scorer improved this by 1.340 points [1.218, 1.464]. A cheap alternative, picking the most confident answer from each of the continued models, scored 92.744%.
* **Between continued fits.** Swapping the energy between the two continued models gave 95.956%, still 0.280 points [0.098, 0.462] ahead of the intact release. A retrospective check showed that scorer 17 selected more strict successes than scorer 53 on *each* generator's five attempts. Net gains were 44 on the release, 66 on generator 17, and 13 on generator 53. Thus each generator need not prefer its own scorer. These are descriptive comparisons on the same layouts.

**When exactly one attempt is valid.** The critic proposed holding the number of valid attempts fixed. This is a retrospective breakdown of the same observations. Within a row all graders see identical states. The three rows can contain different layouts.

| Generator | Sets with one valid route | Selected by release | Selected by 17 | Selected by 53 |
|---|---:|---:|---:|---:|
| Release | 407 | 224 | 189 | 168 |
| Continued 17 | 397 | 182 | 266 | 233 |
| Continued 53 | 471 | 249 | 449 | 438 |

The reversal between the released and continued scorers also holds when exactly two, three or four candidates pass. Different frequencies of valid attempts alone cannot explain this pattern. Differences in the states or the kinds of errors can.

On zero-based maze **40**, the release's start 0 was the only correct choice. Its energy of 615.862 just beat start 3 at 615.904. Both new scorers chose start 2, which failed the strict test. On **6,685**, start 4 was the only valid choice. The release preferred 2. Both new scorers recovered 4. These examples are the first loss and gain for scorer 17 using the [fixed transition rule](switches.py).

## Interpretation

The gain belongs to the complete continued solver. Training changed which states the solver reached and how it compared them. A shared shift in hidden coordinates across the two continued fits could also explain the partial compatibility. We cannot identify a universal improvement in judging, or prove that the scorer alone caused the native gain. Keep a strong native selector when introducing new search behavior. A learned judge that discards this signal faces a difficult comparison, as the [nine-attempt reader](../trajectory_reader/README.md) did.

Each native deployment uses one model and 840 descents plus five final energies. Cross-model evaluation incurs an extra set of weights and the scorer's embedding cost. The inference-only trial used 8,331 GPU-seconds across five GH200 jobs. Training costs are already included in the parent study. The combined four-study total is 79,339 GPU-seconds over 69 jobs, longest 3,121 seconds, maximum five outstanding.
