# Do edits informed by peers improve the returned answer?

**No measurable advantage at this budget.** The [frozen comparison](LOCK.md) tests the complete final grid at step 168 on every one of 16,384 symmetry-disjoint new layouts, with eight starts. Two controller fits for each policy use the same examples, starting solver and noise within each matched seed. A success is a shortest path preserving all non-route symbols. Strict and official shortest agree for these selected answers. Exact requires the supplied reference including tie choices. Rates average the two fits. Pairing is by whole maze with both fit outcomes kept together. Intervals describe layout uncertainty conditional on these weights.

| Decision | Per attempt | At least one correct | Returned strict | Reference exact |
|---|---:|---:|---:|---:|
| Never edit | 94.79% | 97.92% | 96.60% | 93.23% |
| Peer | 94.79% | 97.93% | 96.61% | 93.23% |
| Temporal | 94.78% | 97.95% | 96.59% | 93.19% |
| Always apply peer | 94.22% | 97.86% | 96.46% | 93.12% |
| Always apply temporal | 94.05% | 97.91% | 96.53% | 93.08% |
| Rotate peer histories | 94.80% | 97.93% | 96.61% | 93.24% |

The peer network gained 2 and lost 3 decisions against temporal for seed 17. Seed 53 gained 16 and lost 10. The primary was **+0.015 percentage points [−0.018,+0.049]**. The first seed was negative, the lower bound nonpositive. Peer against never was +0.009 [−0.024,+0.043] with 17 gains and 14 losses. All of these changes came from the second seed. On the 938 maze–fit cases where all four protected workers failed, peer and temporal each selected 130 correct answers. The test did not meet its success criterion.

### What happened inside the model

The peer controller acted at least once on 13,373 and 57,045 individual challengers in the two fits. At the final segment it accepted 50.59% of proposals across fits. The average strengths including zeros on declines were 0.00016 and 0.00307 per square. Compared with never acting, just 3 and 916 final challenger grids changed out of 65,536 per fit. In aggregate, 140 wrong challengers became right and 140 right became wrong. A grid can stay identical while its energy changes, and later recovery can erase an earlier edit. The measured result concerns the final grid. It does not show that the latent states never changed.

Forcing peer moves reduced selected accuracy by 0.137 points [−0.238,−0.040] relative to never. The policy beat forcing by 0.146 [0.052,0.241], but no peer win was a miss for both fixed policies. Rotating only the earlier donor predictions gained six and lost six compared with intact histories. The critic's strongest explanation is avoiding damage. Whether the decision network does better than simply reducing the dose would require reassigning decisions matched on seed, clock and edit strength. There is no reason to prioritize that test over a source of genuinely new candidates.

### How many attempts to run?

On a separately packed draw for the first 1,024 layouts, the same native 1,344 descent count allows several allocations. The following compare ordinary end-only ranking, with neither edit nor archive. They are secondary measurements on a subset. More outcomes to decode and score have a real cost.

| Width × depth | Available | Selected | Gains / losses relative to 8 × 168 |
|---|---:|---:|---:|
| 8 × 168 | 97.95% | 96.83% | reference |
| 16 × 84 | 98.78% | 97.71% | 23 / 5 |
| 32 × 42 | 99.07% | 97.31% | 23 / 13 |

16 × 84 beat 8 × 168 by 0.879 points [0.391,1.416]. At 32 × 42 the selected advantage was 0.488 [−0.049,1.025] despite the larger improvement in availability. These data motivated interest in exploiting the available answers. Do not rank the methods at equal elapsed time from this table.

On GH200 with batches of four at 8 × 168, the standalone controller-free solver took 237 ms per layout. With intermediate reads and controller, never took 318 ms, peer 319 ms and temporal 319 ms. These are averages over six synchronized measurements per fit, including full-grid selection. All four training jobs used 48,745 GPU-seconds. The preflights used 129 more. The five evaluations and smoke used 30,086. The total is 78,960 seconds or 21.93 GPU-hours, excluding solver pretraining, the later reader study and local analysis. Each request used one GH200 and at most 510 reserved minutes.

[Per-puzzle comparisons and controls](evidence/report.json) · [Training](evidence/training.json) · [Evaluation IDs](evidence/scoring.txt) · [Accounting](evidence/scoring.psv) · [Recovery by retention](../answer_archive/README.md)
