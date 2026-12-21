# What if only one maze can get more time?

**Secondary analysis fixed on 21 December before the frontier jobs.** The [live five-slot test](PLAN.md) and its decision rules stay unchanged. These replays cannot substitute for compact execution.

When we can continue five mazes in each batch of sixteen, a forecast of the chance that the answer will improve and a forecast of the chance it is wrong make nearly the same choices. An easy explanation is that five slots leave little competition. In the [discovery replay](../marginal_value/evidence/slots.json), 3,536 of 4,096 batch deployments had no maze where a full reading corrected a wrong short answer. There was one such correction in 532 and two in 28. Each of the 512 batches appears under eight solver and reader pairings.

Keep both forecasts frozen. Sort by each forecast from highest to lowest, resolving ties by the original batch order. Assign the already stored full-depth outcome to the first k puzzles and the short outcome to the rest. The two endpoints use identical eight-start draws. Each slot adds 63 solver updates per maze on average. No smaller batch has actually run. Memory, time and numerical effects of repacking the remaining work are unknown.

| Continued per 16 | Average updates | Predicted gain | Predicted error | Gain minus error in percentage points |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 336 | 97.739% | 97.739% | 0 |
| 1 | 399 | 98.479% | 98.436% | +0.043 [0.008, 0.081] |
| 2 | 462 | 98.579% | 98.566% | +0.014 [0.002, 0.031] |
| 5 | 651 | 98.619% | 98.610% | +0.009 [−0.002, 0.023] |
| 16 | 1,344 | 98.625% | 98.625% | 0 |

These are exploratory numbers from the existing 8,192 layouts. The one-slot contrast was chosen after seeing them. On the [next 8,192](evidence/fresh.json), ask a single additional question. Does the one-slot forecast of improvement beat the one-slot forecast of error on strict success? Require a positive lower two-sided 95% limit and a positive mean difference for each of the two solver fits. Bootstrap 512 intact batches 20,000 times with seed 27611, pairing across both solvers and all four readers. Other slot counts and comparisons with full depth are descriptive. A second positive replay would motivate live timing against simultaneous width at similar work. It could not establish a speed advantage or rescue an unsuccessful five-slot claim.

Run `python -m experiments.allocation_frontier.slots` for discovery, then add `--replicate` after the two live receipt audits. Each call writes slots.json alongside the respective report. The code checks that the reconstructed first five choices exactly reproduce the live allocation.
