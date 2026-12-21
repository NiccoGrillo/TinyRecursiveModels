# Can a weaker solver earn half of the starts?

In a [retrospective replay](../native_comparison/MIXTURES.md) on 8,192 generated mazes, the release had lower success than the continued model at the same width. But it found valid routes on some mazes where all eight attempts by the stronger model failed. Keeping four starts from each raised selected accuracy at step 42 by 1.244 percentage points. Even relative to four starts from each of the two continued models, the archived mixture added 0.744 points on matched draws for the second half.

**Prediction.** On new layouts, replacing one of two continued EBR checkpoints with the original release will improve returned strict accuracy at 42 steps. We expect fewer cases with no valid route anywhere among the eight. These are separate predictions. Success in ranking can coexist with a decline in candidate availability. A failure against two continued models would leave ordinary ensembling as a sufficient explanation for much of the earlier result. Success would support this particular pairing. It cannot establish that the models reason together or that weaker checkpoints generally help.

## Physical execution

Run one job on a GH200 with a 150-minute cap, including model loading, checks, timing, prediction and scoring. No new fits. Use [8,192 fresh layouts](evidence/fresh.json) from the original generator with seed 8059631 and 283,672 excluded wall masks. Each layout appears under both continued anchors. First use checkpoint 17, then 53. In both directions switch the model assigned to the second group alone. Keep each of four frozen private readers from fit 9682669 separate, at step 9,600. Hold this protocol fixed before submitting the job.

| Deployment | First four attempts | Last four attempts | Duplicate removal |
| --- | --- | --- | --- |
| mixed | Anchor | Released | Within each four |
| two | Anchor | Other continued | Within each four |
| split | Anchor | Anchor | Within each four |
| joint | All eight from anchor together | Same batch | Across all eight |

Each attempt runs 42 solver updates, so every policy pays 336 descents. The split policies actually execute two networks or two passes at half width on the same GPU. Each group solves independently. Within a group keep the lowest-energy copy of every identical whole answer. Select across surviving candidates by largest reader score, taking the earliest lane on any tie. The reader scores each complete candidate in isolation. No grading or graph traversal occurs during inference. Keeping equal grids in different groups avoids a cross-model energy comparison at deduplication. The reader itself can still use energy.

For zero-based batch j, use 171000000 + 1000000 times the anchor seed + 100 times j for initialization. Draw descent noise from the next seed. Use all eight canonical starting lanes, partitioning whole interleaved pairs into lanes 0–3 and 4–7. Preserve the correspondence for every descent, including the last 12 that separately advance each member of each pair. A critic pointed out that running the same four-lane routine twice would reuse initial draws. Trace the actual noise operands on development and compare them to independent indexing of the joint execution. Check every standalone policy and reader there. Enforce an identical first group across all split controls on test, and measure rounding and packing differences versus joint execution. Cache common groups only in the untimed comparison. Seal both sets of predictions and chosen indices before reading the target column. Keep raw tokens and weights on Isambard.

## One primary comparison

The primary endpoint is strict success of the single returned grid, requiring a shortest route and preservation of the rest of the input. Subtract **two** from **mixed** within each matched deployment. Average over both anchors and four reader fits inside a batch, and then over 512 batches of 16. Resample batches jointly 20,000 times at seed 27611. The two-sided 95% percentile interval must be nondegenerate with a positive lower bound. Both anchor estimates must be positive. These intervals describe variation across new batches conditional on the trained fits and random streams.

Conditional on passing, compare mixed with split and joint as a family. For each, require a positive lower bound of a nondegenerate two-sided 97.5% interval and both anchor estimates positive. Report all results even if the primary fails. Additional results are descriptive. Separate availability from selection, wins and losses with and without a change of availability, exact reference agreement and the original shortest-path metric. Different shortest routes may score differently on exact. No claim concerns the official benchmark.

## What does a second model cost?

Time each standalone method with its own solver, noise, embedding, reader and selection work after warmup. Synchronize the GPU at the boundaries. For each anchor use 16 development batches of 16 with draws starting 110000 above its test root and stride 100. Rotate first method every batch and change reader every four batches. Each reader sees each order. Report total time per returned maze, paired bootstrap ratios and peak allocated bytes, including the increment over common residency. During the test all three solvers and all four readers are resident. A joint-only deployment could omit two solver copies. These are device throughput measurements. They omit disk loading and queuing. A claim of equal descents must still acknowledge the measured time and memory trade-off.

Reproduce with `python -m experiments.source_diversity.stage OUT`. Use the same private development and solver inputs as [native2](../native_comparison/README.md), replace the test CSV with the new generated file, and refresh its checksum. No prior private predictions are required. Launch `bash src/diverse1/queue.sh diverse1 150` from the isolated study directory. Check `python -m experiments.source_diversity.report --out /tmp/replication.json` against the stored report.
