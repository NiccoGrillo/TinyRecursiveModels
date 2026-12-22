# W1 · How many attempts should share a fixed budget?

22 December 2026. Locked before the sweep. The public Maze-Hard split has already been inspected. This is a benchmark study on fixed fits. Confirmation needs new mazes and training seeds.

## What changes

Use all 1,000 original training and 1,000 public test mazes. Keep the final 50,000-update [EBR weights](LOCK.md) for seeds 17, 53 and 107. No C6, C7, additional solver training or generated data. Separate generation, ranking, retention and diversity. Record total updates and depth per trajectory. A wide policy can still be slow on one device.

| Solver steps | Primary or secondary schedules, starts × depth |
| --- | --- |
| 336 | 4 × 84, 8 × 42, 16 × 21 |
| 672 | 8 × 84, 16 × 42, 32 × 21 |
| 1,344 | 8 × 168, 16 × 84, 32 × 42 |

Compare eight and sixteen starts at 21 and four and eight starts at 42 separately to measure the effect of added work. Every main policy reads only terminal grids. To control for throwing away useful intermediate readings, retain 21+42 on 8 × 42 (16 candidates) and 21+42+84 on 4 × 84. Retain 42+84 on 8 × 84 and 16 × 84 to match counts at 672 and 1,344. Measure availability, wrong choices when a correct answer existed and returned accuracy. Among failures of the first eight at 21, partition rescues by adding eight starts versus continuing the first eight, including overlap and neither. Count losses from continuing a successful prefix. This measures behavior, not loss of encoded information.

## Selection

The original local reader never saw 21. Fit one new [local reader](A3_TRAIN.md) per solver. Keep the 800/200 partition, ten training EMAs, original reference-only labels, 9,600 updates, local architecture and final moving average. Disable all step indicators during training and deployment. Use fresh 16 × 21 panels from those EMAs plus archived 8 × 42, 4 × 84 and 4 × 168 endpoints. Couple the first eight trajectories and verify the first 42-step batch per checkpoint. Average the four endpoint losses equally, deduplicating within each horizon. The reserved 200 are diagnostic only. This is a new reader comparison. No held-out score selects a variant or stopping point.

Use the same frozen reader for every budget of its solver. Score energy and whole-grid vote on identical grids. Duplicate representatives use minimum energy then first position, vote ties use minimum energy. Compare all six ordered pairs for every main width of at least eight, preserving the first half and replacing only the second half with an independent EBR under identical draws. The first solver supplies the reader. These paired tests double solver weights and training. Energy calibration may differ by solver.

## Evidence and inference

Use three new common random streams. For repeat r=0,1,2 and zero-based batch b, start at 176000000 + 100000*r + 100*b for every solver. Use the existing eight-lane initialization and noise, offset by 10 per further group of eight. Keep the four-lane [MIX1](MIX_LOCK.md) packing and original 30+12 update schedule. Observe 21 before the split without restarting at 21. Cache nested predictions on Isambard. Seal candidate grids and energies first, then seal all reader decisions and check independent reconstruction before accessing answers. No later endpoint may supply an earlier policy with features or selection.

Primary comparison is single-weight **16 × 21 minus 8 × 42** returned reference exact match. Require a positive mean per solver and lower bound above zero in the paired 95% interval. Keep all draws, weights and donor pairs together within each maze. Use 50,000 NumPy multinomial resamples of the histogram of whole-layout signed sums, seed 2145307, linear percentile limits. A constant difference cannot pass by a degenerate interval. The unit is 1,000 layouts. Other comparisons are descriptive. Include strict shortest paths preserving off-route cells and the paper's shortest-path score. Neither a failed contrast nor a small gap demonstrates equivalence.

Measure separate warmed, synchronized end-to-end live deployments on one GH200 at batch 16 using first-draw batches 0 through 7 plus the padded final batch. Rotate policy order. Include scoring and answer selection, exclude grading and external storage. Time all nine single-model endpoints and the forward pair at 16 × 21, 8 × 42, 16 × 42 and 32 × 42. For homogeneous widths 8 and 16 also time native packs and report discrepancies from the canonical results. Report actual sequential depth separately from logical depth. Report quality versus measured latency, without imputing live timings from shared caches. Compare methods within measured time budgets only.

One job per seed first fits the reader with training-only mounts and then runs a separate unlabeled prediction process. The joint scoring job depends on the three sealed outputs. One GH200 each, at most nine hours, five user requests including pending jobs.
