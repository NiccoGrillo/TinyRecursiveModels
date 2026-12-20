# Can simple evidence explain the Maze selector?

## Decision before fitting the alternatives

The earlier Maze result compares a trained reader to minimum energy. This audit asks whether the reader still wins against small models given the same labels and training draws. All competitors choose one of the same eight intact answers at step 42. There is no new generator, no puzzle-rule check, no extra trajectory and no lookahead during selection.

Use all 16,384 layouts of the previously evaluated history-control split from jobs 9685004, 9685343, 9685349 and 9685353. The four jobs partition two solver evaluations, each split into halves of 8,192 layouts. The existing private-reader and energy outcomes informed the question, so these are paired diagnostic comparisons on reused data. A new locked cohort is needed for an independent confirmation.

## Candidates for the decision rule

| Name | Information before whole-answer selection |
|---|---|
| native | Lowest frozen solver energy |
| mode | Largest number of identical intact nominations, resolving ties by lower energy then earlier slot |
| calibrated | Clock and energy through a two-hidden-layer nonlinear scorer, plus a learned energy penalty |
| counts | Clock and the change in each symbol count from input to prediction, with a free linear count term |
| combined | Both sets of scalar features and both direct terms |
| histogram | Combined features and all 36 input-output symbol pair counts, independent of geometry |
| patch | Combined features and 3 by 3 convolution, two pointwise projections and mean, maximum and minimum of eight learned channels |
| private | Frozen 44,260-parameter individual reader from 9682669, including energy, counts and multiscale contextual responses |
| no_energy | Retrain private with both uses of energy disabled |
| no_counts | Retrain private with the explicit count features and linear count term disabled |
| neither | Retrain private with both channels disabled |

Each trained scorer works on one answer at a time. Every small scorer uses 64 units per hidden layer and SiLU. Patch uses 32 channels in both hidden convolutions. All clocks refer to the current reading only. Energy is normalized by subtracting 600 and dividing by 40. Raw count features entering a network are divided by 30. The private ablations match the full parameter initialization and zero disabled head inputs. Their convolutions and learned pooling can still infer counts. In particular removing *explicit* counts cannot establish a lack of counting internally.

Each learned method ranks distinct answers. Retain the earliest minimum-energy representative when energy is available. The three energy-free methods use the first occurrence throughout training and evaluation. Otherwise energy could change the training clock assigned to a duplicate. At 42 all copies in a panel have the same clock. Slot ties favor the first kept index. As in the original protocol, training mixes clocks but deployment takes the first clock alone.

## Matched training and timing

Use the original 9673365 train and development banks, 16,384 and 512 layouts respectively. Use only their strict correctness labels. Use four seeds, 17, 53, 79 and 107, and all 9,600 steps of the frozen history-control schedule for every fitted arm. Match the per-step panel IDs, lane subsets, clock labels and spatial transformations by SHA-256 against each private fit. Each batch draws eight mixed panels, two entirely successful and two entirely unsuccessful. Train on all three clocks of eight paths except every fourth step up to step 2,400, when four are drawn. Apply the original distinct-grid objective with binary cross-entropy, 0.6 times the pair loss and 0.35 times the log-mass loss. Use fused AdamW with betas 0.9 and 0.95, decay 0.01, gradient clipping at one, 150-step warm-up to 0.001 and cosine decay to 8%. Evaluate only the final 0.99 EMA. Development observations never select a model. No solver weights are updated.

Audit both nominal parameters and the parameters connected after disabling direct inputs. Time the entire choice from resident early input, grids and energy through returning the selected grid. Rotate all methods over 44 synchronized batches of 16 on one GH200 following four warm-ups per method, rotating the reader seed. Reuse 32 development batches. Report mean selection time per layout, peak incremental allocation and training seconds. This excludes candidate generation and transfer. All deployments spend the same 336 solver descents plus one selector. The rollout speedups of a different study cannot be inferred from these measurements.

## Prespecified analysis

The primary contrast is private minus patch on strict shortest path preserving input cells. Also compare private against all cheaper learned controls, including histogram and combined. A claim of an advantage over the cheap models requires positive paired lower 95% limits for all five and positive solver and reader marginal differences against patch. This intersection criterion tests the claim of beating every named control. Do not select the best arm after seeing the results. Report all paired gains, losses and variation by solver and reader, and descriptive comparisons against native, mode, the retrained ablations and between patch and combined. The ablations test reliance after retraining. They do not measure a causal effect of masking a feature at deployment.

Resample 16,384 intact layout IDs jointly across all eight pairings in 20,000 percentile bootstrap draws with seed 27611. The intervals condition on these trained fits. Undefined intervals on zero variation do not pass. Also report success given a mixed panel, missed available answers, native errors repaired, supplied shortest-path scoring and exact match. A tie is not proof of equivalence. Archive replay must reproduce the published private strict outcomes before any superiority claim. Preserve tiny slot discrepancies separately. Fit and score in separate invocations with separate data mounts, verify the old reader, table and shard hashes, and write all choices before opening flags.

## Flat deployment

Stage challenge.py, challengers.py and PLAN.md with the existing reader.py, budget.py and history.py from the archive and history-control packages. Each RUN directory is created by the launcher and ends in its Slurm job ID.

```bash
python -u challenge.py train RUN BANK PRIVATE
python -u challenge.py score RUN FIT PRIVATE TESTCSV SHARD1 SHARD2 SHARD3 SHARD4
```

BANK contains the collection summary and train/dev archives. PRIVATE contains the long fit receipt and the four private final EMA files. FIT is the completed training RUN. A SHARD contains score.json and the sealed private, selections and groups NPZ files. The scoring command can process any disjoint subset of the four shards. Offline reporting requires all four together.
