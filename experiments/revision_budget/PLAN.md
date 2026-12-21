# Does a longer fit improve the answer we actually return?

## Why this single extension

The original experiment asks whether workers seeing a peer do better than equally trained private workers. That question and its decision rule stand separately. This follow-up was motivated by the original **training diagnostics**. On the deliberately enriched panel of 128 all-four-failed cases per solver, the number of cases with a new correct draft kept rising.

| Solver | Worker input | 4,000 updates | 6,000 | 8,000 |
| --- | --- | ---: | ---: | ---: |
| 17 | Anchor and peer | 26 | 42 | 49 |
| 17 | Anchor only | 30 | 47 | 51 |
| 53 | Anchor and peer | 7 | 23 | 31 |
| 53 | Anchor only | 28 | 36 | 40 |

That trend could reflect fitting a narrow training distribution. The natural development panels contained only seven and eight cases with all four wrong. Between 6,000 and 8,000 updates their combined selected recoveries stayed at seven for paired workers and fell from seven to six for private workers. Deployment uses **eight** starts, so these four-start checks cannot answer the question. We will test one extension on an independent generated sample. The original held-out cohort and any further tuning are outside this comparison.

## What changes during training

Each of two single-GH200 jobs runs one preflight followed by independent paired and private fits from scratch. Cap each job at 60 minutes. The four original 8,000-step fits consumed 956 GPU-seconds with startup costs. The two new jobs together should use roughly half a GPU-hour at similar speed. Reuse the solver-specific training caches, verified labels and frozen readers. Do not mount a test table.

Start with the exact [original training package](../replication/packages/revise1.txt) and its [model and training specification](../answer_revision/LOCK.md). Double the fit to **16,000 optimizer updates** and extend the same cosine schedule to that horizon. Keep the 400-step warmup, peak learning rate 0.00035 and terminal rate 0.000035. This measures the effect of the longer training recipe including the rescheduled learning rate. It does not isolate additional steps at fixed optimizer state. Save only the final EMA. Both budgets use EMA decay 0.995.

Each seed uses the same initialization across arms, group sampling, eight layouts per update, spatial augmentation, worker order, peer masking draws, targets and loss as before. Eligible training rows remain [24576, 65536). There are 128,000 draws per long fit with replacement. Match the first 8,000 updates' draw digest against the original completed schedule for that seed. Require equal full schedule digests across arms and match the original target and exposure records through update 8,000. The original configurations, completion records, logs, schedules and final weights are pinned in [originals.json](originals.json). Record their counterparts for the new fits. Training diagnostics at 250, 1,000, 2,000, 4,000, 6,000, 8,000, 12,000 and 16,000 updates are for inspection only.

## One primary comparison

In a separate evaluation root, use 16,384 new generated Maze layouts from seed 8058631. The [generation record](evidence/fresh.json) fixes the table and exclusions. For solver seeds 17 and 53, generate the same eight ordinary starts for both budgets and arms. Keep every original and add four edited drafts from the first four starts. Each worker sees either its anchor and a peer or its anchor twice. The solver-seed-matched frozen no_energy reader at update 9,600 chooses one complete answer from this pool. Score that answer for strict success. No correctness flag enters selection.

For each layout subtract the 8,000-step success indicator from the 16,000-step indicator separately in each of the four matched combinations. Average those four differences within the layout, then average across all layouts. Resample whole layouts with both solvers and both arms together for 20,000 percentile bootstrap replicates, seed 27611. The sole positive decision requires all three conditions.

1. The two-sided 95% interval has distinct limits and a strictly positive lower limit.
2. Within each arm, the point estimate averaged across the two solvers is strictly positive.
3. Within each solver, the point estimate averaged across the two arms is strictly positive.

Report each combination, including any harms. Solvers share ancestry and supervision. The interval quantifies layout uncertainty conditional on these fits. It does not establish robustness to new training seeds.

## What a gain would mean

A positive result supports spending more training compute on these editors. It cannot alone establish the value of exchanging information. Report paired minus private at each budget, changes in those differences, additions when all eight starts failed, availability versus actual selection, and signed rescues and harms relative to ordinary starts. Keep alternative correctness definitions, ordinary widths and these mechanism analyses descriptive. They cannot replace the primary result. This comparison makes no claim about speed or official benchmark performance.
