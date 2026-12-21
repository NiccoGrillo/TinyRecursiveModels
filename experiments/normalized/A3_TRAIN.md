# Maze-Hard A3 · second lock · 21 December 2026

This fixes training before any fit. The endpoint, paired inference and decision rule in [LOCK.md](LOCK.md) stand. [Scorer definitions](SELECTION.md) specify inputs, architecture, duplicates and labels. [Training-only audit](evidence/reader.json) fixed the mixture before this document.

## Where the examples come from

For each EBR fit (17, 53, 107), use its own ten moving averages at 5,000, 10,000, …, 50,000 updates. The final snapshot alone offered mixed reference-correct and incorrect options on just 10, 10 and 8 training mazes respectively. Across snapshots the unions were 915, 962 and 966. Earlier solvers therefore supply alternatives that sometimes fail on puzzles the final solver has memorized. That can help teach ranking. Whether the errors resemble those at test time is open. Ten snapshots of one solver are correlated.

Each example is a single untransformed maze with eight attempts read at steps 42, 84 and 168 from one checkpoint. A scorer may choose any of these 24 grids. No pooling across snapshots in an example. No checker, augmentation, difficulty weighting, extra maze or public evaluation input.

## What changes between fits

Train full, local and scalar separately for each seed. The full model uses multiscale spatial features. Local retains a 3 × 3 stem and global pooling with equally costly pointwise blocks. Scalar can learn count, clock and energy shortcuts. Each reads identical examples in identical order. Seed torch with 310000 + solver seed before constructing each model. Full and local share the initial stem and scoring head. All three begin with the same energy preference. Only the scorer learns.

* Permute file indices 0 through 999 with NumPy PCG64 seed 2145308 once. Reserve the last 200 layouts at **every** checkpoint for one final internal diagnostic. The EBR solver has seen all 1,000. These 200 test only the reader on solver training examples and cannot establish benchmark performance.
* Each update draws one example from each checkpoint. Independently reshuffle the same 800 fit indices for every checkpoint in ascending order each epoch with one PCG64 stream seeded 410000 + solver seed. Twelve complete epochs give 9,600 updates at batch ten, 96,000 panels per model. Keep homogeneous examples. Only mixed panels enter the two ranking terms. Use all supplied exact-match labels for the balanced binary term. Retain the inherited weights 1, 0.6 and 0.35 for binary, pairwise and log-mass loss.
* AdamW, betas 0.9 and 0.95, epsilon 1e-8, weight decay 0.01 on all parameters, global gradient norm clipped at 1. Linear warmup from step 1 to 0.001 at step 400, cosine decay to 0.00008 at 9,600. FP32 weights and activations, TF32 products allowed. Start an exponential moving average at initialization with decay 0.99. Only the final moving average qualifies. No checkpoint or hyperparameter selection.
* Evaluate that average once on the 200 reader-reserved layouts per snapshot. Save per-layout choices privately, publish aggregates. Rerun a failed fit from initialization with the same stream. Count failed attempts. Run serially on one Isambard GH200. Record synchronized training cost, peak memory, environment, code and checkpoint digests. Account separately for the existing rollout collection.

## What would count as success

Use only the final 50,000-update solver paired with its own trained reader for the original public 1,000-maze benchmark. Freeze one bank per seed before scoring. Report exact reference, any shortest and strict shortest, paired rescues and losses, missed available solutions, selection time and end-to-end costs. Compare energy and whole-grid vote on identical banks. Primary support requires full minus local exact match above zero for all three seeds and a positive lower bound of the paired 95% interval across layouts. Scalar parity would weaken attribution to spatial processing. A gain in this study would support **selection** among existing answers. C3 tests **generation** of better answers on a separate data stream.
