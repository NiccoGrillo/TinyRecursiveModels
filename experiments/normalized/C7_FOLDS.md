# C7 · Original Maze-Hard training only

22 December 2026 · Auxiliary teachers for training a small shared correction

The three 50,000-update A1 solvers each produced a reference answer somewhere in eight 42-step starts for all 1,000 training layouts. Mistakes left on memorized examples need not resemble those on new layouts. Build out-of-fold trajectories from the 1,000 original training examples. Keep all test data and generated examples outside training.

Assign each layout to one of four disjoint groups of 250 using rank under SHA-256 of a fixed prefix and the exact input grid. Use seeds 701, 709, 719 and 727. Each seed trains on the 750 layouts outside its group in the original file order. Use the same frozen EBR source, unaugmented data, batch 64, 50,000 updates, checkpoints and moving average as [A1](LOCK.md). Only the final moving average supplies a teacher for the omitted layouts. No public test calls or checkpoint selection. Verify all four partitions and audit membership before sampling.

These four jobs incur 200,000 additional training updates in total. They supply supervision and will not be deployed. The endpoint remains the original full-data EBR. A two-fit ensemble and the proposed correction have different training costs. Report separate costs for teachers, correction, solver and selection. Use the official exact answer as the sole label. A failed fold cannot be replaced with in-sample predictions. Each allocation uses one GH200 and at most nine hours. Count waiting as well as running jobs toward the five-job limit.
