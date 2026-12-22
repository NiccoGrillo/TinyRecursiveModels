# C8 · Can one recurrent solver learn complementary search strategies?

22 December 2026 · Original Maze-Hard · Exploratory architecture screen · Locked before submission

[C3](../cooperative/HELD_OUT.md) adapted the solver itself. [C6](../cooperative/C6_LOCK.md) concentrated training on problems the other attempts missed. Neither established an advantage for peer communication. [C7](C7_ROLES.md) steered a frozen solver twice and changed [97 of 12,000 final grids](evidence/roles_overlap.json). [MIX1](MIX_LOCK.md) recovered missing references with two trained solvers. We want specialization in a single model with shared features and an unchanged per-attempt compute budget.

## Four training jobs

Use the [original training split and EBR preset](LOCK.md), seed 17, 50,000 updates from random initialization. Use only the 1,000 supplied puzzles and answers. No route checker, extra mazes, warm start, or test data in training. Each update uses 32 pairs, with independent starting states and noise. The first 32 records of the original 64-row sampler are offered to both halves. Within each pair, match step sizes, reset lengths and the puzzle actually retained across segments. After every segment, use a fair coin to pick which member's native stopping decision both follow. Draw 64 fresh states even when only some rows reset. Random draws align by update and slot. The number and identity of newly admitted puzzles can diverge once stopping decisions differ. The original 64-independent-row A1 training is an external reference.

| Arm | Output projections | Segment endpoint objective |
| --- | --- | --- |
| tied_mean | All weights shared | Ordinary |
| tied_pair | All weights shared | Paired |
| split_mean | Role-specific | Ordinary |
| split_pair | Role-specific | Paired |

In both EBR energy blocks, role A and role B share queries, keys, values and feed-forward feature extraction. Split models learn separate attention output and feed-forward output matrices. Each role always uses its own four matrices, starting on the first descent. Embeddings, energy head and decoder remain shared. A retains the original seed 17 initialization. B receives independent projection draws at private seed 810017. All parameters train. Tied and split use identical half-batch calls. Split stores 2,297,352 parameters versus 1,773,064 tied, with 1,773,064 active per attempt. Equal active work does not control for extra stored capacity.

For endpoint mean-cell StableMax losses a and b, ordinary training uses their mean. Paired training mixes that mean with the normalized soft minimum −T log((exp(−a/T)+exp(−b/T))/2) at T = 4/900. The weight on the latter is zero through update 1,000, rises linearly to 0.5 at 5,000, then stays fixed. This gives more credit to the closer trajectory while preserving at least half the ordinary endpoint gradient for each attempt. Record each role's share, exact hits unique to each, joint failures and identical errors. Native intermediate supervision, convergence, gradient window, optimizer, clipping and EMA remain unchanged. The objective rewards a successful attempt without explicitly rewarding difference, exchanging states or importing C6's route labels.

## Frozen comparison

Use only the final EMA. With the original seed 17 local A3 reader held fixed across all arms, run 8 × 42 descents per public test maze. Score two groups of four in orders AA, AB, BA, BB with the same noise assigned to each slot. A and B denote the role applied throughout one trajectory. All tied policies must agree. Keep the 1,000 public layouts in order. Use three common repeats, draw 86000000 + 100000 × 17 + 100 × batch for the original MIX1 comparison and offsets 100000000 and 200000000 for repeats 2 and 3. Also rerun the original seed 17 baseline with the same streams. These tests use a transferred reader trained on the original seed 17 solver, which may favor the original distribution. Keep lowest energy, whole-grid vote and availability separate from actual reader returns. Include strict and any-shortest metrics. Freeze every choice before reading test answers.

Primary screen requires split_pair's average AB and BA to beat **both** AA and BB on returned and available reference exact match, with positive lower 95% paired bounds on all four differences. Resample 1,000 whole layouts 50,000 times at seed 2145307, keeping repeats and orders together. Compare mixed policies to split_mean for the objective and tied_pair for the weight change. Compare against tied_mean, original A1 and historical two-fit MIX1 separately. Report individual role strengths, overlap, new exact grids, losses and transfer errors. More diverse errors alone cannot pass. This screen uses one training seed on a previously examined benchmark. No claim about learned cooperation, replication or generalization follows from a single pass.

Use one GH200 per fit, nine hours maximum. The scoring job follows the four successful exports, with a four-hour limit. Measure warmed, synchronized end-to-end generation and reader time at batch 16 on one GH200. Separate cached analysis from live execution. Serial groups mean 84 scheduled descents despite 42 steps per trajectory. A maximum of five user jobs includes pending requests.
