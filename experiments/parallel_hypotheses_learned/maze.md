# Full-input shortest paths on tree mazes

Each maze is a spanning tree on a 5-by-5 grid of rooms. In the 9-by-9 raster, even/even coordinates are rooms. Adjacent rooms are joined by a single open corridor cell. Twenty-five rooms plus 24 corridors give 49 open cells. Start and goal are drawn as a uniform ordered pair of distinct rooms conditioned on a tree distance of at least six edges. The answer labels every cell on the unique path, including both endpoints. The input contains all walls and both endpoints. There are no query replies, program annotations, or route traces.

Generate from the repository root with `python -m experiments.parallel_hypotheses_learned.maze --out /scratch/ph8-maze.npz`. NPZ keys combine train/dev/ood with x/y/mask/ids. Inputs and labels are uint8 arrays of shape [N,81] in row-major order. Input symbols 2,3,4,5 encode wall, open passage, start, goal. Output 2 means off the path and 3 means on it. Mask is true on all open cells. Suggested supervised loss averages over all 49 open cells on every training board. Report exact equality of all 81 predicted labels, including walls, alongside open-cell precision/recall/F1 and the wall-error count. A model trained exclusively on open cells needs an explicit policy for walls; deterministic wall copying is a permitted topology prior if applied identically to all methods and disclosed.

The training and same-generator development draws use randomized depth-first carving. Out-of-generator draws use randomized Kruskal. All ordered source/goal pairs and boards from a given wall pattern, including all eight rotations/reflections, belong to a single group; sample only one pair per group. Generation globally rejects duplicate group IDs. Deterministic breadth-first labels were independently verified on all 2,560 boards by repeatedly deleting each unprotected leaf until the graph stops changing. On a tree every off-path subtree has a removable leaf; protected source and destination keep the chain connecting them intact. This exact algorithm is a strong domain-specific baseline. It solves 100% of all three splits.

| Split | Boards | Path cells, min–max | Mean |
| --- | ---: | ---: | ---: |
| DFS training | 2,048 | 13–47 | 21.91 |
| DFS development | 256 | 13–43 | 21.64 |
| Kruskal development | 256 | 13–33 | 17.29 |

Staged NPZ SHA-256 is 4dc0f91a7b77d65ad94b7e3d466225ba15b46ab0e99dbd8154fc3c54369c8d87 (NumPy 2.2.6). Kruskal changes local structure and the path-length distribution. Report length-stratified results to separate these explanations; the generators are two finite distributions over tree mazes, not evidence about cyclic mazes or unconstrained graph search.

## Independent trainable baselines

Register before their outcomes: train a local recurrent convolutional model from scratch for 384 updates, extending to 768 if its open-cell training F1 improves >=0.02 between steps 192 and 384. Width 16, 12 rounds, batch 16, AdamW 0.002, seeds 17/43/107. Input indicators concatenate all four cell symbols. All iterations receive those input symbols and all labels are final paths; no intermediate supervision. Hard-set wall outputs off-path. Score DFS and Kruskal once, after the training rule. A second comparator learns a convex mixture of outputs from finite pruning rules (neighbor thresholds one to four, iteration depths one, four, eight, sixteen, thirty-two). It protects endpoints by construction and sees only the same final labels for training. This strong tree-specific prior measures how cheaply a simpler solver can fit the task. Fit logits for each of 20 candidates by Adam 0.1, batch 64, 200 updates. These compared baselines run on CPU and consume no cluster allocation. They do not share the Sudoku initialization used in the main cross-family comparison.
