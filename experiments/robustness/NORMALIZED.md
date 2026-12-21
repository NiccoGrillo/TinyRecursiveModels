# What counts as a fair comparison?

**Original proposal, 21 December 2026.** The three solver runs have since been submitted under the [frozen protocol](../normalized/LOCK.md). See the [study record](../normalized/README.md) for implementation and progress. Start with Maze-Hard. Use the existing [official scoreboard](../official_eval/README.md) to track performance, the [fresh comparisons](PLAN.md) to check generalization and the following design to test training fairness.

## Keep the question fixed

The main model is a solver followed by a learned selector. The solver produces complete candidate grids. A multiscale network scores each grid against the puzzle and returns one intact grid. It cannot change a route or communicate evidence to another solver. The primary question is whether learning to score spatial structure improves **exact match** over a smaller learned selector at equal supervision. The separate engineering question is whether this is a good use of the total training and inference budget.

### Three comparisons using shared solver seeds

| Comparison | Fixed inputs and solver | Methods | What the difference measures |
| --- | --- | --- | --- |
| Paper reproduction | Original 1,000 Maze-Hard training mazes, three fresh EBR training seeds, 50,000 updates each, batch 64 | First sample and lowest energy of five samples at 336 steps | Replication of the [EBR paper, Appendix D](https://arxiv.org/html/2611.08977v1#A4) |
| Selection under original data | Same three frozen solvers, same 1,000 layouts as the only training source, paired test noise and identical saved predictions | Energy, most frequent grid, supervised local patch scorer, full multiscale reader | What ranking contributes when data, labels and solver are matched |
| Value of additional compute | Same original training data, solver seeds and total measured training cost | Full reader system versus extra optimization of the baseline solver | Whether spending the budget on ranking is worthwhile |

The existing runs with 32,768 generated solver-training layouts and 16,384 additional reader layouts stay in a separate extra-data table. They answer what works when generation is allowed. The 12,000 solver continuation steps are already shared by the compared methods. The reader's extra 9,600 updates, prediction collection and correctness labels are additional resources. Training a separate identical solver for each selector would add variation without making the comparison fairer.

### Training and scoring

1. Reproduce the pinned [EBR implementation](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30) from independent initializations. Use the published training schedule, final moving-average weights and fixed inference rules. Preserve per-seed logs. Do not select checkpoints by test performance.
2. First audit the training predictions for useful mistakes. A reader needs cases where candidate quality differs. If the final solver has memorized the 1,000 training layouts, collect intermediate predictions during training or generate out-of-fold predictions on those same layouts. Decide this using training data alone and count the added compute. Freeze this choice, seeds, schedules and the primary comparison before test inference.
3. Derive exact correctness only from the provided training targets. Train the learned scorers on precisely the same candidate pools, targets, draw schedule and optimization budget. Match parameter count and training FLOPs as closely as possible and report residual differences. Give both the same ancillary inputs such as energy. A reader trained with a shortest-path checker belongs to a separately labeled supervision condition.
4. Evaluate both the authors' five final grids and our eight starts with readings at 42, 84 and 168 steps. For the primary selector comparison use the latter 24 grids, held bitwise identical across all choices. Evaluate the original one-start policy separately for its timing. Charge scoring overhead and compare at matched measured latency as well as recurrent steps. Charge all additional training work, including any scoring labels or extra data generation, to the system using it.
5. On the full 1,000 public test mazes, count one exact prediction per method, maze and seed. Report the mean and each independent solver result. Give separately the any-shortest-path and grid-preserving shortest scores on those same outputs. Use paired differences with seeds retained within layout, disclose training-seed spread and compare on new, untouched generated mazes after freezing. Public test data have already been examined. The 1,024 altered single-route variants are a sensitivity study, not the Maze-Unique benchmark.

## Hold Maze-Hard fixed when changing the solver

The missing transfer test is the same scoring network on TRM and EBR for Maze-Hard. Use one reader interface that consumes the puzzle, candidate and normalized readout time without requiring EBR energy. Compare confidence, voting and the same learned reader on each identical set of grids. Distinguish reusing EBR-trained reader weights unchanged from refitting the reader on a new solver's training proposals. Report both the fraction of cases with an available solution and the fraction actually solved. A zero selection gain is uninformative about the reader if a simpler rule has already found every available solution.

Plain TRM starts from the same recurrent state, while EBR makes stochastic attempts. First hold input, transformations and readout times fixed across the selectors within each solver. For a common diversity control, supply both solvers with the same rotations and reflections of the maze, undo every transformation, and time the entire process. This intervention uses task knowledge. Report the single-orientation paper setting separately. Avoid claiming equal computation from equal step counts across model families.

## Sudoku stays separate

The current intervention changes inference on a frozen TRM-MLP reproduction. Keep the 422,786-puzzle public test, native 16 rounds, serial 26, both 26-round two-view policies and single-view checks. Rank with the same confidence rule. Report symmetry-specific methods separately. The next training replication should train independent TRM-MLP seeds from the [original recipe](https://github.com/SamsungSAILMontreal/TinyRecursiveModels), then use each seed for every inference rule. No additional reader training is required by these Sudoku policies. Other published models such as EBR are external benchmarks with their own work units and budgets.

## Decision

Do not change the main architecture, training corpus, selection criterion and reported metric together. First show a repeatable advantage over the simpler equally supervised scorer. If route validity improves but exact agreement does not, describe the result as a route-validity improvement. If extra solver training is equally effective at the same cost, report that trade-off. Keep reader-free baselines, failed seeds and the cost of fitting the selector visible.
