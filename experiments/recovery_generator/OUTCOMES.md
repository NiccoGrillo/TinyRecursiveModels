# Temporary hints helped search, with no established benefit from two histories

**21 December 2026.** On [16,384 fresh generated mazes](evidence/fresh.json), the two-history model solved 98.453%, versus 98.425% with private hints. The registered comparison gained 137 decisions and lost 128. Its +0.027 percentage point difference had a 95% interval [−0.073, +0.128]. The solver and reader pairings gave opposite effects, +0.226 and −0.171. **The primary test failed.** A separate comparison chosen after scoring points to a new question about one earlier history.

## What changes during the solve

Keep four ordinary answers at step 42. Run four more attempts for six steps. A learned model sees each new worker’s own early state and can additionally read predictions from completed attempts. It can leave the input unchanged or choose one of two fields that change up to 72 of 900 cell embeddings. Apply the field from steps 7 through 18. Restore the original input for steps 19 through 42. The same frozen reader chooses one of the eight finished grids.

The three fits per solver differ in what fills two history slots. Private hints use the worker’s own readings. A single source repeats one earlier history. The paired model gets two distinct earlier histories. The [training procedure](LOCK.md) gives all three methods 6,000 optimizer updates and evaluates all 81 combinations of the four workers’ actions for the training signal. During deployment each worker chooses one action. In training the paired worker uses both records 70% of the time, the first or second alone 10% each and its own readings 10%. The single-source worker uses one donor 90% of the time and its own readings 10%. The one-donor replay is therefore familiar to the paired worker.

## Selection after two waves

Two solver fits each evaluate the same layouts. Every policy uses 336 solver updates and one deployment uses one reader. A rescue counts a correct returned grid among the 1,161 solver-layout pairs where all four original attempts failed. Availability asks whether any of the eight grids could succeed. The fixed policies vary how many of the first four starts take another 42 steps. The other positions get fresh starts.

| Second wave | Strict | Exact | Available | Rescues | ms per maze |
|---|---:|---:|---:|---:|---:|
| Four fresh | 97.400% | 93.506% | 97.412% | 312 | 44.48 |
| Two continued and two fresh | 97.415% | 93.530% | 97.427% | 317 | 44.67 |
| Private hints | 98.425% | 93.448% | 98.438% | 649 | 44.71 |
| One history | 98.654% | 93.542% | 98.672% | 726 | 44.72 |
| Two histories | 98.453% | 93.225% | 98.465% | 658 | 44.80 |

The two-history model beat all five fixed splits, but lost 0.201 points [−0.299, −0.104] to the one-history model. That comparison reversed sign between fits (+0.159 and −0.562). Intervals resample whole layouts with both fits together 20,000 times and condition on the trained models. Secondary intervals are descriptive. The [complete report](evidence/report.json) records every split, each replay, timings, actions and disagreements.

**Concurrent execution.** A private worker only needs its own trajectory. Run all eight together with matched parallel draws, allowing private hints on the last four. The success rate rose from 97.397% to 98.395%, +0.998 points [0.851, 1.147]. There were 409 gains and 82 losses. Time rose from 43.51 to 43.78 ms per maze. Reference agreement moved from 93.411% to 93.353%. These draws are separate from the two-wave comparison.

## What the interventions establish

Among the 4,644 recipients after four initial failures, 49 succeeded only with both histories when compared with repeating either one or using only their own readings. There were 21 in the symmetric reverse case, where both failed and all three replays succeeded. In 459 cases the paired recipient failed and at least one of the three replays succeeded. The signed interaction was −11.370 points [−13.390, −9.386]. Alignment mattered, but these counterfactuals provide no consistent evidence for complementary information from two sources.

## A new comparison to replicate

The [exploratory analysis](one_source.py) uses the same sealed decisions. It was chosen **after** the primary results were known. Against private hints the one-history worker gained 177 decisions and lost 102, for +0.229 points [0.131, 0.330]. Fit 17 improved by +0.067 and fit 53 by +0.391. Availability rose by +0.235 points. Among the 1,161 first-wave failures it returned 77 more solutions. Against ordinary retries the difference was +1.254 points [1.099, 1.410]. These results warrant a fresh comparison across more fits.

All 131,072 single-source recipients chose the second field. Each private fit also always chose one field, a different one for each fit. The paired model chose both alternatives in one fit and only the first in the other. None of these deployments ever chose to abstain. A field can still depend on the puzzle, trajectory and source. Test an always-active field and change the history supplied to the trained one-source model before crediting conditional routing.

[Exploratory estimates](evidence/one_source.json) · [Training receipts](evidence/training.json) · [Evaluation jobs](evidence/eval/allocation.psv) · [Analysis](recovery_report.py)
