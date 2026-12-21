# More training helped both editors

**The longer schedule passed its [predeclared test](EVALUATION.md).** Across both editor designs and both solver fits, 16,000 training updates instead of 8,000 raised returned strict accuracy by **0.255 percentage points [0.204, 0.307]**. All four combinations improved. Access to another attempt's history had no net effect at the longer budget. Both editors reached **98.471%**.

## A separate test with the same starting guesses

On [16,384 new generated mazes](evidence/fresh.json), each continued EBR fit ran the same eight starts for every editor. Four starts provided histories at steps 18, 30 and 42. Each of four workers produced one new whole grid after four rounds. The private worker saw its own history twice. The paired worker also received another attempt's history. A frozen energy-free reader selected one of the twelve answers. No editor could remove a starting grid.

All models were fitted separately from the same initialization per seed. The two budgets used the same first 8,000 batches and augmentations, with a different cosine learning rate schedule. The [training audit](FITS.md) precedes test scoring. The increase measures this whole change of training recipe. It does not isolate additional steps at a fixed learning rate. Inference architecture, depth, width and observations are unchanged.

Each row covers the same 32,768 searches, one per maze and solver fit. Strict accepts any shortest route preserving all other cells. Exact requires the particular reference route. Rescues count valid answers returned on 833 panels where all eight original attempts failed. Three other panels had a valid original but the reader overlooked it in every editor condition.

| Method | Strict | Exact | Rescues |
| --- | ---: | ---: | ---: |
| 8 ordinary starts | 97.449% | 93.210% | 0 |
| 9 ordinary starts | 97.559% | 93.246% | 36 |
| 10 ordinary starts | 97.650% | 93.253% | 66 |
| 11 ordinary starts | 97.791% | 93.283% | 112 |
| 12 ordinary starts | 97.845% | 93.271% | 130 |
| 8 plus paired edits, 8,000 updates | 98.160% | 93.546% | 233 |
| 8 plus private edits, 8,000 updates | 98.273% | 93.613% | 270 |
| **8 plus paired edits, 16,000 updates** | **98.471%** | **93.674%** | **335** |
| **8 plus private edits, 16,000 updates** | **98.471%** | **93.671%** | **335** |

## Where the improvement came from

Average the four paired differences on each layout before resampling 16,384 complete layouts together 20,000 times. Of the 65,536 fit-specific comparisons, longer training gained 180 correct selections and lost 13. Across layouts, 127 improved on balance, seven worsened and 16,250 tied. The probability of overlooking a valid answer never changed. Each switch in strict success came from a change in availability.

| Longer minus shorter | Solver 17 | Solver 53 | Mean in points [95% interval] | Gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Paired | +0.287 | +0.336 | +0.311 [0.244, 0.381] | 110 / 8 |
| Private | +0.238 | +0.159 | +0.198 [0.146, 0.253] | 70 / 5 |
| Both | +0.262 | +0.247 | **+0.255 [0.204, 0.307]** | 180 / 13 |

Exact reference agreement improved by 0.093 points [0.038, 0.150] on average. This and all secondary contrasts are descriptive. All intervals condition on the trained checkpoints, random draws and reader fits. These fits share training examples and ancestry.

## Why the tie matters

At 8,000 updates, supplying a second history cost 0.113 points [−0.168, −0.061], consistent with the [first sample](../answer_revision/OUTCOMES.md). At 16,000, each model won 13 times and lost 13 times on each solver. Across both, the difference was 0.000 points [−0.043, 0.040]. They shared 309 recoveries. A perfect hindsight switch could have had 26 more successes than either one, which is not an available inference strategy. Equal scores cannot establish equivalent behavior or that the extra information causes any particular improvement.

The private editor recovered 335 failures on 279 distinct mazes, with no strict losses against eight ordinary starts. It changed multiple cells in 281 returned corrections. In 247, some corrected symbol was absent at its location in all four editable endpoints. Each editor still had access to its own earlier probabilities. Training included additional verified solutions. We have yet to isolate the benefit of earlier readings or recurrence relative to a similarly trained editor seeing only final predictions.

Against twelve ordinary starts, private editing gained 238 and lost 33 decisions, +0.626 points [0.519, 0.736]. These ordinary controls append independent starts to the same eight. This comparison has no deployment timing. The [earlier timings](../answer_revision/OUTCOMES.md) concern different models on different layouts. The short study and this study each use new generated data, with no official benchmark claim.

## Which failures remain?

In the [same descriptive breakdown](DIVERSITY.md) as the earlier study, 472 failed panels had four distinct editable grids. On this subgroup, paired recovery rose from 216 to 311 and private from 254 to 312. That accounts for 153 of the 167 net gains across both models. On 191 panels with eight identical wrong grids, every editor recovered the same single case. Four extra ordinary starts solved six. Diversity might mark easier failures. We did not manipulate it in this comparison.

## Reproduction

The [training jobs](evidence/allocation.psv) used 1,742 GPU seconds and the [scoring jobs](evidence/eval/allocation.psv) another 2,384, excluding earlier solver and reader training and caches. The [report](evidence/report.json) records per-solver checks, signatures, outcome counts, timing of joint collection and the directional changes. Rebuild using `python -m experiments.revision_budget.report --out /tmp/replication.json`. The two cohorts should remain separate.
