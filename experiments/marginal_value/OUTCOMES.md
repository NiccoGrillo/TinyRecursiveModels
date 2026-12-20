# What did the learned allocator buy?

**Both learned rules recovered nearly all the benefit of full depth.**
Ranking mazes by predicted improvement reached 98.619% strict success at
99.86 ms per maze. Ranking by the predicted chance of being wrong reached
98.610% at 99.68 ms. Extending every maze reached 98.625% at 171.64 ms.
The first two rules chose the same mazes for 94.4% of continuation slots.
**The primary test did not establish an advantage for predicting improvement
over predicting error.**

## What was held fixed

The [protocol](VALUE.md) fixes two continued EBR checkpoints (17, 53), four
individual readers (17, 53, 79, 107), and [8,192 new generated layouts](evidence/fresh.json)
at seed 8053631. The audit excludes 209,944 earlier wall patterns up to
rotation and reflection. These layouts are separate from the
[earlier continuation study](../live_budget/PLAN.md) and official Maze-Hard.
We evaluate each solver–reader pair separately. Counts pool 65,536
decisions over 8,192 layouts, with one reader per deployment.

Run eight starts for 42 descents per maze. In each batch of 16, commit
to five mazes before any further computation. Continue their 40 states,
packed together, to steps 84 and 168. The same reader selects one intact
grid from all available readings. Keep the early answer for each remaining
maze. The four allocation rules all spend 651 descents per maze on average.

The two learned rules use the same 20 [early features](priority.py) of
the scores, logits, energy and agreement among grids. Each reader has its
own fitted probabilities. Risk uses the predicted probability of early
error $p$. Gain also uses recovery given error $r$ and harm given success
$h$. Its score is $g=pr-(1-p)h$, the expected change in strict success.
The other two rules prioritize the lowest winning reader score and the
highest minimum energy. Neither receives the fitted probabilities.

We fit on the original 16,384 reader-training panels. Reader and allocator
training therefore overlap, which can make early predictions easier to
calibrate in training. Each solver run refit the four policies using the
same training panels across both solvers. The two
[coefficient files](evidence/jobs/9707276/17/9707276/policy.json)
were [byte-identical](evidence/jobs/9707276/53/9707276/policy.json).
No evaluation layout entered a fit. The 512 development panels served
as checks. The evaluation code saved choices and returned grids before
using answer labels.

## Performance and measured cost

| Policy | Mean descents | Strict solved | Strict % | Exact % | ms/maze | Mazes/s |
|---|---:|---:|---:|---:|---:|---:|
| Stop at 42 | 336 | 64,054 | 97.739 | 93.706 | 42.81 | 23.36 |
| Energy priority | 651 | 64,538 | 98.477 | 94.246 | 99.41 | 10.06 |
| Reader priority | 651 | 64,590 | 98.557 | 94.261 | 99.37 | 10.06 |
| Error risk | 651 | 64,625 | 98.610 | 94.307 | 99.68 | 10.03 |
| Expected gain | 651 | 64,631 | 98.619 | 94.333 | 99.86 | 10.01 |
| All to 168 | 1,344 | 64,635 | 98.625 | 94.350 | 171.64 | 5.83 |

[Complete results](evidence/report.json) include both solvers and every
reader. Strict success requires any shortest route with only empty-to-path
edits. The supplied shortest-path flags agreed with strict on every decision.
Exact requires the specific reference route.

Times are synchronized end-to-end measurements on one GH200 from resident
input to returned grids. Each policy ran for 24 development batches of 16
per solver after warmup, rotating policy order and reader. The table averages
the two mean times, with throughput computed from the resulting mean.
Both learned rules execute the same feature and forecast code and then use
one priority. Neither raw rule is charged for those features. This measures
batch throughput. The batch still waits for the five late completions.

Gain used 48.44% of full solver work. Throughput rose by factors of 1.715
and 1.722 on solvers 17 and 53. Risk gave 1.720 and 1.724. Peak incremental
device memory was about 2.90 GB per routed policy and 2.96 GB at full depth.
The [single allocation](evidence/allocation.psv) took 8,137 seconds in total,
including two fitting and archive-reading stages of 23.9 and 24.4 seconds
and prediction collection of 3,652 and 3,835 seconds. Both solver evaluations
ran sequentially within that reservation.

## Which differences survived the test?

All intervals are paired two-sided 95% percentile intervals. Each of 20,000
draws resamples 512 complete batches jointly over the eight deployments.
These intervals condition on the trained fits. Gains and losses count
decisions, which can differ on several deployments of one layout.

| Gain compared with | Strict gains / losses | Strict difference in points [95% interval] | Exact difference in points [95% interval] |
|---|---:|---:|---:|
| Error risk, primary | 7 / 1 | +0.009 [−0.002, +0.023] | +0.026 [−0.002, +0.055] |
| Reader priority | 48 / 7 | +0.063 [+0.026, +0.104] | +0.072 [−0.009, +0.154] |
| Energy priority | 95 / 2 | +0.142 [+0.085, +0.203] | +0.087 [+0.029, +0.148] |
| Full depth | 0 / 4 | −0.006 [−0.018, 0.000] | −0.017 [−0.075, +0.041] |
| Early stop | 584 / 7 | +0.880 [+0.734, +1.033] | +0.627 [+0.484, +0.775] |

The primary comparison required a positive lower bound and positive means
by every solver and reader. The solver differences were +0.012 and +0.006
points. The reader differences were +0.018, 0.000, +0.012 and +0.006.
The lower bound was negative and reader 53 tied. Against each raw rule,
both requirements held. The overall criterion requiring all three wins
therefore failed. On exact reference match the primary comparison gained
34 and lost 17 decisions.

Only five layouts had any strict discordance between gain and risk. Four
favored gain and one favored risk. All four strict losses of gain against
full depth occurred on one layout with solver 17. These sparse contrasts
do not establish equivalence. As a secondary check, risk gained one and
lost eleven decisions against full depth, −0.015 points [−0.035, −0.002].
The earlier study's accuracy margin was not the primary test here.

## Why did the two rankings perform so similarly?

Of 20,480 continuation slots per policy, gain shared 19,334 with risk,
11,065 with reader priority and 14,139 with energy priority. Gain and
risk chose exactly the same five layouts in 2,982 of 4,096 batch deployments.
The tables below decompose the saved routing masks and early and full
strict outcomes. A recovery changes failure to success and a harm does
the reverse.

| Continued by | Decisions | Recoveries | Harms |
|---|---:|---:|---:|
| Both learned rules | 19,334 | 577 | 6 |
| Gain only | 1,146 | 7 | 1 |
| Risk only | 1,146 | 0 | 0 |
| Neither | 43,910 | 4 | 0 |
| All decisions | 65,536 | 588 | 7 |

The common slots delivered 571 net recoveries. The 1,146 substitutions
bought six more. Relative to the net improvement of 581 from always
continuing, this is 99.3% retained by gain and 98.3% by risk.

The [live implementation](rollout.py) ran the actual compact continuations.
On continued mazes, compact execution changed the chosen grid relative to
the full-size run four times each for gain, risk and reader priority, and
three times for energy priority. None changed strict or exact correctness.
This permits the full-size decomposition above. For scale, replay with
five uniformly chosen slots averages 98.016% strict success in expectation.
Picking the five best changes in hindsight gives 98.636%. Neither reference
is a deployed policy.

## Calibration on the new layouts

Pooled estimates below weight each solver by the number of eligible decisions
for the component. The outcome for every forecast uses the full-size continuation,
including mazes that the policy would have stopped.

| Forecast | Events / eligible | Predicted % | Observed % | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Error at 42 | 1,482 / 65,536 | 2.335 | 2.261 | 0.009473 | 0.042471 |
| Recovery given error | 588 / 1,482 | 38.720 | 39.676 | 0.210693 | 0.605683 |
| Harm given success | 7 / 64,054 | 0.0141 | 0.0109 | 0.000109 | 0.001088 |

Across the same 16,384 training panels, the four readers made 398, 399,
398 and 401 early errors, with 153, 153, 153 and 152 recoveries. There were
0, 4, 0 and 3 harms among initially correct answers. Every harm model
therefore used the planned smoothed constant. Seven held-out harms are
too few to establish reliable conditional calibration. Mean predictions
alone also leave calibration within confidence ranges uncertain.

The mean gain forecast was +0.861 points against +0.887 realized. On the
slots chosen by gain the respective figures were +2.668 and +2.817 points.
Mean squared error for the predicted change was 0.005642, down from
0.005887 using the same risk estimate and constant conditional recovery
and harm rates. This 4.2% reduction in prediction error did little to
change which of the five slots produced a correct additional answer.

## Interpretation and checks

The evidence supports learning a priority from several early signals in
this setting. It does not isolate a useful extra contribution from modeling
conditional recovery. An independent comparison with sixteen fresh short
starts at comparable solver work remains open. The faster wide policy
from the [previous study](../live_budget/evidence/report.json) used different
layouts and streams. Its accuracy cannot be compared directly to this table.

The frozen [report code](report.py) verifies the two solver records,
training identities, model coefficients, priorities, five-slot masks and
score flags. The saved summaries reproduce byte-for-byte from the archived
groups. The groups omit raw predicted grids. Independent regrading of those
strings would require the private archives. Risk versus full, layout-level
discordance and the four disjoint slot groups above are supplementary
calculations from the same saved decisions.

```bash
python -m experiments.marginal_value.report --out /tmp/maze-value-report.json
cmp /tmp/maze-value-report.json experiments/marginal_value/evidence/report.json
```
