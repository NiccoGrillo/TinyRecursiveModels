# Does learning who can recover improve allocation?

**Prospective Maze comparison, 20 December 2026.** A wrong prediction can be an
excellent reason to spend more time on a puzzle or a poor one. If all attempts
will remain wrong, additional steps buy nothing. We compare predicting the effect
of continuing with predicting the chance of being wrong now. We use a fixed
budget of five continuations per batch of 16. The solver, reader and number of
attempts are identical across routing policies.

## Records and separation

Use the original training archive 9673365 with pinned summary SHA-256
90af5c665c3519a435eed989103ce7ae3dbf57badfc1f6e326cee8e8c1a384c6.
There are 16,384 training panels of eight attempts at steps 42, 84 and 168.
The first 8,192 layouts use continued EBR seed 17 and the second 8,192 use seed
53. The separate 512 development panels serve as diagnostics. Reuse the four
frozen 9,600-step individual reader EMAs from 9682669. A reader sees its own
training candidates again when fitting its allocator. This can make the training
distribution too favorable. The development and evaluation layouts remain
separate. Every reader receives its own allocator, fitted across both solvers'
training panels. Each scoring job repeats that procedure and records the
coefficients before reading the fresh test. There is no reader ensemble.

Reserve all 8,192 generated layouts at seed 8053631 for evaluation. The [data
audit](evidence/fresh.json) excludes 209,944 earlier wall patterns up to the
eight grid symmetries, including the live-budget and paired-generation sets.
Report the fresh cohort separately from the official Maze-Hard task and from
the former test used to motivate allocation. No test threshold, fit, alternative
clock or sample size will be chosen from observations on this cohort.

## Target and fit

For a fixed reader let S and L be the strict correctness of its returned grid
at 42 and across 42, 84 and 168 respectively. Recompute the early choice in a
separate call on the first eight candidates only. Deduplicate within each
visible set. Use the complete bank only to obtain L. The strict grader never
participates in deployment. From early features X estimate

* p = P(S = 0 | X), the calibrated error forecast,
* r = P(L = 1 | S = 0, X), the chance of recovery conditional on error,
* h = P(L = 0 | S = 1, X), the chance of harming a correct answer.

The conditional expectation of L − S is g = p r − (1 − p) h. This decomposition
charges harms, includes every early answer, and directly predicts the expected
change in selected correctness. If r and h are constant, ordering by g reduces
to ordering by p whenever r + h is positive. Each continuation costs the same.
Choosing the highest five g values maximizes the sum of predicted gains subject
to the five slots. That interpretation assumes continuing a maze has the same
outcome regardless of which other mazes share the compact batch. Measure any
difference from the original full-size replay.

Compute the 20 features in [priority.py](priority.py) solely from early
energies, individual scores, validity logits, counts of distinct whole grids
or exact votes, and token disagreement. The two margins compare distinct
candidates, with zero used for a single unique answer. Neither the solver
identity nor a puzzle-specific rule enters the features. The risk baseline
uses exactly the same p term as the proposed policy.

Fit ridge logistic models by summed negative log likelihood with an unpenalized
intercept and one centered half-positive, half-negative pseudo-observation.
Standardize each covariate on the fitting rows and clip at ±5. Select the ridge
coefficient from 1, 8, 64, 512 and 4,096 by minimum pooled validation log loss
over four folds, partitioning whole training batches by index modulo four.
Refit on all eligible training rows. For any component with fewer than 20
observations of either class, use a smoothed constant (positives + 0.5)/(n + 1).
Record all class counts. Conditional labels, especially harms, can be scarce.
The term calibrated refers to fitting a probabilistic map on training outcomes.
Assess its empirical calibration independently on held-out predictions.

## Fixed comparisons

Use the same 30 + 12 packing, energy, noise, clocks and early duplicate handling
as [live execution](../live_budget/PLAN.md). The first eight starts share every
random draw within a solver. The two test streams begin at 15100017 and 15100053.
Add 100 per batch and use offsets 1 through 4 for the successive 42-step blocks.
After 42 steps select the five largest priorities per reader and batch. Resolve
ties by original input position and restore input order before continuing.

| Policy | Priority or decision | Mean descents |
|---|---|---:|
| gain | g | 651 |
| risk | p | 651 |
| reader | negative winning reader score | 651 |
| energy | minimum energy among eight | 651 |
| short | always return the early winner | 336 |
| full | always continue all eight to 168 | 1,344 |

Commit every routing decision before computing a late state. During accuracy
evaluation share identical selected row sets and initial prefixes only.
Run all distinct compact continuations with five active layouts and score
the resulting 24 candidates independently using the frozen reader. Keep the
other eleven early choices. Verify stand-alone answers against this shared
execution on development inputs. Save and hash every decision and returned
grid before reading the test answers. Score strict shortest solutions, supplied
shortest-path success, and reference exact separately.

Time each policy from resident input through a returned batch of grids on
one GH200, 24 synchronized development batches after warmup, rotating execution
order and reader. Include random draws, gathers, reader calls, priority evaluation,
compaction and restoration. Charge neither gain nor risk features to raw reader
or energy baselines. No assumption of external queue refill or single-request
latency. Keep fitting, benchmarking and evaluation costs separate.

## Decision and diagnostics

The primary contrast is gain minus risk on actual strict returned success.
Average paired differences across the eight solver–reader deployments and
within each original batch. Resample 512 complete batches 20,000 times with
seed 27611, preserving every pairing, for two-sided 95% percentile intervals
conditional on these fits. Report helps, harms, effects for each fit and by
each solver and reader. Require a positive lower bound and positive means by
every solver and reader. A degenerate interval cannot pass. Require the same
direction and uncertainty criterion against raw energy and raw reader before
claiming superiority to those practical alternatives. Other contrasts are
descriptive. Even a gain at matched solver work may incur overhead.

Report the overlap of routing decisions, compact versus full-size answer
drift, probability losses for the three components, predicted versus realized
gain, and error on gain relative to a constant conditional recovery/harm
forecast. Count how often the extra slots change the returned solution.
For scale give the analytic uniform-five expectation and a per-batch hindsight
bound using the full-size outcomes. These two references apply to replay only.
