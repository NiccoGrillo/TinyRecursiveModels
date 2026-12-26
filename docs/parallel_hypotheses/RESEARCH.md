# Can one solver learn what a second solver contributes?

**Research priorities · 26 December 2026** · [Three-page draft](../../experiments/submission/paper.pdf) · [Evidence and derivations](../../experiments/normalized/C9_MATCHED.md) · [Literature review](PRIOR_ART.md)

**My recommendation is to keep the steerer first.** Find out whether it can recover a route that ordinary computation misses, and whether it needs the particular path of reasoning to do so. Then let a selector decide when to intervene. Use the existing reader throughout live comparisons. Give the reader a separate training study if it hides a repeatable gain in generation. The [C11 outcome](../../experiments/normalized/C11_RETURN.md) is unknown. The ideas below are alternatives to decide between once it is verified.

## 1. Two kinds of value in a failed attempt

Imagine the same maze run three times. One solver repeatedly heads into the same dead end. A second solver usually avoids it. An intervention learned from the shape of the maze or a recurring prediction could help every run. On another maze, different attempts get stuck in different places. The useful intervention might depend on what the current attempt has already committed to.

We can now distinguish these possibilities more carefully.

* **A different set of weights can help repeatedly.** After a solver missed on eight starts, four fresh starts solved 10.28% of the eligible groups. A different solver on those very same fresh starts solved 48.89%. After two separate groups of eight missed, the rates were 4.75% and 45.25%. These are [retrospective comparisons](../../experiments/normalized/C9_MATCHED.md) on 97 and 71 public mazes.
* **Much of the benefit looks persistent.** With no failure screen, mixing weights added 357 strict successes and lost 61 over 18,000 comparisons. Of the net 296, **257** came from solver–maze pairs whose first four attempts missed on every observed draw. Three draws give limited evidence about persistence. A donor swap within a maze may leave this signal intact.
* **Noise has a measurable limit under a specific restriction.** The estimated gain possible by changing dependencies alone, while never raising the expected hit count on any particular maze for the given solver, is at most about 1.17 points. Mixing achieved 1.64. The estimated excess is 0.47 points with a narrow lower margin. This [exploratory calculation](../../experiments/normalized/C9_MATCHED.md#how-far-could-changing-noise-dependence-alone-go) motivates changing which problems a solver can handle. It does not exclude noise policies that change those probabilities.

The practical target is to **shift success toward a solver's blind spots while preserving its strengths**. Two solvers already achieve this without communicating. Any claim about cooperation needs separate evidence.

## 2. What C11 can decide

C11 leaves four ordinary answers intact and steers four fresh starts through the first 39 of 42 steps. Solo sees the maze. Peer also sees predictions from the first four. The Team variants give extra credit for covering missing solutions. [The registered primary test](../../experiments/normalized/C11_LOCK.md) is Peer Team versus ordinary sampling on all 9,000 decisions.

| Verified outcome | What it supports | First decision |
|---|---|---|
| Availability and returns pass | A useful system on these fits | Replicate the fixed variant. Check latency, training cost and a new evaluation cohort before increasing complexity. |
| Availability passes, returns miss | More solutions reach the reader | Freeze the candidate sets. Count new routes rejected and switches on commonly solvable cases. Test reader adaptation on identical grids. |
| Solo Team is competitive, or same-maze donor swaps have little effect | A generic correction or a stable solver-specific error may explain the result | Keep the simplest effective control. Ask whether the **recipient's own history** helps, separately from donor access. |
| Coverage misses, especially if gains concentrate on one solver | No scaling case for that configuration | Examine the training teachers and distinguish weak intervention, missing alternatives and destruction of good trajectories before choosing the next mechanism. |

Do not promote a secondary arm into the primary comparison. In the first 400 updates, 350 of Peer Team's 365 training gains came from teacher 701. The other teachers together gained 15 and lost 37. Teacher and held-out subset change together. [Warm-up](../../experiments/normalized/C11_RUN.md) measures exact labels during training, with no estimate of strict test performance.

## 3. The next decisive test

Use the proposed failed-trajectory dataset on training mazes. Keep all versions of a layout in one split. A **prefix** is the actual solver state and observable history at a fixed step. Use one ordinary continuation to identify a failure. Restore the earlier state and use independent fresh randomness for the comparison, identical across the actions being compared. Replaying only the known losing suffix makes a no-change control lose automatically.

Report three populations separately. A failed slot with a successful sibling measures individual repair. Eight failed slots measure whether the system acquires a missing solution. Previously covered groups expose harm. No correctness signal or puzzle rule may guide deployment.

**Compare two budgets.** At step 21, diagnosing eight already completed failures costs 336 original steps plus 168 retry steps. At the same extra 168, compare with eight new 21-step starts and four new 42-step starts. A live policy gets 168 steps to reach eight prefixes, then 168 to spend before seeing the future. Save the early answers. Compare against both ordinary 8 × 42 and 16 × 21 with the same reader and account for its extra candidates. The [width study](../../experiments/normalized/WIDTH_RESULTS.md) makes restarts a serious competitor.

**A test for an individually tailored correction.** Take two exchangeable prefixes of the same maze at the same depth, solver and role. Freeze the other seven candidates, all peer information and the evaluation rule. Generate corrections A and B before drawing any new suffix. Apply each correction to each prefix, keeping the randomness within a row identical. Include unchanged continuations.

| Illustrative strict success probability | No change | Correction A | Correction B |
|---|---:|---:|---:|
| Prefix that proposed A | 15% | 50% | 20% |
| Prefix that proposed B | 20% | 25% | 45% |

The assigned corrections average 47.5%. The exchanged corrections average 22.5%. The 25-point difference measures the benefit of matching in this example. If A helped both prefixes equally, the contrast would cancel. The 30-point improvement over no change asks a separate question. **Both comparisons matter.** Preserve masks, magnitudes and locations in the exchange. Compare with changing magnitude alone and with fixed maze-only advice. Keep the two rows equally eligible. Allowing peer evidence to change would mix recipient matching with team allocation. This is a proposed diagnostic, with illustrative numbers only.

## 4. Two ways to go beyond a static change

**First choice to investigate after C11 — learn which random movements to favor.** EBR already adds fresh noise before each energy update. On training prefixes, examine whether a particular movement systematically precedes an all-eight failure. A small component could shift the next random update away from it. If both directions work but small movements leave the solver stuck, it could instead increase variation along that direction. Retain the sampled component so several plausible routes remain possible.

There is a precise [local signal and a failure case](PRIOR_ART.md#can-failures-teach-a-useful-noise-change). It can use failure examples without labeling one correct next move. It has almost no reliable signal when every move fails. A sign reversal, tuned global noise, history-independent changes and a matched reset are essential controls. The effect of intervening on noise must be distinguished from C11's change to the input embedding.

**If ordinary continuations almost never escape — teach the difference between solvers.** On training layouts unseen by either teacher, ask where two frozen solvers succeed in opposite directions. A single deployed solver could learn a temporary change from the successful teacher's *sequence of symbol predictions* relative to its own. This is related to [distillation of teacher changes](https://arxiv.org/abs/2610.10460), which studies differences relative to teachers’ own initial models. Here the proposed comparison is between two runs on the same input. Preserve complete alternative paths, since averaging incompatible paths can destroy both. Compare with the same final answer supervision, equally hard examples from the same solver, time-shuffled advice and a second independent solver at inference. Route selection by the reference remains training-only.

There is a data constraint. The [four existing teachers](../../experiments/normalized/C7_FOLDS.md) omit disjoint quarters. Only one teacher is out of sample for each maze. A clean comparison would require overlapping omissions, for example a second independent fit on the same split. Check how often the teachers would supply unique useful examples before investing in a full set. Do not silently use a teacher that memorized the target.

## 5. When to add the selector

A selector should estimate **what one more block of work buys this whole group**. The reader estimates which existing answer to return. In [one step-21 replay](../../experiments/normalized/WIDTH_RESULTS.md#can-an-early-reader-decide-which-attempts-to-continue), continuing the reader's top four rescued two groups, its bottom four rescued 18 and four fresh starts rescued 50. Record the reader's score as an input and compare against allocating by that score alone, cheap duplicate pruning, random allocation and restarting.

Only advance to repeated allocation after a frozen intervention beats ordinary continuations and competitive restarts on missing groups with acceptable harm. At 4% all-miss prevalence, rescuing one in four adds one point overall. Losing 1.05% of previously covered groups eliminates it. The eventual test is strict **returned** accuracy at matched time and work on unseen layouts. A paper can also stand on a replicated explanation of the limits of sampling if the learned component falls short. See the [submission readiness checklist](../../experiments/submission/READINESS.md).
