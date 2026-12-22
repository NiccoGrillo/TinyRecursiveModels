# C8 · Can one Maze-Hard solver learn two useful search strategies?

22 December 2026 · [Locked design](C8_LOCK.md) · [Run instructions](C8_RUN.md) · [Verified jobs](evidence/c8.json) · [Scores and timings](evidence/c8_results.json)

**Mixing roles found more solutions. The reader did not reliably turn those gains into more exact answers, so C8 missed its prespecified target.** The clearest evidence comes from switching roles within the same trained model while holding every starting state and noise draw fixed.

## What changed

We trained four Energy-Based Reasoners (EBRs) from scratch for 50,000 updates with seed 17 on the original 1,000 Maze-Hard training puzzles. The original EBR uses 64 independent rows. C8 offered 32 puzzles to two groups of 32 rows, pairing their stopping and reset schedules while giving each attempt independent noise.

* **Tied** models share all weights. **Split** models give roles A and B separate attention and feed-forward output matrices in both recurrent blocks. Each attempt uses one role throughout. This stores 2,297,352 parameters while keeping 1,773,064 active per attempt. Roles exchange no states.
* **Mean** training averages the two endpoint losses. **Paired** training shifts some weight toward the attempt closer to the supplied answer. Both use the paired schedule.

We tested the final moving-average weights on 1,000 public test mazes with three matched noise draws. The same [local reader](A3_RESULTS.md) selected one grid from eight. It trained for 9,600 updates on predictions from ten original EBR checkpoints and 800 training mazes. This may favor the original solver.

## Results at eight attempts of 42 steps

**Available** means at least one attempt succeeded. **Returned** measures the reader's choice. **Exact** requires the supplied grid. **Strict** accepts any shortest route preserving all other cells. The **published** route check can overlook altered endpoints. A or B alone uses all eight starts. A + B averages four starts each in both orders, giving 6,000 decisions versus 3,000 for each single-role row.

| Training | Roles | Exact available | Exact returned | Strict available | Strict returned | Published returned | GH200 ms / maze |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original EBR | Shared | 92.30% | 88.10% | 95.57% | 94.13% | 94.13% | 46.39 |
| Tied mean | Shared | 87.37% | 72.53% | 91.60% | 78.30% | 96.30% | 46.41 |
| Tied paired | Shared | 81.07% | 48.70% | 85.60% | 51.93% | 94.97% | 46.49 |
| Split mean | A | 92.37% | 84.53% | 96.17% | 92.33% | 95.63% | 46.50 |
| Split mean | B | 91.87% | 87.10% | 95.53% | 94.13% | 94.13% | 46.51 |
| Split mean | A + B | 94.70% | 86.95% | 97.33% | 93.68% | 93.68% | 46.49 |
| Split paired | A | 91.67% | 86.60% | 95.90% | 94.97% | 94.97% | 46.47 |
| Split paired | B | 92.47% | 86.03% | 96.03% | 93.60% | 93.60% | 46.47 |
| Split paired | A + B | **95.12%** | **86.88%** | **97.92%** | **95.03%** | **95.03%** | 46.43 |

Two consecutive groups of four cost 84 sequential steps and 336 total descents per maze. Times average warmed, synchronized generation and selection at batch 16 including padding. Shared models use the first order because all assignments gave identical predictions. Each fit took 2.45–2.53 hours on one GH200. Scoring took 41 minutes.

### Prespecified comparison

Split paired had to beat **both** single roles on both exact metrics with positive lower 95% bounds. We resampled whole layouts 50,000 times keeping all draws and orders together. Changes are percentage points with paired intervals.

| Split paired A + B versus | Exact available | Exact returned |
| --- | ---: | ---: |
| A alone | +3.45 [2.38, 4.60] | +0.28 [−0.38, 0.97] |
| B alone | +2.65 [1.70, 3.67] | +0.85 [−1.02, 2.70] |

Against B alone, mixing added 201 references and lost 42. Against the original EBR, exact availability rose 2.82 points and returns fell 1.22. The paired loss added only 0.42 points of availability over split mean [−0.45, 1.27]. The earlier [two independent EBRs](evidence/mix.json) reached 95.20% available and 89.97% returned across six ordered pairs on one draw. That comparison used twice the solver training and different draws.

## What the post hoc audit found

[Replaying sealed predictions](c8_audit.py) exposed two issues in the [audit counts](evidence/c8_audit.json).

* **Endpoint damage.** All 540 tied-mean and 1,291 tied-paired returned routes that passed the published check but failed strict changed exactly one endpoint. Tied mean usually overwrote the start with a path token (539 cases). Tied paired usually overwrote the goal with a wall (1,290). These controls make the large split-versus-tied gains hard to interpret.
* **Role-dependent ranking.** When only one role supplied the reference, the reader picked it in 250/297 A-only cases versus 76/345 B-only cases under split paired. Median energies were 310 for A and 355 for B. Under split mean, B had lower energy (347 versus 431) and the preference reversed to 250/304 B-only versus 18/281 A-only. The [reader](../answer_archive/budget.py) uses energy in its features, score and duplicate handling. This association suggests a calibration problem but cannot establish its cause.

**Reader headroom.** In 494 of the 6,000 mixed paired decisions, the reader missed an available reference. It returned another valid shortest route in 337 of those cases and failed strict in 157. Across all decisions, 173 missed an available strict solution, including 16 without an exact candidate. The gap of 8.23 points in exact accuracy includes many correct routes. Strict headroom was 2.88 points.

### Does the role advantage recur with new noise?

For each maze, draw and block of four starts, we compared A with B using identical noise. When just one role found the reference, we looked at the four groups of starts from the other two draws. We gave **both** roles those starts. The [cross-draw analysis](c8_repeat.py) uses the [stored slot grades](evidence/c8_repeat.json) and never calls the reader. These paired starts differ from the A-only and B-only halves in an actual mixed deployment, which occupy different noise slots.

| Initial success on the same starts | Distinct mazes | A on fresh starts | B on fresh starts |
| --- | ---: | ---: | ---: |
| A only | 106 | 1,043 / 1,196 (87.2%) | 362 / 1,196 (30.3%) |
| B only | 113 | 356 / 1,388 (25.6%) | 1,231 / 1,388 (88.7%) |

Repeated observations share layouts and some mazes contribute to both rows. To estimate the mixing effect, take the difference between A and B success indicators for each four-start group. For two groups, half the product of those differences equals the coverage of the two mixed orders averaged together minus the average coverage of the two homogeneous orders. We recombined groups only across different draws and averaged all 12 pairings per maze. With 50,000 whole-maze bootstrap samples, the paired model gained **3.24 points** [2.60, 3.92] in exact availability and **2.08** [1.58, 2.63] in strict availability against this average. The ordinary model gained **2.73** [2.15, 3.35] and **1.70** [1.23, 2.20], respectively. These exploratory estimates address repeatability over noise on these fits. The primary comparison above uses each single role separately.

[C9](C9_LOCK.md) keeps the weight split, restores independent rows and ordinary training, and repeats across three seeds. It tests generation first and separately replays energy adjustments on identical candidates. C8 used one training seed on a repeatedly examined test set. Its intervals describe these fits and cannot establish generalization or learned cooperation.
