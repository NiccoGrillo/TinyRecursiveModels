# When should one solver try a different answer?

[Held-out result](OUTCOMES.md) · [Decision and protocol](LOCK.md) · [Data audit](evidence/validation.json) · [Reproduction](REPRODUCE.md) · [Current status](../../docs/parallel_hypotheses/STATUS.md)

Give two attempts at a maze the same complete input and independent initial states. A continues normally. B gets one chance every 42 steps to change its current hypothesis. The model must learn where to change it, what to put there and whether to try the change at all. The most useful B solves a maze on which A gets stuck. A wrong B can also steal the final decision from a right A. Train on both consequences.

## Why make this change?

The [earlier shared memory](../prefix_memory/README.md) sent messages every six steps. Before its held-out scores were available, two observations suggested a problem with the training signal.

* On the fixed 256 development layouts across two seeds, shared memory returned 472 reference answers in 512 decisions. Private memory and ordinary descent each returned 481. The corresponding counts with at least one correct candidate were 479, 487 and 487. Eight of the nine missing decisions correspond to the **net** difference in availability.
* Pool the last 3,000 training updates at width eight, over both fits and all episode ages. Shared memory had 65,341 correct lanes in 72,096 and ordinary descent had 65,347. Those hits covered 8,366 and 8,498 of 9,012 layout-segments respectively. A segment is an observation of learning, often on a layout already counted. The evidence suggested correlated mistakes. Changes in the first attempt's quality or a difference in which mazes are easy could also give this pattern. These are reference matches. Equally short routes can differ from the reference.

An independent design review favored protected attempts and a reason to specialize. The main objection was that access to another attempt may be superfluous. Detecting one's own instability, getting better labels or simply adding attention could suffice. We therefore **freeze the same ordinary solver and its scorer** in each matched pair and give a trained temporal control the full training treatment. A separate comparison to ordinary descent measures the package, including training on additional layouts with additional feedback. The [locked decision](LOCK.md) predates the preceding model's held-out scores. The new evaluation uses another 16,384 layouts.

## Inference, from one pair to sixteen

1. **Observe.** Each [segment](branches.py) has 42 noisy energy descents. At steps 18, 24 and 30, save the solver states and six symbol probabilities. B sees the input, its current state and recent change, a fixed random role of length 16 and its own last decision record. That record holds its previous probabilities, proposal, subsequent probability change and applied strength, for 19 values per position. No answers, validity flags, future noise or rejected outcomes are available.
2. **Compare.** In the peer model, B sees A's state at 30, current probabilities, change since 24 and the average and variance over a fixed group of ordinary attempts. In the temporal model these channels instead use B's own state at 18, probabilities at 24, change from 18 to 24 and moments across B's three snapshots. There is no information flow from A to B in this control. Each variant sends the resulting features through the same [two 128-wide, four-head attention blocks](proposal.py), with rotary positions across the grid. A single B can coordinate changes at distant sites.
3. **Propose.** For each token, output a distribution q over symbols and a strength g between zero and one. A learned pooling layer combines the whole grid and likely trouble spots into one decision logit. Use the edit if this logit is nonnegative. Decide before any of the next twelve noise draws.
4. **Act.** Hold q and g fixed for three writes just before descents 31–33. Each write pulls the current state toward the suggested symbols in directions visible to the frozen decoder. Allow nine unforced steps after the last write. Carry the chosen state and its record to the next segment. A always continues unchanged.
5. **Choose.** Repeat four segments. Return the complete grid with the lowest ordinary energy. Break ties in the order A0, B0, A1, B1, … . No grader runs in the deployed solver. At eight paths this spends 1,344 native descents and four controller passes on each of four challengers. The implementation also reads the endpoints of each segment. Count those costs in timings.

For R pairs with R a power of two, number B's from zero. For B with index j, the group is the first s A's, where s is the smallest power of two at least j+1. Width eight thus gives group sizes 1, 2, 4, 4. Each group summary is computed once. The total number of donor rows reduced is 1+2+4+…+R = 2R−1. For fixed token count the work grows linearly with width. Spatial attention within each B still has quadratic work in token count.

With fixed arithmetic and random streams, adding pairs preserves the first pairs by induction over segments. Earlier B's can read only the same A's, and no B can change any other trajectory. This guarantees preservation of an existing candidate in the nested read. A new wrong answer can have even lower energy. Separately batched runs can also change the random streams or rounding.

### How a proposed symbol changes the state

Let r be the current 256-vector scaled to unit root mean square. Let W be the six-row decoder matrix, l = Wr, m the mean of l and d the norm of l−m floored at 0.001. The target scores are m + d(q−1/6)/√(1−1/6). For a one-hot q this retains the centered score norm before interpolation when the floor is inactive. The minimum-length change achieving the target scores is W⁺(target−l), where W⁺ is the Moore–Penrose inverse. The audit checks full row rank. Multiply that change by g, add to r and restore the original state norm before casting. This is a direction in decoder space. The decoder uses StableMax, so q does not specify the final probabilities. Subsequent dynamics can undo the entire proposal.

## A training example with observable consequences

Suppose A is wrong at energy 3. B would also fail at 4. With an edit B succeeds at 2. Selecting by energy now returns a valid answer. For one pair, utility rises from 0 to 1 + 0.25 + 0.125 = 1.375. In another case A is right at 3 and B switches from a wrong 4 to a wrong 2. The set still contains a solution, yet selection fails. Utility drops by 1. These examples illustrate the loss. They are not experimental results.

During training only, execute both B tails from the same state at step 30 with the same twelve noise tensors. Grade only completed grids. The [terminal check](feedback.py) supplies one bit per grid using cell preservation and the pinned shortest-path scorer. This is extra task-specific supervision. No transition rule, distance, route generator or verifier is present in the controller. Both training arms see the same kind of feedback. This study cannot establish the same performance under reference-only supervision.

For each choice of edits use selected success + 0.25 × any success + 0.125 × fraction of B's that succeeded. With four B's there are 16 choices, all recoverable from the four A's and eight B outcomes without additional solves. For Bᵢ compute the expected change from switching just its action while averaging over the independent sigmoid probabilities of the other decisions. The [loss](objective.py) trains the sign, weighted by the magnitude of the change. This is exact for the current segment and the chosen utility with other probabilities held fixed. The deployed decisions use thresholds. Later states can diverge, so the credit does not establish a causal effect on the last answer.

We train the proposal even when the gate declines it. Preserve an already successful unedited B as its own target. Otherwise select the closest valid complete answer by Hamming distance among the reference and successful A's. Train changes where both the initial guess and the unedited endpoint disagree with this target. The edited endpoint can keep its own successful route. The endpoint loss weights layouts missed by all A's twelvefold before within-batch normalization, with 75% smooth minimum and 25% mean over B's whole-grid losses. See [the full schedule and weights](LOCK.md).

## What the rivals can explain

| Rival account | Distinguishing observation |
|---|---|
| The useful signal is how B changed on its own. | Peer needs to beat the separately trained temporal model in both seeds with a positive lower paired bound. |
| More feedback or stronger computation explains the gain. | Compare both controllers with never editing and ordinary independent starts. Charge the real time of all reads and scoring. |
| B is copying A or damaging a better ordinary attempt. | Count new valid grids when every unedited attempt misses, alongside losses of available and selected solutions. |
| Present agreement suffices. | Rotate only A's earlier predictions among donors on the same input. A drop can reflect incompatible histories. Equal performance weakens the temporal interpretation. |
| A simple fixed intervention would work. | Force every proposal and compare selection gains, losses and width curves. |

### Closest precedents

* [Energy-Based Reasoners, §3.2 and Appendix E](https://arxiv.org/html/2611.08977v1#S3.SS2) study training trajectories against alternative solutions. We retain the [released solver and decoder](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/models/energy.py#L522-L545). The alternative targets here include verified outputs encountered during training.
* [Poppy, Theorem 1](https://arxiv.org/pdf/2210.03475#page=5) trains agents for their contribution to the best result. Here an added candidate can lower the success of the actual selector. Its contribution depends on the energy ordering.
* [COMA, §4](https://arxiv.org/pdf/1705.08926#page=4) uses a centralized critic to vary one agent's decision. Here paired rollouts supply both outcomes directly for one short segment. There is no learned critic or assumption of exact long-horizon credit.
* [DivSkill-SQL, §3.2](https://arxiv.org/html/2605.21792v1#S3.SS2) optimizes further skills on unresolved cases. Here the remaining errors are identified during the current segment and used to weight a shared neural proposal. [Dynamic-Width Looped Transformers, §3.2](https://arxiv.org/html/2612.14915v1#S3.SS2) also exchange information across parallel states. We protect ordinary trajectories and learn a selective action conditioned on their live predictions.

The proposed contribution is to train the decision to change a continuing trajectory on its observed effect on a complete, energy-selected answer. The held-out comparison found no reliable advantage for peer information at this budget.

## Development and test separation

[Scoring plan](SCORING.md) · [Integrity checks](checks.py) · [Paired contrasts](comparison.py) · [Development replay](evidence/development.json) · [Training and evaluation commands](REPRODUCE.md)

The 10,000-update development replay found no accepted edits among 16,384 decisions. By update 15,000, three models accepted over 75% of their final-segment proposals on the regular development draw. Each selected 250 correct grids from 256. The separate [archive study](../answer_archive/README.md) asks what can be recovered from earlier complete answers of the ordinary solver on the same layouts. Its decision cannot replace the primary peer versus temporal comparison.

The [verified training record](evidence/training.json) covers all 20,000 updates. Across 480,000 decisions per fit, forcing each available edit in its own local continuation would have fixed between 2,660 and 3,082 individual outcomes and spoiled between 9,038 and 11,034. This uses the controller's actual starting state at each segment. It is not a full forced-policy trajectory. Actual selected rescues and displacements relative to the untreated continuation were 37/46 and 109/89 for peer, 35/75 and 78/83 for temporal. These are online training events. Treat multiple segments on a maze as correlated.
