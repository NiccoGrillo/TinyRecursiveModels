# A revision model that preserves independent attempts

**Prediction.** On layouts where all eight ordinary attempts fail, a model that can retain, borrow and propose symbols should produce more complete solutions than a matched private editor. Most gains from borrowing should involve small edits. Simple one-site search may explain them. An overall win also requires the reader to return more correct answers on the full distribution.

## What to build

1. Run all eight ordinary attempts in parallel. Keep every intact answer. Record the first four proposals' distributions at steps 18, 30 and 42. A random cycle assigns each of four revision workers its own proposal A and one peer B.
2. Keep A and B visible while a short, shared recurrent network updates a draft. At each position it can retain A, copy B when they differ, or propose a new token. When A and B agree the pointer can use A's strongest historical alternative. This keeps the pointer active in the one-source control. Four rounds combine local context with attention across the board. Feed the soft draft and its changes into the next round.
3. Rank eight originals and four final revisions with the [existing energy-free reader](../reader_challenge/OUTCOMES.md). Its earlier results were on ordinary proposals. Revised proposals could reveal unfamiliar errors. Measure both newly available solutions and bad revisions displacing correct originals.

The [historical diagnostic](OUTCOMES.md) found 120 pair-supported misses beyond ordinary width. There were also 271 unresolved cases needing one to four symbols beyond all four sources. These groups justify a copy mechanism and a free symbol head. The 237 identical wrong panels, with a median distance of 44 changes, argue for keeping fresh attempts. None of these subgroup labels enters inference.

## How to teach the model

For each anchor use one whole target from the reference and the verified positive outcomes on the **training** rows of both cached solver fits. Minimize Hamming distance to that anchor, independently of peer assignment. A correct anchor keeps its own grid. The same anchor has exactly the same target under paired and private training. This pool can miss alternative valid answers. Its verification labels and the reader's earlier training are part of the supervision cost.

Train every round on the whole target and the relative ranking of required and unnecessary changes. The model receives a learning signal even when every tested answer fails. Give real all-failed panels substantial sampling weight alongside mixed and ordinary panels. The [training plan](../answer_revision/LOCK.md) uses no shortest-route construction, optimal recombination teacher or test examples. No game-specific rule chooses a site or scores a proposal in deployment.

## What would change the conclusion?

| Rival explanation | Test that could support it |
|---|---|
| Recognizing an isolated defect suffices | A separately trained private editor sees its own observations twice. If it matches paired recovery, the evidence supports revision alone. |
| Trying a few substitutions suffices | Apply the same reader to one-site changes from a peer, all other proposals or the anchor's own history. Match candidate budgets across these searches and measure their actual time. |
| The peer provides a static token menu | Preserve its final grid and final probabilities while breaking its earlier history. A negligible effect leaves temporal reuse unestablished. |
| Additional computation explains the gain | Measure the entire system against additional simultaneous ordinary starts at comparable time. Include ranking, memory, proposal generation and serial depth. |
| Ranking changes explain a gain | Check new strict successes where all eight originals failed, before selection. A selection-only gain cannot establish useful generation. |

Use the final fixed checkpoints and a newly locked, disjoint sample for confirmation. Report both seed effects, signed gains and harms, and whole-layout intervals. A successful answer assembled from A and B alone establishes compatibility with copying. Establishing causal use of the peer also requires the matched control and interventions in the [protocol](../answer_revision/LOCK.md). The broader question of combining independent deductions remains open.
