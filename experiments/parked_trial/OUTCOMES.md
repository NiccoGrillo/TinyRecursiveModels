# Which proposals help the solver?

[Earlier trial](README.md) · [Reader test](../consequence_reader/README.md) · [Clue audit](evidence/coverage_audit.json) · [Late choices](evidence/late_choices.json)

## A digit prediction and a useful intervention are two different targets

An appealing design is to have two proposal heads predict five temporary digits each and reward whichever got more right. An adversarial review found counterexamples on both sides. The following is a retrospective check of the public, fixed records. No new fits or tuning. Puzzles recur across fits. The two studies use disjoint training-file samples. Indices start at zero.

**Puzzle 816, first sample.** All three revised readers had one fully correct proposal. Both copies failed and the final grid was wrong. The simpler reader gave each copy two wrong digits. Copy B released a fully correct grid and it remained selected. Run 1 also has a reversal in the other direction on puzzle 10,442. These are first occurrences under the rule in the [audit](coverage_audit.py). A proposal changes a recursive state. Removing its temporary clues leaves the network free to change those digits and every other blank.

Consider the 11,206 puzzles where the second trial was funded, both first copies missed, and the archive was wrong when the second trial began. Each row uses those same puzzles.

| Reader | At least one fully correct set of clues | At least one correct grid after release | Both events | Complete clues but no solve | Solve without complete clues |
|---|---:|---:|---:|---:|---:|
| Original | 2,440 | 2,030 | 1,196 | 1,244 | 834 |
| Revised 101 | 3,092 | 2,290 | 1,534 | 1,558 | 756 |
| Revised 151 | 3,136 | 2,284 | 1,563 | 1,573 | 721 |
| Revised 211 | 3,119 | 2,289 | 1,549 | 1,570 | 740 |

Correct clues do predict success. In the first fit a pair with a complete set solved 49.6% of the time versus 9.3% without one. They do not measure the effect we want to optimize. These are pair-level co-occurrences. Different copies may realize the two events. Nothing here establishes a causal advantage for deliberately proposing incorrect digits.

**Puzzle 600, second sample.** The two inputs repeated the early proposals. On the old state both failed again. On the current state the first succeeded, and the grid stayed correct, in all three fits. Among late recipients with an incorrect archive and both inputs repeated, the current state supplied a correct release on 19/196, 20/235 and 19/204. Returning to the earlier state supplied none. A blanket penalty on repeats would forbid some useful actions.

## How much choice is there?

On each fit the same recipients reached work 62 with identical histories in three arms. Each buys two copies costing four steps in total. The choices use the unchanged plan on the current state, the unchanged plan on the earlier state, or an ordinary one-cell pair. For each puzzle the archive after selection at work 66 is recorded. The [calculation](late_choices.py) makes two distinct checks.

| Fit | Recipients | Correct before | Current | Earlier | Ordinary | Any of three | Extra over current | Extra still missed by current at exit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 4,234 | 81 | 524 | 480 | 278 | 877 | 353 | 227 |
| 151 | 4,178 | 77 | 503 | 455 | 275 | 848 | 345 | 229 |
| 211 | 4,226 | 74 | 519 | 476 | 282 | 873 | 354 | 236 |

* With an answer key we could pick the best action per puzzle. This would add about 0.43 points across all 81,920 puzzles **at that instant**. Some of these puzzles were solved later anyway. Different retirements change who gets subsequent work. The last column also cannot predict the final change. The answer key is only a way to measure opportunity.
* Without a key, a simple alternative is to always try a fixed combination of two of the six recorded copies. On rows with a wrong archive the current pair produced 443, 426 and 446 immediate solves. It led all 15 combinations in each fit. These counts measure either release being right, before any choice by confidence. Cross-state combinations would require additional storage. This descriptive comparison does not imply a statistically established lead over the closest combination.

## Design decision

Train a proposal policy on **what the solver returns**. Start from full-input TRM. Let a shared scorer read its token probabilities, how they changed and several candidate plans for the next pair of temporary inputs. Learn an early choice and an option for a later live retry. Keep repeated inputs legal. Each plan contains four shared guesses and two possible values at the fifth position. No Sudoku rules enter selection.

For training puzzles only, run candidate plans on copies. Save confidence and correctness after removal, and the ordinary trajectory between opportunities. The branch never writes to the original state. For a fixed number of ordinary steps this permits reusing each early and late result across possible pairings. For example, four plans at each time need eight paired executions to describe 16 possible combinations. This argument assumes deterministic execution with the same intermediate states. It does **not** make the schedule independent. The allocator in [policy.py](policy.py) has a common budget across puzzles and retirement depends on the best confidence seen. Recompute the actual allocation and archive updates with observed scores only, including tie order, before computing training rewards from labels. Compare cached and direct outcomes, costs and ordering exactly. Unfunded late choices receive no reward for an attempt that did not run.

Compare against the current live retry, two independent proposers, a joint scorer with the same input but additive early and late scores, a clue-only loss and an oracle-coverage training objective. Match data, action sets, number of solver calls and training opportunities. A stronger sequential alternative can choose again at the funded late slot using actual intervening evidence. Require it to beat a plan committed at the earlier slot before crediting adaptation. The decisive outcome is the single returned solution at the original work budget on new puzzles, with measured wall time. Report coverage before selection separately. This design is untrained.

## Relationship to prior work

[Input-Conditioned Search, §3.1 and Appendix D.5](https://arxiv.org/html/2610.18547v2#A4.SS5) already studies changing the input and later restoring it at a warm state. [Multiple Choice Learning, §3.1](https://proceedings.neurips.cc/paper/2012/file/cfbce4c1d7c425baf21d6b6f2babe6be-Paper.pdf#page=3) optimizes the best member's structured loss. [Poppy, Theorem 1](https://arxiv.org/pdf/2210.03475#page=5) trains agents for marginal contribution to the best reward. [Planned Test-Time Scaling](https://arxiv.org/abs/2609.27374) learns coordinated plans using truncated frozen-executor rollouts. [Cast a Wider Net, §3](https://arxiv.org/html/2605.27000v1#S3.SS1) also trains joint strategies with a set-level outcome. Treat those ideas as strong rivals. Here a temporary intervention can fail to be funded, can generate a solution the model fails to select, or can displace an existing solution. The deployed output and cost of this sequence determine whether the approach is useful. Joint planning alone does not demonstrate communication.

The Maze alternative proposed by a second critic keeps four full trajectories untouched and lets a fifth learn from their early changes. It avoids giving up depth for exchange. Its major risk is that later independent steps erase the early influence. Training a shared solver during the period when natural mistakes are frequent costs more, and the earlier reader had little exposure to natural training mistakes. The Sudoku work has measured opportunity on the actual task and is the first choice.

An adversarial reviewer proposed an important fixed rival. First run the live retry. At the next funded slot try the same plan from the stored state, replacing the usual trial. This preserves the step ceiling and could exploit different opportunities without a per-puzzle chooser. Compare against the ordinary action, repeating on the current state, and replaying the earlier ordinary action from its actual state. The [separate decision](../dual_retry/LOCK.md) governs that comparison.

## Reproduce the two retrospective checks

```bash
python3 -B -Werror -m experiments.parked_trial.coverage_audit
python3 -B -Werror -m experiments.parked_trial.late_choices
```

Both read only published outcomes, verify their source hashes and compare against the two saved JSON files. No solved board, model or GPU is required.
