# Trying the same proposal four steps later

[Notebook, page 6](../../docs/parallel_hypotheses/notebook.pdf) · [Decision before evaluation](LOCK.md) · [Execution and verification](REPRODUCE.md) · [Full results](evidence/report.json) · [Live repeat analysis](evidence/repeats.json)

**The strongest policy tried the same clues again on the current state.** On a new internal set of 81,920 Sudoku-Extreme puzzles, returning to a saved state beat a new ordinary trial. But repeating the same temporary inputs on the live state did even better. A fixed schedule suffices for this improvement. No newly trained branch communication or learned decision to retry was involved.

![Accuracy, matrix work, wall time and storage for the two-retry experiment](comparison.svg)

## A critic's alternative to learning which action to try

The [earlier audit](../parked_trial/OUTCOMES.md) established that different late actions could solve different puzzles. A critic pointed out that many puzzles missing a solution were funded for a second late trial anyway. The solver could try two actions without raising the work ceiling. The risk is that this replaces a useful ordinary trial and changes the compute left for other puzzles.

1. Give the frozen TRM the whole puzzle. When it needs help, try temporary clues on copies. One step with the clues, one with the original input. Only the released grid can be saved. All steps count against the budget. The main state advances only on the unmodified puzzle.
2. At depth 6 try the first pair, skipping the second copy if the best answer already reaches 98% confidence. At depth 10 an existing trained network revises a five-clue proposal using earlier responses. Apply the revised inputs. Keep the two original unrevised inputs in reserve.
3. At 62 units of work, the original is at step 34. Use those two inputs on copies of the live state, spending four units. Advance the original four more steps if funded. Only now do policies diverge. At work 70–74 try either a new ordinary one-cell pair at 38, the same reserved inputs at the saved state from 10, an ordinary pair delayed from 34 with that state, or the same inputs again at 38.
4. Resume the same schedule. At each purchase update the best grid by the mean leading probability on original blanks. Stop at 98%, the individual ceiling of 126 steps or when the pool cannot fund another action. No solution labels enter this process.

Each group of 64 puzzles shares 1,024 steps. Original groups are contiguous. The balanced schedule sorts active puzzles by confidence after step 6 and distributes them back and forth across 16 groups in a wave. Each group retains the same ceiling. This can spend previously unused steps. See [policy.py](policy.py) and the [permutation](../parked_trial/balance.py). For the best observed variant call `solve(model, x, nets, readers, ("repeat-101",), wave, balanced=True)` inside inference mode with the same loaded networks and 1,024-row input format as [evaluate.py](evaluate.py). The feature and solver calls charge every row, including padding. Read the selected grids from the first policy row. Use `balanced=False` for the slightly faster strategy.

## What was confirmed

Three correction seeds, 101 / 151 / 211, acted on identical puzzles. The main TRM and the earlier proposer are fixed. Intervals use 20,000 paired resamples of the 80 complete 1,024-puzzle waves, averaging the three fits per puzzle. This preserves shared funding. The outcomes describe this particular set of fits. A new independent training run could behave differently.

| Work 70–74 in original pools | Correct grids by fit | Mean exact | Saved minus row, points [95% interval] |
|---|---:|---:|---:|
| Ordinary, live 38 | 78,735 / 78,758 / 78,734 | 96.121% | +0.054 [0.014, 0.093] |
| Stored clues, saved 10 | 78,785 / 78,795 / 78,779 | 96.175% | Reference |
| Ordinary, delayed 34 | 78,720 / 78,739 / 78,723 | 96.103% | +0.072 [0.033, 0.111] |
| Stored clues, live 38 | 78,823 / 78,828 / 78,824 | 96.222% | −0.047 [−0.084, −0.011] |

**The primary comparison passed.** Restoring the step-10 state beat the ordinary live trial, gaining 137 / 134 / 139 and losing 87 / 97 / 94. This is 44 additional correct grids per fit on average. It also beat delaying an ordinary pair and improved on the balanced ordinary policy. **The stronger claim failed.** The current state beat the restored state with the same temporary inputs, 133 / 128 / 137 wins versus 95 / 95 / 92 losses. The saved version stores up to 33.0 MiB of extra carry tensors per wave. There is no reason to favor it here.

## The stronger rival and the cost of balancing

These direct contrasts with repeat as the proposed policy were analyzed **after** the locked comparisons. They are descriptive and share the same data. The live repeat gained +0.101 points [0.063, 0.140] over the ordinary trial, with 180 / 171 / 182 gains and 92 / 101 / 92 losses. In balanced pools it scored 96.395% versus 96.273% for the balanced ordinary trial, +0.122 points [0.084, 0.161]. Combining the two changes relative to ordinary original pools yielded +0.274 points [0.211, 0.341]. The corresponding net gains were 234 / 210 / 229, an average of about 224 extra puzzles. This comparison combines two effects.

| Seed 101, timed independently | Active steps | Padded steps | GMACs per puzzle | Seconds per 1,024 |
|---|---:|---:|---:|---:|
| Ordinary | 1,113,002 | 1,341,184 | 209.95 | 5.604 |
| Live repeat | 1,110,130 | 1,339,392 | 209.67 | 5.596 |
| Balanced ordinary | 1,133,222 | 1,354,112 | 211.98 | 5.658 |
| Balanced live repeat | 1,129,978 | 1,352,192 | 211.68 | 5.649 |

Balancing plus repeat used 1.53% more active steps and 0.82% more padded steps than ordinary original pools. The additional 45 ms per wave [29, 62] includes dispatches, proposal computation, ranking, padding and returning the answer grids on a GH200. The independent single-policy runs matched the shared computations. The five jobs cost 5,529 GPU-seconds, longest 1,136 seconds. No new fits. The original weights and attached networks were trained previously.

## What a future policy could learn

Only 3,633 / 3,626 / 3,609 original-pool puzzles received the work-74 action. Every final change between live repeat and ordinary came from those recipients. On wrong archives the two actions produced a correct release on 234 / 227 / 236 and 178 / 183 / 182 respectively. The overlap was only 11 / 11 / 12. All 697 newly selected correct repeat answers stayed correct at exit across the three fits. Of 533 final wins and 285 losses, 507 wins and 270 losses had the same sign already at release and immediately after archive selection. Later allocation still depends on which other puzzles retired.

**Puzzles 3 and 632.** Both copies failed in the first late trial. On puzzle 3, after just four more original steps, the same temporary input let copy A solve and retire at 74. Ordinary, delayed and saved trials failed by 126. On 632 only the ordinary pair solved, again in copy A. These are the first opposite reversals in [the archived replay](diagnostics.py) for fit 101, with zero-based row indices. Both held across all three fits.

The parent never reads what happened in the trial at 66. Its state changed by ordinary revision. Branch outcomes affect the stored answer and whether a further purchase occurs. These facts explain why the result alone cannot show reasoning from observed consequences. The next serious comparison should train a policy on the **selected outcome** of different temporary inputs and times, keep repetition legal, and require it to beat the fixed live repeat and separately trained proposals at comparable cost. A policy seeing the consequences should also beat one deciding its plan earlier. A new claim would need fresh data.

All 81,920 puzzles were previously unused by these project studies. We excluded 892,928 prior sample IDs and known digit-canonical duplicates. All 1,024 reserved IDs were excluded, including the 896 protected puzzles. Unknown pretraining overlap and other symmetries remain possible. These internal training-file measurements establish no official score.
