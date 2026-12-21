# What can one failed attempt repair?

**The private editor recovered 289 of 806 failed searches.** The eight original starts produced no valid route in those 806 cases. Keeping the originals and asking the first four starts to revise their own answers increased strict success from 97.540% to 98.422%. The extra work cost 0.54 ms per maze in synchronized batches. The improvement over ordinary search is an [exploratory comparison](PRIVATE.md).

Our [primary prediction](EVALUATION.md) failed. Supplying another attempt's history **reduced** accuracy by 0.153 percentage points [−0.208, −0.101] against private editing. It won 15 times and lost 65. Both solver fits declined, by 0.110 and 0.195 points. We reject the claim that access to this peer improves the editor at this budget. The conditional tests against wider search therefore cannot pass.

## What runs at inference

Run eight independent EBR starts for 42 descents. Keep those eight whole answers. For the first four starts, keep the six-symbol probability vectors at each square at steps 18, 30 and 42. Each of four independent workers proposes one new grid. In the private model the same history occupies both input slots. In the paired model a random cycle supplies another start in the second slot.

A [137,768-parameter network](revision.py) updates a 96-dimensional vector per cell through four rounds with shared weights, local convolutions and global attention. It predicts three possibilities at each square. Keep its final symbol, use a proposed alternative, or draw from the remaining symbols. With a disagreeing peer, the alternative is the peer's symbol. Otherwise use the strongest competing symbol in the anchor's own history. Workers feed soft predictions back into the next round and emit only the final grid. A separately trained, frozen reader with no energy input selects one of the twelve whole grids. The untouched originals always remain eligible.

Training uses verified solver answers and the reference as targets. For each anchor the closest valid answer in this training pool supplies a complete correction, which can be the anchor itself. Both networks get the same [training budget and draw schedule](LOCK.md), 8,000 updates with eight layouts per update. The input maze is always visible. No path checker or answer key supplies an inference feature.

## Fresh test

We evaluated the two continued solver fits on the same [16,384 generated mazes](evidence/fresh.json). Each used its own seed-matched reader and its own revision weights. A panel is one maze with one solver fit. Each row covers 32,768 panels. Strict permits any shortest route while preserving other cells. Exact requires the supplied route. “New” counts failed original panels where at least one valid answer is added to the final set. A correct option may still be overlooked.

| Deployment | Strict | Exact | New | Valid option overlooked | ms per maze |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 starts | 97.540% | 93.073% | 0 | 0 | 43.19 |
| 9 starts | 97.684% | 93.112% | 47 | 0 | 48.59 |
| 10 starts | 97.800% | 93.127% | 85 | 0 | 53.80 |
| 11 starts | 97.876% | 93.164% | 110 | 0 | 59.15 |
| 12 starts | 97.937% | 93.173% | 130 | 0 | 64.58 |
| 8 plus one-site edits from one history | 94.519% | 89.877% | 121 | 1,111 | 43.82 |
| 8 plus one-site edits from a pair | 97.696% | 93.124% | 52 | 1 | 43.87 |
| 8 plus one-site edits from all four | 97.769% | 93.176% | 76 | 1 | 43.82 |
| 8 plus paired revisions | 98.270% | 93.433% | 239 | 0 | 43.81 |
| **8 plus private revisions** | **98.422%** | **93.454%** | **289** | **0** | **43.74** |

Against eight ordinary starts, private editing improved strict success by **0.882 points [0.769, 0.998]**, gaining 152 answers on solver 17 and 137 on solver 53. It lost no strict success. The 289 recoveries occurred on 246 different layouts. The 806 original failures occurred on 599 layouts. Matching the reference improved by 0.381 points [0.290, 0.476], with 173 wins and 48 losses. A valid alternative can cost an exact match.

Four more ordinary starts give the same number of answers to rank. Private editing won 215 and lost 56 against this alternative, **+0.485 points [0.378, 0.595]**. It used 336 solver descents plus four rounds of editing versus 504 solver descents for twelve starts. These comparisons were specified in response to development results. They are descriptive and have no multiplicity correction.

## What changed in recovered answers?

* Of 289 private rescues, 204 returned grids changed at least two cells relative to their anchor. In 198, the answer used a symbol absent from all four editors' original grids at its position. These sets can overlap. They describe the actual correction. Another valid route might require fewer changes.
* The three [one-site searches](rivals.py) score up to sixteen edits per anchor, retaining one each. On the 806 failures, private revision and at least one of the three retained sets both had a valid route on 123 panels. Private alone did on 166, one-site alone on eight. Neither did on 509. We cannot exclude valid routes among discarded edits.
* The reader overlooked no strict solution on the original or learned-revision pools. In the private pool, 28,280 panels contained only valid choices. The reader got all 3,971 genuinely mixed panels right. It still overlooked 541 available exact matches. On maze 136 for solver 17, the reader chose a different valid route in slot 9 over an exact match in slot 2. Indices start at zero.
* With one-site proposals from a single history, the reader missed 1,111 valid options. Of those, 1,106 returned answers satisfied the original shortest-path check while violating strict preservation. This rival is particularly liable to change a supplied symbol. Its large deficit cannot be interpreted as a pure advantage in reasoning.
* Replaying the paired network with the anchor duplicated yielded 98.291%, against 98.270% with its ordinary peer. Breaking correspondence across earlier peer readings gave 98.254%. Spatially displacing the peer reduced success to 97.559%. A damaged input can hurt even when a genuine peer adds no benefit over training without one. The paired system still solved 15 cases missed by the private system. That is insufficient to establish a useful exchange of information.

## When did self-correction work?

On the [retrospective breakdown](DIVERSITY.md), the private editor rescued 261 of 455 failures where all four editable guesses differed. When all eight final grids were identical and wrong it rescued none of 178. Four more ordinary attempts recovered four in that group. Difficulty and the solver's confidence could explain this difference. Each private worker sees only its own attempt. Agreement is useful to study as a marker of failure even when sharing is unhelpful.

## Rechecking the reader

Both independent audits reproduced the saved reports. Checking the pre-scoring choices against the stored maximum and counting mixed panels directly requires only the [deidentified records](evidence/eval/jobs). This check accepts the stored grading flags. The original prediction grids remain on Isambard.

```python
from pathlib import Path
import numpy as np
from experiments.answer_revision.report import INDEX
for run in sorted(Path("experiments/answer_revision/evidence/eval/jobs").iterdir()):
    with np.load(run/"groups.npz") as g, np.load(run/"decisions.npz") as d:
        for name, lanes in (("width8",8), ("private",12), ("site_private",12)):
            j = INDEX[name]
            scores = d["scores"][:,j,:lanes]
            hits = g["strict"][:,j,:lanes]
            choose = d["choice"][:,j]
            rows = np.arange(len(choose))
            assert (scores.argmax(1) == choose).all()
            missed = hits.any(1) & ~hits[rows,choose]
            mixed = hits.any(1) & ~hits.all(1)
            exact = g["exact"][:,j,:lanes]
            print(run.name, name, hits.all(1).sum(), mixed.sum(), missed.sum(),
                  (missed & g["shortest"][rows,j,choose]).sum(),
                  (exact.any(1) & ~exact[rows,choose]).sum())
```

## Reliability and cost

Each interval uses 20,000 paired resamples of the 16,384 layouts, with both fits together, seed 27611. The intervals condition on these models and draws. Training targets include verified examples from both solver fits. We do not infer robustness across independent training runs or performance on an official benchmark.

The [evaluation amendment](EVALUATION.md) preserves exactly the original eight grids and histories. For the main width comparisons, append the requisite number from a batch of four extra starts. For time, use the faster complete simultaneous implementation per width per solver. Running twelve starts simultaneously with the matched random draws changed 128 candidate grids. It changed strict success in opposite directions once each. The private gain remained 0.485 points in that comparison.

Time is a throughput measure on a GH200, averaged across two fits and twelve synchronized development batches of sixteen per fit, including scoring and selection. Extra peak allocation above the resident models was 2.84 GB for eight, 2.85 GB for revision and 4.26 GB for twelve. The two private fits cost 466 GPU seconds. Across both arms, training and preflights used 1,028 seconds and evaluation used 10,250 seconds. Earlier reader, solver and training-cache costs are separate. See the [campaign ledger](../replication/evidence/budget.json).

The [primary report](evidence/report.json), [secondary breakdown](evidence/private_comparison.json) and [training audit](evidence/training.json) retain the data behind these numbers. Regenerate from the project root using `python -m experiments.answer_revision.report --out /tmp/primary.json` and `python -m experiments.answer_revision.private_comparison --out /tmp/private.json`. The [longer fits](../revision_budget/PLAN.md) test a separate prediction on a new sample. They cannot change this primary decision.
