# Which answers should survive continued reasoning?

[Reader results and timing](OUTCOMES.md) · [Ordinary archive criterion](LOCK.md) · [Reader design](READERS.md) · [Reader controls and matched budgets](DIAGNOSTICS.md) · [Discovery comparison](evidence/discovery.json) · [Failure counts](../prefix_memory/evidence/misses.json) · [Study status](../../docs/parallel_hypotheses/STATUS.md)

### Confirmed on new layouts

Keeping earlier answers **improved strict accuracy from 96.597% to 96.780%** on the reserved 16,384 layouts. The paired change was +0.183 percentage points [+0.092,+0.272], positive in both fits. Seed 17 gained 81 and lost 32, seed 53 gained 63 and lost 52. Reference exact rose from 93.225% to 93.347%. Shortest agreed with strict. Both methods used eight ordinary attempts of 168 descents. The collector's paired development timings were about 176.3 and 177.1 ms per maze, batch 16 on one GH200. The larger bank requires more reads.

Of the 144 gains, 54 needed an earlier solution. Ninety had a correct terminal candidate as well. The share of cases with an available solution rose from 97.919% to 98.523%. After selecting by archive energy, 571 decisions missed a present solution and 484 sets contained no valid shortest answer. The simple archive gain confirmed the prespecified rule. It does not show that learning requires histories.

[Paired confirmation](evidence/confirmation.json) · [Actual save and loss](evidence/examples.json) · [Example selection](examples.py). The examples use the first eligible layout of each type in seed 17's first half, with layouts indexed from zero.

### Why remember an earlier answer?

Consider eight ordinary trajectories and a fixed energy function. One trajectory can be correct at step 84 and wrong at 168. A different trajectory might be correct at both times but lose the final energy competition. Saving answers from 42, 84 and 168 gives 24 nominations from the same amount of descent. Return the earliest one attaining the lowest energy. The additional reads cost work. A streaming implementation keeps one incumbent per maze, while the learned readers require the whole set.

On the earlier, already examined [8,192 layouts](../prefix_memory/README.md), this **exploratory** change raised ordinary strict success from 95.94% to 96.22%. Seed 17 gained 51 and lost 19, seed 53 gained 39 and lost 25. The two-fit difference was +0.281 percentage points [+0.146,+0.421] over layouts. The interval describes a rule noticed while studying these outcomes. A separate [fixed comparison](confirmation.py) used only the never-edit runs on new layouts for confirmation.

Only 28 of the 90 gains required recovering a lost answer. In the other 62 cases at least one final answer was already correct. A lower-energy earlier nomination displaced an incorrect final choice. The archive also spoiled 44 decisions. Thus retaining a solution is a guarantee about availability under unchanged trajectories. No corresponding guarantee protects the selected answer.

| Where an ordinary solver failed | Two fits × 8,192 |
|---|---:|
| Wrong final selections | 665 |
| Of these, valid solution among final eight | 277 |
| Valid solution at 42 or 84 only | 104 |
| No valid solution at any of the three reads | 284 |
| Still wrong despite an available solution after 24-way energy ranking | 335 |

The last row comes from the new selection, so it includes the 44 harms. Among those 335, the archive winner broke the route in 253 and was a legal but longer path in 82. The best possible learned selection on this set would reach 98.27%. These frequencies are **offline diagnostics** on recorded outcomes. The reader receives no route, distance, move set, true label or terminal flag at inference.

### What the learner does

Three readers compare the same 24 complete grids. Each starts from energy ordering. At a square, the first reader sees only the proposed grid and puzzle at several scales. The second also sees aligned votes from the group at each time. The third sees which answers belonged to the same continuing attempt. With two attempts, suppose a symbol is predicted by half of them at each clock. Voting alone cannot distinguish one stable supporter from two attempts alternating their guesses. A nonlinear encoder of each linked history can tell the difference before averaging across attempts. A shuffle control breaks the linkage while leaving all answers and votes intact. [Code](reader.py) · [Training and falsification](READERS.md).

The experiment builds on [EBR's selection by energy](https://arxiv.org/html/2611.08977v1#S3.SS3) and [cross-sequence verification](https://arxiv.org/html/2603.03417v1). The strongest simpler account is an individual recognizer of invalid answers combined with a learned cost for each output symbol. That can solve the ranking problem without using peers. The current question is whether linked histories give additional, measurable information. Learned generation remains a separate question.

### Reproduce the discovery and training

Run from the repository root. Read only the original score flags for the energy contrast. The optional error breakdown requires the two original private archives and their test inputs, which stay outside the repository. The streamed grids are checked against the evaluation hashes before analysis.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -m experiments.answer_archive.confirmation --discovery --out "$PRIVATE/discovery.json"
cmp "$PRIVATE/discovery.json" experiments/answer_archive/evidence/discovery.json
(cd "$PREVIOUS/jobs" && tar -cf - 9653909/private.npz 9656676/private.npz) | \
    python -m experiments.prefix_memory.missed_paths "$PREVIOUS/data/test.csv" > "$PRIVATE/misses.json"
cmp "$PRIVATE/misses.json" experiments/prefix_memory/evidence/misses.json
```

The independent root ph-archive-841acb9 contains data copied from the verified [training tree](../conditional_paths/REPRODUCE.md), excluding its reserved test. Use one foreground issuer and the same PH_SIF as that study. The packages share collect.py, LOCK.md and run.slurm, plus branches.py, feedback.py, proposal.py and evidence/validation.json from conditional_paths, io_utils.py and metrics.py from prefix_memory and backbone.py from alternative_descent. Keep basenames and verify SHA-256 digests with hashes.txt inside each package. The judge1 package adds fit.py, reader.py and READERS.md. Put [queue.sh](queue.sh) in src. The joint launcher argument requests a complete triple. Each job tests initialization, sensitivity to reassignment and gradients on real training panels before optimization. See [requests](evidence/jobs.txt) and [allocation](evidence/allocation.psv).

```bash
bash src/queue.sh bank1 150 collect
# On completion set BANK to its Slurm ID. Each request must fit the five-job cap.
bash src/queue.sh judge1 150 fit joint 17 "$BANK"
bash src/queue.sh judge1 150 fit joint 53 "$BANK"
```

This design spends solver work up front to generate the training examples. Report that time separately from the reader fits. No part of the archive collection runs on the local CPU. The final confirmation command uses the recorded primary outcomes and the successful evaluation ledger.

```bash
python -m experiments.answer_archive.confirmation --out "$PRIVATE/confirmation.json"
```

### Development after 3,200 steps

[Verified training](evidence/training.json) · [Reader test and controls](DIAGNOSTICS.md) · [Independent longer comparison](../history_control/README.md)

There were 2,150 mixed training panels among 16,384 and 64 among 512 development cases. Of 507 recoverable development answers, energy selected 501. Individual selected 507 and 501, votes 507 and 502, linked histories 506 and 505. All six models have 44,260 parameters. The independent model's second fit still had 0.916 training loss in its last 100 batches compared with 0.271 in the first. These data motivated the matched longer test before seeing the reserved results. No checkpoint was substituted.
