# Can we choose well after only 42 steps?

[Outcomes](OUTCOMES.md) · [Retrospective allocation](ALLOCATION.md) · [Paper plan](PAPER.md) · [Proposed generation study](NEXT.md) · [Decision and protocol](PLAN.md) · [Reader inputs](history.py) · [Independent split](evidence/fresh.json) · [Original study](../answer_archive/README.md)

### Why the longer experiment

The original development bank holds 512 sets of 24 complete answers. The energy archive got 501 right. In 507 sets at least one candidate was correct. One independent reader picked all 507 by step 2,400. The other ended at 501 with a substantially higher loss. The two linked readers finished at 506 and 505. There are only six recoverable energy errors here. We cannot tell whether linked histories give lasting information or make it easier to learn an independent test.

Before seeing any outcomes from the 16,384-layout controller comparison we fixed a longer study. The reader under test has no right to a later answer when it must stop at 42. Every input to the short policy is a complete candidate from the first 42 steps, the original question, the solver energy and the clock. It sees neither the other proposals' features nor their future. We test how often this cheaper policy beats a strong energy archive that gets 126 additional steps per attempt. We also time real short runs. The separate mechanism question compares the joint model with a rival that knows its own three readings and everyone else's per-time votes.

| Reader | Candidate information beyond its own symbols, energy, clock, symbol counts and input |
|---|---|
| Individual | Two spatial scales of the same candidate |
| Votes | Symbol frequencies at each position and clock and deviation from the current vote |
| Own | Its three linked observations and a spatial summary of the same record |
| Own with votes | Its linked observations and the group vote record |
| Joint | Its linked observations, the group vote record and the mean of everyone's nonlinear linked records |

All candidates compete through duplicate removal and the final argmax. No grid is constructed by combining these answers. Training supervision includes the correctness of intact paths. Whether shared information could improve generation remains open. A positive comparison here alone would not demonstrate that.

### Reproduce

Use the verified earlier splits from [the controller instructions](../conditional_paths/REPRODUCE.md), placing those three splits under OLD/branch. Preserve the [archive training root](../answer_archive/README.md), the original data manifest and bank from 9673365. Keep the newly generated test only in a separate scoring root. Run the independent audit on CPU.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
c++ -O3 -std=c++17 -pthread experiments/maze_transfer/generate.cpp -o "$PRIVATE/generate"
"$PRIVATE/generate" 8051249 16384 4 > "$PRIVATE/test.csv"
python -m experiments.history_control.data "$OLD" "$PRIVATE/test.csv" "$PRIVATE/fresh.json"
cmp "$PRIVATE/fresh.json" experiments/history_control/evidence/fresh.json
```

Training package history1 uses the [original budget.py](evidence/history1/budget.py.txt) and [original longscore.py](evidence/history1/longscore.py.txt), with the .txt suffixes removed. Its code map uses exactly the files in [the source map](report.py) at their original basenames. Start with the flat judge1 training package. Add budget.py from answer_archive, PLAN.md, long.slurm, history.py, longfit.py, longscore.py and evidence/fresh.json from here. Regenerate hashes.txt covering all 20 files. Put [the launcher](queue.sh) in src/history_queue.sh. Use the same image as before. The training job runs all 20 fits serially to keep the scheduler footprint small. It requires the complete bank with matching digest and no test file.

```bash
bash src/history_queue.sh history1 train
```

For scoring, stage history2 in ph-history-ca4b400. The [first test startup](evidence/history1/startup.txt) failed before any predictions. EBR verifies a derivative on artificial inputs before solving. The inference wrapper had turned gradients off too early. Rerun with gradients enabled only during the verification call in budget.py and longscore.py. The scorer checks the original training package digests and keeps the new scoring digests separately. All four partitions use the updated scoring package. The training code, weights, data and comparisons are unchanged. Copy the frozen solver inputs, upstream source and dev.csv from training. Include only the independently audited fresh test as data/test.csv. Carry the corresponding checksums in data/source.sha256. Copy config.json, done.json and final 9,600-step checkpoints to readers/FIT, preserving the numeric ID. Verify all recorded digests before issuing jobs, in a single foreground process subject to the five-job ceiling.

```bash
sha256sum readers/*/done.json readers/*/config.json readers/*/*_9600.pt > readers.sha256
bash src/history_queue.sh history2 score "$FIT" 17 first
bash src/history_queue.sh history2 score "$FIT" 53 first
bash src/history_queue.sh history2 score "$FIT" 17 last
bash src/history_queue.sh history2 score "$FIT" 53 last
```

Record the two src/history.txt ledgers as evidence/jobs.txt and scoring.txt. Store standard Slurm accounting in allocation.psv and scoring.psv. Under evidence/jobs/ID preserve environment.json and the corresponding config, audit, train log and completion record or score.json and groups.npz. The latter contains choices, scores for correctness, ranks summarized as pair counts and energy, without grids or reference strings. Raw predictions, weights and generated data stay private. Reproduce the report from the repository root.

```bash
python -m experiments.history_control.report --training --out "$PRIVATE/training.json"
python -m experiments.history_control.report --out "$PRIVATE/report.json"
cmp "$PRIVATE/report.json" experiments/history_control/evidence/report.json
python -m experiments.history_control.headroom --out "$PRIVATE/headroom.json"
cmp "$PRIVATE/headroom.json" experiments/history_control/evidence/headroom.json
python -m experiments.history_control.plot "$PRIVATE/report.json" "$PRIVATE/errors.svg"
cmp "$PRIVATE/errors.svg" experiments/history_control/evidence/errors.svg
```

The [coverage and missed-answer analysis](headroom.py) is descriptive and separate from the locked primary test. The complete report must first match the recorded file. The coverage calculation counts each solver-layout combination once. In the 336-descent comparison we keep the first four attempts at 42. For each number of continuations from zero through four, average over every subset of continuations from those four and every equal-budget subset of fresh starts from the other four. The reported upper bound uses the union of the two endings. It does not represent a deployable policy.
