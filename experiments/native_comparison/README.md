# How much does a learned reader add to the same EBR attempts?

This is a **retrospective control on a previously scored sample**. The
[allocation experiment](../marginal_value/OUTCOMES.md) retained the answers
selected by its policies. Its energy control used energy to decide which
mazes needed extra work, then used a reader to pick the answer. Here we
recover the missing comparison with selecting the answer by energy alone.

The protocol below fixes all choices before generating the missing panels.
It adds no training, tuning, outcome-based choices or new test examples.
The results describe a generated Maze distribution and these frozen models.
They do not estimate public benchmark performance.

**Before launch, native2 adds a separate [confidence comparison](CONFIDENCE.md).**
It records seven inexpensive selectors on the same grids. The primary
comparisons, solver draws, reader decisions, timing blocks and analysis
above and below remain fixed. All auxiliary decisions receive separate
receipts before any grades are opened.

## What changes in each comparison

Run the [same 8,192 layouts](../marginal_value/evidence/fresh.json), in the
original 512 consecutive batches of 16. The generated inputs have many
shortest paths. The main metric is a shortest solution that preserves the
input apart from marking the path. Also report the supplied shortest-path
score and exact agreement with one reference. A different valid shortest
path can pass the first two metrics and fail exact agreement.

For each of two streams, compare the released EBR weights with a continued
EBR trained for 12,000 updates. Match stream 15100017 with continued seed
17 and 15100053 with seed 53. Released runs share one set of weights. The
[original solver](../live_budget/adaptive.py) uses eight simultaneous
starts, one initialization and four segments of 42 noisy descents without
resets of the carry. The batch seed equals the stream plus 100 times the
zero-based batch index. Add the segment number for each noise generator.
Each segment uses 30 joint steps followed by 12 in two halves. Save eight
intact grids at each of steps 42, 84 and 168 in the original interleaved
lane order. No routing or branch edits occur in the replay.

| Return rule | Eligible candidates | Descents per layout |
|---|---|---:|
| first42 / first84 / first168 | First lane at that clock | 42 / 84 / 168 equivalent |
| energy42 / energy84 / terminal | Lowest energy among the eight at just that clock | 336 / 672 / 1,344 |
| archive | Lowest energy among all 24 | 1,344 |
| short | Frozen reader on eight at step 42 | 336 |
| full | Same frozen reader on all 24 | 1,344 |

First-lane rows extract lane zero from a joint run. They cannot establish
the latency or numerical behavior of a separately packed one-start solver.
The terminal comparator uses matched eight-start draws here. The earlier
five-start, 336-step reference protocol has a different budget and packing.

For each of the four individual private readers from job 9682669 (17, 53,
79 and 107), rank the earliest minimum-energy representative of every
distinct grid by that reader's score. Break all ties in clock then lane
order. Score the short bank in isolation before advancing any lane. Keep
each reader separate. The same models are used on both generator families.

The primary descriptive contrast is **full minus archive** within each
family. It changes only how the same 24 grids are ranked. The corresponding
early check is **short minus energy42**. Archive minus terminal measures the
value of allowing earlier guesses under native energy ranking. Record cases
where the archive or reader wins because no terminal answer was correct.
Count losses too. Availability of any correct candidate is an offline
diagnostic that cannot be used to select an answer.

Compare the historical live gain and risk policies with the recovered fixed
baselines using their actual compact returns. The split from released
terminal to continued terminal, continued archive, full and finally gain
is an ordered sum of differences. Other orders could assign different
contributions. These contrasts cannot identify the causal effect of any
training intervention. Keep all signs, wins, losses and denominators.
Resample 512 intact layout batches jointly over both streams and all four
readers, 20,000 times at seed 27611, for descriptive 95% intervals. Fixed
selectors are repeated across readers only to form matched differences.
The repeats add no independent observations. There is no new acceptance
threshold, model selection or confirmatory multiple-comparison claim.

## Timing, auditing and artifacts

Use one GH200. Before measuring, check exact agreement on development with
the old [collector](../answer_archive/collect.py), including its terminal-only
mode, and with all four original full readers and all timed return paths.
Time 24 warmed development batches per deployment. Rotate the first timed
policy and reader index cyclically, using the same draws across policies.
Each timing starts with 16 input token arrays on the GPU and ends after the final
grid assembly and synchronization. Include input embeddings, noise,
descents, all necessary reads and selection. Terminal skips the two early
reads. Time energy42, terminal, archive and full separately. Compare the
ratio of mean batch times, resampling whole timing blocks. Per-layout
times are throughput equivalents. Timing from the earlier allocation job
is a separate descriptive reference.

The allocation executes continued 17, released 17, released 53, continued
53 in that order. Each deployment writes a private bank and a selection
file with SHA-256 receipts before scoring. All four seals must be present
before opening the answer field or loading the previous arrays. File
identity checks read raw bytes earlier. On both continued solvers, require
the original short and full indices, all 900 returned bytes and all three
scores for every reader and layout. This checks 65,536 returns per solver,
including wrong guesses. The old run did not archive every unused grid.
A mismatch invalidates the historical bridge.

- [native.py](native.py) runs the frozen solver, records choices, seals and grades.
- [confidence.py](confidence.py) reads logits already produced by the decoder.
- [stage.py](stage.py) copies the original frozen dependencies and prelock into a new flat directory.
- [report.py](report.py) audits the returned records independently on CPU.
- In selections.npz, e has shape (8192,24). early_score and full_score
  have shapes (8192,4,8) and (8192,4,24). choice holds the short and full
  indices by reader. native holds first42, first84, first168, energy42,
  energy84, terminal and archive indices. All indices use global slots
  0 through 23. The two score tensors retain scores before duplicate masking.
- groups.npz adds the first identical slot and strict, shortest and exact
  flags per grid. Only private.npz contains the grids.

## Reproduction

Use a distinct private ROOT with jobs, src, data and readers directories.
Use the same image, data/source.sha256, data/ebr, released weights,
continued checkpoints, dev.csv, test.csv and readers/9682669 with
readers.sha256 as in [the previous job](../marginal_value/README.md).
The test table is the exact value.csv generated at seed 8053631.
Under ROOT/jobs/9707276/{17,53}/9707276 keep the original score.json,
private.npz, groups.npz and selections.npz, with their original hashes.
The training bank and fitted allocator are unnecessary.

From the checkout run the tests and stage into a new directory. Transfer
the directory unchanged to ROOT/src/native2. Only a single foreground
issuer should request the allocation using the existing PH_SIF.

~~~bash
OMP_NUM_THREADS=1 python -m pytest -q experiments/native_comparison
python -m experiments.native_comparison.stage "$OUT"
cd "$ROOT"
bash src/native2/queue_native.sh native2 240
~~~

For analysis, preserve src/requests.txt as jobs.txt, including failures.
Save allocation.psv with the same header as the
[accounting example](../replication/evidence/allocation.psv). Save
jobs/JOB/{seals.json,confidence_seals.json} and jobs/JOB/{17,53,released17,released53} with
environment.json, audit.json, timing.json, sealed.json, score.json,
selections.npz, groups.npz, confidence.json and confidence.npz.
Keep all raw grids, checkpoint files and
input tables private. Run the independent audit from the checkout.

~~~bash
python -m experiments.native_comparison.report --evidence "$RECORDS" --out "$OUTFILE"
~~~
