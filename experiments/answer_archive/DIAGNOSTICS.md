# Checks before opening the new evaluation · 20 December 2026

The [reader comparison](READERS.md) and [ordinary archive confirmation](LOCK.md) are unchanged. The additions here are secondary diagnostics. They were specified before the 16,384 test layouts were staged in the evaluation root. Results from other datasets, the collection procedure, the controllers' development trajectories through 15,000 updates and ongoing training records were already available. Do not select a reader, epoch, budget or threshold on this evaluation. The point of the new controls is to make the explanation more difficult to satisfy.

### Distinguish whose history is informative

The independent critic flagged a problem with the original shuffle. After rotating the first two snapshots, an early candidate could see its own current symbol misreported in the linked record. It would be easy for a network to detect this inconsistency. We therefore retain that original check and add two [interventions](choices.py) with the same model, grids, energies, clocks and marginal votes.

* **Anchored** reassigns the rotated history back to its own current nomination before the neural comparison. Each candidate sees itself at the right time. A different path generates each of its other two readings. The group mean uses that same shuffled bank.
* **Others** keeps a recipient's three readings together. For each recipient, cycle the other seven lanes in opposite directions at clocks 42 and 84, leaving clock 168 in place, then recompute the pooled record. Average across all eight including the unchanged recipient. A purely linear history record loses nothing under this intervention because the means at each time are unchanged.

Joint superiority may reflect the recipient's own stability. Treat an advantage over independent scoring and voting as evidence for the linked design on these data. Distinguish an advantage from exploitation of other trajectories. A disruptive intervention on its own cannot establish the latter. An equally trained private history reader remains an important missing comparator if joint wins. Also cross each solver seed with the opposite reader seed to assess sensitivity to the original pairing. These are the same puzzles. They do not provide two extra independent datasets. Omitting the linear count term still leaves counts accessible through the nonlinear head.

### Compare available choices at the same expenditure

The architect proposed the following secondary contrast. On every primary layout and both solver draws, compare four ordinary starts continued to 84 and read at both 42 and 84 with eight starts stopped at 42. Each uses **336 descents, eight complete decodes, eight whole-answer energy scores and eight learned candidate scores** when using the individual reader. The early read of the first four starts is common. For every comparison report energy-only, the individual reader, and any correct nomination available. The [report](budget_report.py) pairs the deeper-minus-wider contrasts over whole layouts. Subtract the energy contrast from the learned one. That interaction indicates whether learning changes the relative return from continuing. The sign counts for the interaction can include changes of magnitude two.

The rest of the curve uses all nine combinations of 2, 4 and 8 starts at 42, 84 and 168 steps. Read at 42, 84 and 168 only as these times become available. On a separate random draw on the first 1,024 layouts compare 8 × 168, 16 × 84 and 32 × 42. Each uses 1,344 descents with respectively 24, 32 and 32 nominations. Report the two draws separately. Do not use the wider draw as an independent replication on new layouts. One fixed solver and reader EMA per seed. The full 8 × 168 comparison remains on the original 16,384 layouts.

[Visible-only scoring](budget.py) runs the individual model exclusively on the accessible nominees. The time indicator uses their original clock labels. Deduplication runs after this restriction. Neither a future record nor a future duplicate can change an earlier decision. The individual reader's learned features are per candidate. Votes and joint assume all three clocks and are excluded from this budget comparison to prevent information leakage. Check against the ordinary full reader on an actual development batch and demand identical full-depth choices on all primary layouts.

*Accuracy* uses nested prefixes of a pack, under the same arithmetic and noise. *Timing* uses compact standalone batches with no extra lanes, from initialization to retrieval of the selected grid, with exactly the planned stops and reads. The code checks full replay at eight starts on development. Smaller compact batches can use different kernel arithmetic and random packing. Timings characterize the cost of the settings. They do not certify bit-level identity of every compact trajectory. Six warm synchronized pairs in alternating order per fit and budget, 16 layouts per primary batch, four per wide batch, one GH200. Additional memory peaks include both scoring policies within a budget. Times for the separate private, votes and joint reader calls include duplicate removal and whole-grid retrieval on resident panels. No inference-time symbolic scoring.

### Decision and audit trail

The [inference job](evaluate.py) accepts two final reader fit IDs followed by four conditional prediction IDs in first-17, last-17, first-53, last-53 order and the wide prediction ID. It uses only puzzle inputs, chosen clocks of the unedited grids, their energy array and the trained models. File hashes are checked against the prediction manifests. No correctness flags are loaded. The job writes choices and provenance. The [offline report](report.py) verifies the training records, source and model hashes, schedules, energy tie order and score shapes. Then it joins selected indices to the stored strict, shortest and reference-exact flags. [Error types](failure_types.py) are computed after the decisions to explain broken versus longer choices. They are never used by a reader.

Use the same evaluation root as [the conditional job](../conditional_paths/REPRODUCE.md). Put each of the two frozen fits' config.json, done.json and three final *_3200.pt files in readers/ID. Check the digests against the corresponding training records before making readers.sha256. Create src/judgeeval3 from the judge1 package with choices.py, evaluate.py, budget.py and score.slurm added and hashes.txt updated. Install [the launcher](score_queue.sh) in src/reader_queue2.sh. The earlier judgeeval1 and judgeeval2 packages were staged during design and never submitted. The final package enables gradients only during the solver kernel warmup as required by the [startup check in the other study](../history_control/evidence/history1/startup.txt).

```bash
sha256sum readers/*/done.json readers/*/config.json readers/*/*_3200.pt > readers.sha256
bash src/reader_queue2.sh judgeeval3 "$FIT17" "$FIT53" "$FIRST17" "$LAST17" "$FIRST53" "$LAST53" "$WIDE"
```

Record src/reader_jobs.txt and accounting as scoring.txt and scoring.psv under evidence. Include environment.json, score.json, groups.npz and budgets.npz under evidence/jobs/ID. All choices refer to the unmodified ordinary packs. No candidates or checkpoints in Git. From the repository root, after gathering all jobs, run the following. PRIVATE_JOBS here is a read-only view of the conditional evaluation's jobs directory. A tar stream from the remote jobs directory with these same four members also works.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -m experiments.answer_archive.report --training --out "$PRIVATE/training.json"
python -m experiments.answer_archive.report --out "$PRIVATE/readers.json"
python -m experiments.answer_archive.budget_report --out "$PRIVATE/budgets.json"
python -m experiments.answer_archive.plot "$PRIVATE/budgets.json" "$PRIVATE/performance.svg"
cmp "$PRIVATE/performance.svg" experiments/answer_archive/evidence/performance.svg
(cd "$PRIVATE_JOBS" && tar -cf - "$FIRST17/private_17.npz" "$LAST17/private_17.npz" \
      "$FIRST53/private_53.npz" "$LAST53/private_53.npz") | \
    python -m experiments.answer_archive.failure_types "$PRIVATE/test.csv" --out "$PRIVATE/failure_types.json"
```
