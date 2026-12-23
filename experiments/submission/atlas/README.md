# Interactive results notebook

Save the [notebook](../../../docs/parallel_hypotheses/results.html) and the [archive](../../../docs/parallel_hypotheses/Parallel-Hypotheses-Archive.html) together. The notebook starts with original Maze-Hard scores, then explains checkpoint mixing, the earlier generated-data experiment and the next training jobs. The archive retains the complete experiment history, definitions, charts and exports. Both work offline. On GitHub choose **Download raw file** for each. The timestamp is the latest accounting check. Earlier experiments retain their own evaluation dates.

## What the archive contains

- **Main results** focuses on selecting a route, allocating additional solver steps, transferring to FPRM and revising a failed attempt. Each table labels the cohort and its own comparator. **Earlier results** retains the interactive comparison chart, confidence intervals and editor examples.
- **Current study** separates [the original-data comparison](../../normalized/README.md) from extra-data studies and published baselines. Select the green status panel for the training records, test protocol and proposed revision architecture. Progress is a dated snapshot. The ledger export contains per-seed updates, elapsed time, losses and peak allocation.
- **Scoreboard** shows complete [official evaluations](../../official_eval/README.md) with a separate timestamp. Select a metric and baseline, sort by score, time or work, and use the time slider to see which measured method fits a budget. Open a row for weight origin, inference procedure, timing scope and paired counts. Queued rows stay unscored.
- **Published baselines** gives the numbers authors reported. Filter by task and model, open a row to inspect the protocol and source table, or check rows for a side-by-side comparison. Never substitute paper numbers for our measured results.
- **By date** lists the studied cohorts by evaluation date in UTC. Search by model or job ID. An experiment records its question, architectural change, training setup, evaluation, limitations, and files. Only completed comparisons have headline scores.
- **Future tests** gives the motivation, strongest control and decision for each proposal. Submitting a job requires a separate protocol and the ordinary queue checks.
- **Reference** links definitions to their implementations and to the experiments that use them. Search from any view with Ctrl/Command K.
- **Run ledger** covers the decision campaign. The earlier reader study has its own six receipts below the ledger. Runtime is elapsed GPU time. The per-puzzle measurements in the tables come from the separate timing experiments.

Select a method to see its counts, settings, individual fits where recorded and paired comparisons. The link inside an expanded row preserves the method in the URL fragment. Select a comparison for its scope and interpretation. The error tables split failures into missing proposals and incorrect choices. The timing plots zoom to the measured values within one experiment. The training plots support pointer or keyboard inspection and series toggles. A dash means that the particular observation was unavailable. Export any table or training series as CSV, or the full snapshot as JSON, including SHA-256 digests of the linked evidence files.

## Refreshing a snapshot

The scoreboard opens with C9, then C8 and the W1 schedules. The C9 table checks the completed ledger, manifests and verified `c9_results.json`. Generate `c9_audit.json` with `c9_audit.py` at the normalized root for the cross-draw and goal checks. Use the verified `c8_results.json` and `c8.json` with the original manifests. Run `c8_audit.py` and `c8_repeat.py` from the normalized root on Isambard to reproduce the exploratory counts. The current job table comes from `c9_snapshot.py` in the same directory. Check for errors and save only its scalar JSON output as `experiments/normalized/evidence/c9.json`. Use its UTC check time for the build. Retain the verified W1 aggregate and `width_choices.json` from `width_choices.py`.

```sh
python -m experiments.replication.accounting --out experiments/replication/evidence/budget.json
python -m pytest -q experiments/submission/atlas
python -m experiments.submission.atlas.build --stamp "2026-12-21 07:05"
```

The build uses the Python standard library. It checks paths, glossary references, scores against counts, changes against method rates, training steps and the job ledger. It replaces the output atomically after validation. Run without Python optimization so that integrity assertions are enabled. Keep the aggregate evidence and rebuilt HTML together in the same revision. Opening an older copy preserves that snapshot. To check a different snapshot use `--out /path/to/preview.html`.

## Adding a study

Keep the short notebook focused on the main comparison and the experiments that could change the decision. Put full diagnostics in the archive. Keep a direct link between the two where useful. The short view is in `brief.py` and `brief.html`. The steps below describe the archive.

1. Give the study a stable ID. Register its source folder in `build.PROJECTS`. Add a reader for its saved aggregates and include it in `build.collect`. The current examples live in `current.py`, `earlier.py`, `frontier.py` and `generation.py`. Include the actual UTC evaluation date, the unique puzzle count, and any repeated fit and reader counts. Keep prospective entries in `ongoing.py` with empty rows until all required receipts are present.
2. Use percentages for rates, percentage points for paired differences, and milliseconds per puzzle for comparable end-to-end times. Keep per-selector timing in row details. Report missing values explicitly. Each study has one featured pair of method IDs and any number of secondary comparisons. Use the actual registered interval level. Never pool separate cohorts when presenting a change.
3. Put real training or model selection series in `training.py`. Each point needs a measured step and value. Cite the source file for each series. Link the relevant definitions and schedules from `terms.glossary` via the study or `build.RELATED`. Update `terms.plans` when the results change what should run next.
4. Choose the most important paper comparisons in `app.js` under `home`. In `guide.py` describe the actual fitted components, training data, comparison, metric and limits. Match the baseline and tested labels to the IDs in `primary` in reverse order. Add one short title in `contrastTitle`. The dated list already includes every registered study. Verify the research question, charts and references at desktop and mobile widths before replacing the shared copy.

5. For published work, add one record per reported method, metric and budget in the `papers` modules. Keep the table locator, data and training provenance, inference configuration and source links with the number. Preserve uncertainty and mark unreported settings. The published results and our measurements use separate registries.

All calculations use deidentified results and logs. No model inference, training, task arrays or GPU access are needed to build this file.
