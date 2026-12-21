# Interactive results notebook

[Download or open the HTML](../../../docs/parallel_hypotheses/results.html) in a browser. On GitHub choose **Download raw file** and open the downloaded copy. All tables, curves, search and exports work offline. Evidence links and the two PDFs point to the research branch on GitHub. The timestamp records the last accounting check. The file makes no network requests on opening.

## What to read

- **Main results** pairs the method and comparator from each experiment. Select a line to inspect both rates and the uncertainty on their difference. The two examples underneath separate the full-depth reader from its baselines and the benefit of editing from the benefit of sharing.
- **By date** lists the studied cohorts by evaluation date in UTC. Search by model or job ID. An experiment records its question, architectural change, training setup, evaluation, limitations, and files. Only completed comparisons have headline scores.
- **Future tests** gives the motivation, strongest control and decision for each proposal. Submitting a job requires a separate protocol and the ordinary queue checks.
- **Reference** links definitions to their implementations and to the experiments that use them. Search from any view with Ctrl/Command K.
- **Run ledger** covers the decision campaign. The earlier reader study has its own six receipts below the ledger. Runtime is elapsed GPU time. The per-puzzle measurements in the tables come from the separate timing experiments.

Select a method to see its counts, settings, individual fits where recorded and paired comparisons. The link inside an expanded row preserves the method in the URL fragment. Select a comparison for its scope and interpretation. The error tables split failures into missing proposals and incorrect choices. The timing plots zoom to the measured values within one experiment. The training plots support pointer or keyboard inspection and series toggles. A dash means that the particular observation was unavailable. Export any table or training series as CSV, or the full snapshot as JSON, including SHA-256 digests of the linked evidence files.

## Refreshing a snapshot

From the repository root, reconcile the allocation receipts with the jobs recorded by each study. Generate the complete study reports with the registered analysis programs. Then run the following commands with the UTC timestamp of the last accounting check.

```sh
python -m experiments.replication.accounting --out experiments/replication/evidence/budget.json
python -m pytest -q experiments/submission/atlas
python -m experiments.submission.atlas.build --stamp "2026-12-21 07:05"
```

The build uses the Python standard library. It checks paths, glossary references, scores against counts, changes against method rates, training steps and the job ledger. It replaces the output atomically after validation. Run without Python optimization so that integrity assertions are enabled. Keep the aggregate evidence and rebuilt HTML together in the same revision. Opening an older copy preserves that snapshot. To check a different snapshot use `--out /path/to/preview.html`.

## Adding a study

1. Give the study a stable ID. Register its source folder in `build.PROJECTS`. Add a reader for its saved aggregates and include it in `build.collect`. The current examples live in `current.py`, `earlier.py`, `frontier.py` and `generation.py`. Include the actual UTC evaluation date, the unique puzzle count, and any repeated fit and reader counts. Keep prospective entries in `ongoing.py` with empty rows until all required receipts are present.
2. Use percentages for rates, percentage points for paired differences, and milliseconds per puzzle for comparable end-to-end times. Keep per-selector timing in row details. Report missing values explicitly. Each study has one featured pair of method IDs and any number of secondary comparisons. Use the actual registered interval level. Never pool separate cohorts when presenting a change.
3. Put real training or model selection series in `training.py`. Each point needs a measured step and value. Cite the source file for each series. Link the relevant definitions and schedules from `terms.glossary` via the study or `build.RELATED`. Update `terms.plans` when the results change what should run next.
4. Choose the most important paper comparisons in `app.js` under `home`. Use a short description in `names` and check its comparator ID. The dated list already includes every registered study. Verify the research question, charts and references at desktop and mobile widths before replacing the shared copy.

All calculations use deidentified results and logs. No model inference, training, task arrays or GPU access are needed to build this file.
