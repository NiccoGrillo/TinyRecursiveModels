# Parallel hypotheses

[Read the six-page notebook](notebook.pdf). Page 1 starts with a wrong Sudoku digit that persisted for 269 updates. Pages 2–3 explain the search and the small recurrent network. Page 4 shows where direct prediction failed. Page 5 follows five temporary guesses on one actual grid. Page 6 shows what replicated and how the strongest alternatives performed.

[Evidence and implementation](../../experiments/recurrent_repair/README.md) include all three separate evaluations, the original decisions, exact costs, code and reviewer objections. [STATUS.md](STATUS.md) is the research handoff. The [live pairing study](../../experiments/live_pairing/README.md) provides the previous search policy. The [technical record](technical_record.pdf) preserves the 94-page research history through the symbol study at [5c6becd](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/5c6becd25c5af25c7210d1e5ef924f31b0e88913).

Build the reader with `tectonic notebook.tex` or XeLaTeX from this directory. The long version builds separately from `technical_record.tex`. Preserve the source and PDF of each completed study. Keep the reader focused on the current question and worked example. Store the detailed comparisons, checks and run history with the experiments.
