# Complementary guidance on full-input Sudoku

Read PROTOCOL.md for the classical-executor endpoint and handoff-protocol.md for the independent neural-recipient endpoint. Both precede evaluation on the 512 original puzzles in manifest.json. Input generation verifies uniqueness and matched source IDs. Only the site-attribution analysis and the explicitly named oracle diagnostics use the endpoint to select evidence.

Run the CPU unit checks with `python -m experiments.parallel_hypotheses_guided.search`. Rebuild private inputs with the cohort module and the pinned training-source prefix, training archive, archived split membership, and earlier private worlds sets. The extract and handoff Slurm scripts use the same container, checkpoint and configuration as the preceding certified-world experiment. FPRM and InfiLoop use their own released weights and native policies. Each job requests one GH200. Keep raw board arrays, model priors and checkpoints in the private work area.

After the frozen proposal extraction, run these commands from the repository root. The public ledgers retain scores and interventions by parent ID and omit proposed and reference grids.

```sh
python -m experiments.parallel_hypotheses_guided.evaluate --data "$PRIVATE/ph6-private.json" --scores "$RUN/scores.npz" --metadata "$RUN/metadata.json" --out "$RUN/search.json"
python -m experiments.parallel_hypotheses_guided.report "$RUN/search.json"
python -m experiments.parallel_hypotheses_guided.handoff_report "$NEURAL_RUN/handoff.json"
```

Sweep caps charge repeated propagation and all failed branches. The prior ensemble only reorders digits and cannot invalidate solver certificates. On each uniquely solvable original an independent board-and-clue validator and exact equality agree. A bare neural endpoint, a search-guided completion, and an immediately certified raw candidate are separate measurements.
