# Does a confidently wrong Sudoku or Maze cell hold a solver back?

This cycle used released trained checkpoints on full-input puzzles. It also trained an explicit symbol-conditioned memory on five observations from a frozen Sudoku TRM. All runs used local Apple GPU or CPU resources. The historical 896-board holdout stayed sealed. The PH8 original cohorts had been used in earlier research and were held out from these fits. None of the measured exact rates is a new official leaderboard score.

| Question | Evidence |
| --- | --- |
| Does a trained solver actually show late wrong-to-correct transitions? | [FPRM Sudoku probabilities, whole-board outcomes, causal fork and reproduction](FPRM-NOTES.md) |
| Does the shape generalize? | [Native TRM long observation](trm-long.json.gz), [official Maze-Hard checkpoint study and independent route validity](maze_evidence.md) |
| Does reducing the margin of a prospectively chosen site help? | [TRM protocol](PROTOCOL.md), [parent-level paired outcomes](trm-actions-parents.json.gz), [aggregate](trm-actions.json), [realized BF16 edits](trm-numerics.json) |
| Does a generic perturbation beat plain depth on separate boards? | [Frozen replication](REPLICATION.md) and [outcomes, paired interval and device timings](trm-replication.json.gz) |
| Can a new model exploit relations across symbols? | [Architecture, equal-parameter control, training, replication and costs](RELATIONS.md) |
| Can transferring a single conditional digit distinguish reuse from selecting a complete answer? | [Independent cross-context audit](crossed_transfer.md) |
| What should a new architecture have to beat? | [Notebook](../../docs/parallel_hypotheses/notebook.pdf), the four pages starting at “Earlier studies and decisions” |

## TRM replay

Use the [gaoxin492 Sudoku-Extreme MLP checkpoint](https://huggingface.co/gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp/tree/256f32fcbe7123e8bf8c449410773a5ad311dbc5) at the pinned revision in PROTOCOL.md. This public checkpoint is distinct from the earlier internally trained PH8 backbone. The adapter enforces the published weight digest. The manifests and original-data construction are in the sibling parallel_hypotheses_learned directory. Reproduction requires its PH8 Sudoku and PH8b fresh archives. Use PyTorch 2.7.0, NumPy, PyYAML and the repository experiment dependencies. The recorded deployment device was MPS with BF16. Batch size was eight. Exact token outcomes can depend on platform precision.

From the repository root, with the weight, config, data and output paths defined, use the same feature extractor for the risk and relational-model fits.

```bash
export PYTHONPATH=.:scripts
study=experiments.anchor_revision
records=experiments/anchor_revision
common=(--weights "$WEIGHTS" --config "$CONFIG" --data "$PH8" --device mps)
python -m "$study.trm_data" "${common[@]}" --out "$CACHE"
python -m "$study.trm_actions" "${common[@]}" --cache "$CACHE" --out "$RESULTS"
python -m "$study.trm_long" "${common[@]}" --out "$RESULTS"
python -m "$study.trm_replication" "${common[@]}" --replication "$PH8B" --cache "$CACHE" --out "$RESULTS"
python -m "$study.audit_numerics" "$CACHE" "$RESULTS/numerics-recheck.json"
python "$records/witness_figure.py" "$RESULTS/witness.pdf"
```

Create the output/cache directories before use. The numerical recheck audits the committed parent ledger. It independently refits the risk scores and recovers its 256 selected sites. The risk arm selected one tied margin with zero dose. Of the 255 nonzero-margin edits, three fell outside a 20–30% remaining margin, three null-to-directed norm ratios differed from one by over 5%, and four null directions had post-cast leakage exceeding 5% of the original margin. Those boards remain in the reported primary comparison. Editing displayed logits alone without writing the carry leaves TRM's future state exactly unchanged by construction. The stored hardware time for each long-running script excludes the other studies. No cluster GPU hours were committed.

## Reading the entropy evidence

The dense TRM experiment followed the first 24 development parents for 432 high-state updates, with 1,359 blank cells. Exploratory cell grouping uses the first correct state sustained through this fixed horizon. At update ten, the median StableMax top probabilities were .993 (settled by ten, 918 cells), .449 (settled from 11–299, 334 cells), .438 (settled from 300 on, 40 cells) and .439 (incorrect at the endpoint, 67 cells). Native entropy in nats was .059, 1.159, 1.218 and 1.279, respectively. Every group's median ordinary softmax confidence rounded to 1.000. These are retrospective cell summaries on shared trajectories. They give neither a calibrated event probability nor a causal estimate. By the end, 22 of 24 originals were exact, versus 18 at the ordinary 16-macro depth.

The registered TRM causal contrast was risk-selected margin reduction minus matched null at macro 16. It yielded −3/256. The separate generic-perturbation replication gained eight previously missed boards and lost seven against an extra native macro. FPRM and TRM use different recurrence clocks. Differences in local task accuracy across these cohorts do not rank the architectures. The new relational head received full inputs at every fit. Only the separately identified cheap comparator in the scale-corrected study uses Sudoku row/column/box aggregate features. Graph and exact Sudoku checks were evaluation tools.

## Decision and review

Independent reviewers proposed a symbol-pair memory and a single-trajectory adaptive scheduler. They challenged the inference from confidence to causation, required norm-matched null edits, and identified an answer-selection shortcut in a proposed transfer test. The symbol-pair head earned two matched training comparisons. The tested readout head and signed intervention missed their prespecified gates. A genuine in-loop architecture would have to use an assumption's consequences to change later computation when candidate selection and matched serial continuation cannot already solve the board. The current two-world transfer set provides no such discrimination. The adaptive scheduler remains an untested alternative.
