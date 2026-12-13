# Maze-Hard external check · 12 December 2026

The [protocol](maze_protocol.md) fixes two distinct questions. Does agreement with a single labelled grid capture how a trained model settles on a path? Does disagreement between two tentative choices forecast the unedited model's later movement elsewhere?

## Path validity on archived trajectories

We replayed every observed argmax grid on the original 60 released FPRM trajectories, official test rows 4–63. An output is valid if it retains the layout and endpoints, marks only open cells, and gives a single connected start-to-goal route of minimum length. Distances from both endpoints identify whether a cell lies on a shortest path. For a cell on a shortest path, the number of such routes through it is the product of the shortest-path counts from each endpoint to that cell. If that product equals the total number of shortest paths, the cell must be on every shortest route. This follows by unique concatenation of the two subpaths. Cells outside all shortest routes must be off. This graph calculation is restricted to evaluation.

Of 33,859 open nonendpoint cells, 29,020 have a forced status and 4,839 admit either status across valid shortest paths. The 49 reference-exact and 52 shortest-valid terminal parents reproduce the earlier ledger. All eight invalid terminals failed on at least one forced cell, with 291 such errors in total. Of 52 eventual successes, 42 changed multiple open decisions in the update leading into sustained validity. Five parents attained, lost, then regained validity. Seven revisited a previously seen grid after an intervening change. Repeated argmax grids can hide continued changes in the internal state.

Row 40 first attained a valid shortest route at update 12, lost validity 17 times, regained it through the endpoint at update 275 and halted at 289. It never matched the reference. Row 52 re-entered a previously seen grid on 146 transitions and never reached a valid route through its cap at 400. Only row 40 needed more than 20 updates to enter sustained validity among the successful parents. Detailed rows, censoring, digest and transitions are in [the history ledger](maze_history.json.gz).

## Response forecast on new inputs

Use the fixed FPRM Maze checkpoint, every maze cell visible and a single fresh seed-0 state per board. At raw update four, choose the open nonendpoint with the smallest PATH–SPACE probability gap. In separate state copies, force PATH or SPACE at just that site through a minimum-norm readout preimage. Damping, metadata, input, all other latent vectors and RNG states are shared at the fork. The divergent copies run two more native updates. The untouched parent supplies observations at four and six and a target at twelve. Each board therefore costs 12 parent and four probe updates for this research comparison. The forecast itself can be made after six serial updates with the two paired probes in parallel. Six later parent steps provide its target.

In the notation of the protocol, the input to the signed predictor at site j in B is R_j = D_j sum(i in A) D_i m_i, alongside all the unsigned and parent-only features. Neither set contains the pivot. This is a rank-one projection of movement already visible in a disjoint region of the same model. Simultaneous relabeling preserves R exactly. Crossing only A negates R exactly. The script asserts both on each parent and holds fitted parameters fixed during crossing. A positive forecasting result would still leave open whether the model could use this information to improve route validity.

We fit the diagnostic on 64 new official test inputs (64–127), forecasting the frozen checkpoint's own later probabilities. We scored on another 64 inputs (128–191). The diagnostic uses no reference outputs or solver-derived statistics. These are development and transfer partitions of the file, with zero training updates to FPRM. No benchmark accuracy claim follows. All 128 parent trajectories reached step 12, and all 128 probe pairs achieved the intended opposite labels with identical immediate off-site logits. The maximal absolute response across B had median 0.000394 across held-out parents. There was often little useful off-site signal despite a successful pivot manipulation.

| Forecast | Held-out mean per-parent MSE | Top eight captured switches / 59 |
|---|---:|---:|
| Zero movement | 0.00197965 | — |
| Parent history only | 0.00197683 | 6 |
| Unsigned probes | 0.00198719 | 9 |
| Signed probes | 0.00198675 | 11 |
| Signed with crossed binding | 0.00198838 | 11 |
| Entropy at step 6 | — | 31 |
| Raw absolute response | — | 21 |

The registered unsigned-minus-signed improvement was 0.44 × 10⁻⁶ (95% paired bootstrap −1.11 to +1.88 × 10⁻⁶). The crossed-minus-signed contrast was +1.62 × 10⁻⁶ (+0.089 to +3.48 × 10⁻⁶). Only the latter cleared its sign criterion. Parent-only prediction achieved lower mean error than the signed method. Of 17,963 eligible B positions, just 59 switched between updates 6 and 12 on nine boards. Row 151 contributed 23 switches. Mean top-eight recall over those nine parents was 78.3% for entropy and 43.0% for absolute response. The aggregate response failed its advancement criterion. This result is limited to the specified two-update probes, impulse, checkpoint, observation phases and fixed linear readout.

## Reproduction

Use the [prior Maze source and archive instructions](../anchor_revision/maze_evidence.md) to create the official model directory and archived follow-up directory. The extraction enforces the published hashes in the [prior release manifest](../anchor_revision/maze_followup_results.json.gz). From the repository root, set RELEASE, ARCHIVE, CACHE and RESULTS to the existing release, archived 60 raw traces, a private output cache and the intended result directory. Use Python 3.12 with PyTorch 2.7.0, NumPy, PyYAML and the FPRM dependencies.

```bash
study=experiments/conditional_response
python "$study/maze_history.py" "$ARCHIVE" "$RESULTS/maze_history.json.gz"
python "$study/maze_extract.py" "$RELEASE" "$CACHE" --device mps
python "$study/maze_predict.py" "$CACHE" "$RESULTS/maze_probe.json.gz"
```

The [probe ledger](maze_probe.json.gz) includes model and code digests, fit coefficients, intervention doses, per-board outcomes, timings and paired intervals. The timing check on previously seen IDs 4–5 took 7.25–8.10 s per board on CPU and 0.22 s on warm MPS. The recorded 128 MPS extractions took 24.12 s excluding model loading, archive writes and regression. On a separate replay, unedited probabilities at updates 4, 6 and 12 matched archived rows 4 and 5 exactly. Recomputing the first and last new parents (64 and 191) reproduced their pivot, probability arrays and response exactly. Re-run timings and compressed archive hashes can vary. The scoring commands use no cluster allocation.
