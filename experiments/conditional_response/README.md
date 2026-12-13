# Do temporary hypotheses predict a useful coordinated revision?

The [locked protocol](PROTOCOL.md) tests prediction of **a neural operator's own response**. All clues remain visible. In separate copies after four complete macros, temporarily fill the same blank with one of two candidate digits. Read each copy after one high-state update. Train a small predictor to estimate their difference six high-state updates after the fork on other blanks. The first three updates have the provisional input and the last three restore the original one. Degree of response is distinct from mathematical correctness under an assumption. Ordinary inputs with a unique solution provide no correct alternative grid for the wrong digit.

[Training record](frozen.json) · [512 parents](evaluation.json.gz) · [paired report](report.json) · [ex post limits](opportunity.json) · [full-policy timings](timing.json) · [Maze-Hard secondary study](maze_evidence.md) · [source and competitor review](prior-art.md)

## Decisions on the original endpoints

The three pairwise fits reduced squared error by 5.72% relative to predicting zero, 95% paired interval 3.68–8.01%. The no-probe predictor gave 0.11%. Extrapolating the first observed difference with one fitted scalar achieved 6.85%. Pair minus scalar was −1.13 points (−3.72 to +1.36). The largest 52 targets accounted for 91.85% of target energy. On the prespecified 110 parents whose two six-update shadow boards were both wrong, the corresponding pair and scalar skills were 12.03% and 7.71%, difference +4.32 points (+0.64 to +9.25). A simpler model scored each candidate separately and reached 13.14% there. This descriptive group uses labels and expensive endpoints. It cannot be an inference gate. The primary all-parent forecast criterion failed.

The shared single-candidate model predicts unconstrained potentials. Their differences are trained to match probability differences. Each potential has an unidentified additive offset. Its differences sum to zero around a triangle of actions by cancellation. Conversely, if all triangles close and antisymmetry holds, fixing a reference c gives D(a,b) = D(a,c) − D(b,c). The fitted potential heads reached normalized squared closure residuals below 3e−17. The zero predictor also closes every cycle. Closure alone offers no performance guarantee.

On the original full puzzle, a signed projection ranked tokens to reset in the answer state at six. All 512 joint action permutations preserved the write. Exchanging labels at just one half negates every rank. Relative orientation can change the write, but neither this crossing nor the joint placebo identifies semantic binding. There were 357 common abstentions, all exact at six, and 155 active parents. The learned policy solved 422 vs 431 at native 13 (+6/−15, −1.76 points, paired 95% interval −3.52 to 0). The independent selector solved 430, as many as the oracle selecting either answer or choosing a source per cell. Moving from forecasts to the measured later effects gave 432 vs 436 for native 16 at equal backbone work. Close this fixed sixteen-token intervention. The ledger's remote_gain/remote_loss fields count **all unreset cells other than the pivot**, including givens and shared units, compared with native 12. Only the forecast stratification named remote excludes all shared units.

The post-result [opportunity calculation](opportunity.py) shows even a label-aware choice between native 13 and the learned policy reaches at most 437, short of 442. Three puzzles were unique to the learned edit across the recorded arms, and three to the no-probe edit. For example, 7193eecf5c reached 81 after the learned edit vs 42 with native 13. On 30059d72cc it left 57 correct while all other tested resets solved. An independent critic identified multiple trajectories disturbed in different ways as a sufficient explanation for occasional wins. The [next study](../continuation_value/PROTOCOL.md) trains on later solve outcomes directly.

## Audit and reproduction

Use the [previous pinned public checkpoint, private PH8 archives and data instructions](../anchor_revision/README.md) with Python 3.12, PyTorch 2.7.0 and NumPy. These studies used an Apple M6, BF16 MPS for backbone execution and FP32 CPU neural heads. Public pretraining may have overlapped the data. The [new membership](cohort.json) excludes previous IDs and checks canonical forms under symbol renaming where available. This does not exclude every geometric symmetry. A bounded enumerator independently certified unique labels. No validation rule is part of the inference model. Inputs, raw prediction grids and weights stay outside Git. The 896 reserved cases remain sealed.

Recompute the aggregate from the included compressed ledger, without a model or private inputs, from the repository root.

```bash
export PYTHONPATH=.:scripts
src=experiments/conditional_response
python -m experiments.conditional_response.report "$src/evaluation.json.gz" "$src/report.json"
python -m experiments.conditional_response.opportunity
```

The original exploratory runs preceded the Isambard-only training instruction. Run any future fit in a scheduled Isambard job. The recorded MPS commands describe historical execution, with MPS replaced by CUDA for a cluster rerun. For full reproduction, PRIVATE is the research storage directory containing the pinned source prefix and prior archives, MATCHED the original matched-cohort directory, ENUMERATOR the compiled [independent solver](../parallel_hypotheses_worlds/enumerate.cpp), ANCHOR the preceding readout cache and RUN a private output directory. Use a disposable checkout when regenerating membership metadata.

```bash
mkdir -p "$RUN"
study=experiments.conditional_response
common=(--weights "$WEIGHTS" --config "$CONFIG" --data "$PH8" --out "$RUN" --batch 8 --device cuda)
python -m "$study.retrospective" --cache "$ANCHOR" --out "$RUN/retrospective.json"
python -m "$study.cohort" --private "$PRIVATE" --matched "$MATCHED" --enumerator "$ENUMERATOR" --out "$RUN/fresh.npz"
python -m "$study.trajectories" "${common[@]}" --split train cal
python -m "$study.forecast" "$RUN"
cp "$RUN/frozen.json" "$src/frozen.json"
python -m "$study.evaluate" "${common[@]}"
python -m "$study.report" "$RUN/evaluation.json.gz" "$RUN/report.json"
python -m "$study.benchmark" "${common[@]}"
```

The versioned locks record digests, per-seed curves and calibration choices. The pairwise, direct and potential policies used seeds 107, 17 and 107 respectively. The 2,048 training and 256 calibration extractions took 129.5 seconds, nine neural fits plus linear controls 13.0 seconds, and all-arm evaluation 279.3 seconds. Timings use 12 randomized repetitions after warmup at batch eight, including CPU readback. The measured learned solver calls extra diagnostic mask construction. The first batch matched live deployment. The short policy costs 12⅔ macros of backbone work, width two at the fork, serial parent depth 12 plus one probe update when executed before the parent. The independent selector costs the same backbone work with an 8⅓-macro longest path. These are engineering measurements under the recorded implementation. Peak device allocation was not instrumented for this study. No Isambard job was submitted.
