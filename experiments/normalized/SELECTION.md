# Stage A3 scorer proposal

These controls were fixed before training in the [second lock](A3_TRAIN.md) following [the solver protocol](LOCK.md). The scientific question is whether spatial context beyond local patches improves reference exact match when the generator, supervision and answer choices stay fixed.

## Compare the same 24 answers

[Selection code](selection.py) accepts the [contrast audit](contrast.py) format. Use eight starts with readings at steps 42, 84 and 168. Grids have axes layout, start, time and position. Energies have the same first three axes. All arms receive the same input maze and aligned raw outputs.

| Scorer | Information used before scoring a grid | Parameters | Dense projection MACs per grid |
| --- | --- | ---: | ---: |
| Full | Unchanged [private Reader](../answer_archive/reader.py). Symbol distributions over 1×1, 3×3 and 7×7 neighborhoods, a 3×3 stem and three spatial residual blocks | 44,260 | 37,859,280 |
| Local | Site symbol, global symbol fractions and the fraction for that site's symbol. One 3×3 stem and three pointwise residual blocks | 44,644 | 37,859,280 |
| Scalar | Histogram of aligned input and candidate token pairs over all positions | 2,312 | 2,256 |

Each arm also sees the clock, energy and per-symbol difference between output and input counts. The scalar histogram reveals how many tokens changed from each class to each other class. It can exploit length and preservation shortcuts. Full and local both pool mean, minimum and maximum patch features over the entire grid. The local model can therefore detect isolated defects and use global statistics. The comparison tests the value of additional spatial structure as a package. It cannot identify a particular kernel's effect.

Each local block expands 32 channels to 160 then returns to 32. This matches the multiply-accumulates in a 3×3 and 1×1 pair at width 32. The expanded biases add 384 parameters across three blocks, about 0.87%. All parameters participate in the forward pass. The table counts only dense linear and convolutional products. Wider activations, pooling, histogram construction, deduplication and data movement can affect runtime. Measure synchronized end-to-end throughput, peak memory and actual fit cost for each arm. The scalar arm tests shortcuts at much lower cost.

## Decision and supervision

```python
model = Selector("local")  # also "full" and "scalar"
decision = model(inputs, grids, energies)
answer, start, clock_index = choose(decision, grids)
loss, components = exact_loss(decision, grids, training_reference)  # training only
```

The shared decision enumerates time first, then start. Identical whole grids retain the lowest-energy occurrence, with earliest occurrence breaking a tie. The highest surviving score wins, earliest on ties. The initial head prefers low energy. For the energy-free variant omit energy and use the same constant in both scoring and duplicate handling. Whole-answer voting counts all occurrences, resolving tied counts by energy then order. Every selection returns an existing grid.

Use only complete equality with the training reference in the inherited binary, pairwise and positive-mass losses. The latter two terms require mixed panels. The training-only audit selected equal weight on ten solver snapshots. The second lock records the optimizer, initialization seeds, identical draw schedule, validation policy and update limit. Compare full against local as the primary pair. Report scalar, energy and vote alongside it. If scalar matches full, the evidence for requiring spatial reasoning is weak. If correct candidates are scarce, separate generation failures from ranking failures via availability and missed opportunities. Only the predeclared paired test can support the primary claim.

Run `python -m pytest -q experiments/normalized/test_selection.py` for alignment, local receptive field, score isolation, duplicate handling, parameter use and operation counts.
