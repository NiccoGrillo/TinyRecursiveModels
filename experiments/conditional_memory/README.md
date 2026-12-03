# Conditional memory on whole Sudoku workloads

Each board supplies all clues and 16 visible signed queries. One budget covers the whole workload. This experiment trains a small first-pivot ranker over verified downstream outcomes and holds out complete Sudoku parents. Binary implications come from sound branch deductions. The solver exports signed certificates, which the independent enumerator checks against the unique solution. It does not consume the enumerated solution. The archive contains aggregate and per-query results, source hashes and frozen model weights.

Build and run from the repository root with the CPU experiment dependencies. The pinned raw prefix and earlier input archives are workspace research inputs. For the proof-by-cases exclusion, use a decompressed copy of experiments/proof_by_cases/results.json.gz.

```bash
c++ -std=c++17 -O3 experiments/conditional_memory/workload.cpp -o /tmp/conditional-memory
c++ -std=c++17 -O3 experiments/parallel_hypotheses_worlds/enumerate.cpp -o /tmp/enum-sudoku
c++ -std=c++17 -O2 experiments/conditional_memory/test_store.cpp -o /tmp/test-store
/tmp/test-store
python -m experiments.conditional_memory.audit \
  --source /path/to/ph5-source.part --solver /tmp/conditional-memory \
  --enumerator /tmp/enum-sudoku --training /path/to/matched/train.npz \
  --membership /path/to/matched/cohort.json --private /path/to/project-private-worlds \
  --prior-audit experiments/adaptive_clues/feasibility.json --proof-audit /path/to/proof-audit.json \
  --exclude /path/to/ph8-sudoku.npz /path/to/ph8b-fresh.npz /path/to/ph8c-clock.npz \
  --weights /tmp/conditional-weights.txt --out /tmp/conditional-memory.json
```

The runner locks its selected weights before final evaluation and reloads the C++ model on calibration. It also verifies that consecutive and interleaved runs with identical snapshots give the same answers. Relative work uses charged proxy ticks. Three separate randomized-order per-policy timings include full evaluation, parsing and process overhead on the same CPU. Offline intervention and exact-label checks are outside the timed deployment path.

See [protocol](PROTOCOL.md), [retrospective audit](DIAGNOSTICS.md) and [research notebook](../../docs/parallel_hypotheses/notebook.pdf).
