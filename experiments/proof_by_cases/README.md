# Full-input proof-by-cases audit

Run from the repository root with the CPU experiment dependencies. The audit selects the same fresh parents from the hash-pinned raw prefix and the earlier experiment exclusions. Keep those data files outside the repository. The request stream for the Sudoku reasoner contains only each puzzle and public query-order keys. The independent reference enumerator receives the puzzle for certification. Chosen signed queries and returned certificates are checked against the unique original solution. The lightweight results archive contains the derived per-query outcomes and provenance.

```bash
c++ -O3 -std=c++17 experiments/proof_by_cases/sudoku.cpp -o /tmp/proof-cases-sudoku
c++ -O3 -std=c++17 experiments/parallel_hypotheses_worlds/enumerate.cpp -o /tmp/proof-cases-enumerator
python -m experiments.proof_by_cases.audit \
  --source /path/to/ph5-source.part --solver /tmp/proof-cases-sudoku \
  --enumerator /tmp/proof-cases-enumerator --training /path/to/matched/train.npz \
  --membership /path/to/matched/cohort.json --private /path/to/project-private-worlds \
  --prior-audit experiments/adaptive_clues/feasibility.json \
  --exclude /path/to/ph8-sudoku.npz /path/to/ph8b-fresh.npz /path/to/ph8c-clock.npz \
  --out /tmp/proof-cases.json
python -m pytest -q experiments/proof_by_cases
```

A policy certificate is a sound finite-domain deduction. A miss is an abstention. The independent symbolic solver verifies correctness and uniqueness. The best-pivot oracle evaluates all distinct one-split pivots retrospectively. Its charged cost describes one chosen propagation trail. The archived retrospective scan counts include the exhaustive work. Neither number is evidence of deployment latency. The theory and outcomes are in the [notebook](../../docs/parallel_hypotheses/notebook.pdf).
