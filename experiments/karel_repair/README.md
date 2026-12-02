# Full-input Karel repair audit

This bounded development audit contrasts edit rankings over one common frontier of unique child ASTs. It uses the same hash-pinned Karel validation mirror and external emulator checkout as [the adaptive probe audit](../adaptive_karel/README.md). The visible task is the first five archived demonstrations. Each policy selects one executable program before any held-out scoring. The reports contain derived outcomes and original GUIDs, without executable tasks or answer grids.

With the CPU experiment dependencies installed, run from the repository root.

```bash
OMP_NUM_THREADS=1 python -m experiments.karel_repair.audit \
  --data /path/to/val.json --emulator /path/to/GandRL_for_NPS \
  --out /path/to/repair.json
python -m pytest -q experiments/karel_repair
```

The candidate and trace run logs are rebuilt from the pinned source data. Runtime observation delegates every statement to the original simulator and checks output and tick parity across all traced initial candidates. A budget replay charges the complete visible cost of each attempted candidate and any same-context subtree probes. It can stop using the precomputed admission cost. This allows a fixed-work comparison and is not an online latency benchmark.

Inspect the [registered protocol](PROTOCOL.md) alongside the notebook and the lightweight results.
