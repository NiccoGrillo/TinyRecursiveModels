# Adaptive Karel CPU audit

The audit uses an external clone of [Bunel et al.'s emulator](https://github.com/bunelr/GandRL_for_NPS/tree/5ff32d9e179d52e1353ff0b9a5c11f948c9ad188) and a JSON Lines file from the [pinned validation mirror](https://huggingface.co/datasets/akdo00001/dataset_Karel/tree/86ec5251bf3956d598c6e34c4b1b996de3d9e8d8). Keep those inputs outside this repository. The shim supplies Python 3 range to the legacy emulator and uses its published compact world parser. The runner checks the input file hash, emulator revision and clean checkout. All 1,536 reference input-output pairs for the selected parents replayed exactly.

Run from the repository root in the project's CPU environment.

```bash
OMP_NUM_THREADS=1 python -m experiments.adaptive_karel.audit \
  --data /path/to/val.json --emulator /path/to/GandRL_for_NPS \
  --out /path/to/bank.json
OMP_NUM_THREADS=1 python -m experiments.adaptive_karel.audit \
  --data /path/to/val.json --emulator /path/to/GandRL_for_NPS \
  --out /path/to/edited.json --expand
```

The protocol and follow-up fix the data, proposal rules, observation interfaces and gate. The lightweight archives contain per-parent measurements and identifiers. They omit executable task data and output grids. Expected accuracy averages over distinct candidate behaviors. Measured exact uses each archived reference output on a sequestered final grid. Coverage of that grid and coverage of the full behavior signature are separate columns.

Read the paper notebook for results and the interpretation of the independent review. Observing a crash is part of the primary protocol. The optional probe pool sensitivity check measures the consequences of choosing only target-specific archived inputs or only independent donor inputs.
