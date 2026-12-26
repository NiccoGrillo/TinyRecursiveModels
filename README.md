# Parallel hypotheses in recurrent reasoning

Can a single solver learn to recover the solutions that another independently trained solver would find? We study how a model **generates** candidates, **allocates** further steps and **chooses** one answer. The current benchmark is Maze-Hard. Sudoku provides a second test of the underlying idea.

**26 December 2026** · [Three-page working paper](experiments/submission/paper.pdf) · [Research priorities](docs/parallel_hypotheses/RESEARCH.md) · [Results and definitions](docs/parallel_hypotheses/README.md)

## The most useful comparison

Each Energy-Based Reasoner (EBR) trained for 50,000 updates on 1,000 Maze-Hard training mazes. We gave it eight attempts at 42 steps on each of 1,000 test mazes. We then changed only which trained weights handled the last four attempts. The original solver's local reader chose a grid. Strict success accepts any shortest route that preserves every other cell.

| Source of the eight attempts | At least one strict solution | Reader returned a strict solution |
|---|---:|---:|
| One EBR, eight independent starts | 96.00% | 94.86% |
| Two EBRs, four starts each | 97.64% | 96.13% |

[Matched results](experiments/normalized/C9_MATCHED.md) · Three fits, three draws, all six ordered pairs. Both systems used 336 solver steps and ran two successive groups of four. The second system doubles solver training and storage. The public test has been inspected repeatedly.

To reproduce the main comparisons and intervals from anonymous count totals, run `python -m experiments.normalized.c9_recount` at the repository root with NumPy installed. This works offline without model weights.

## Where to resume

[C11](experiments/normalized/C11_LOCK.md) asks if a small learned component can contribute missing solutions beside a frozen EBR. Its final results remain unverified. Start with the [read-only return procedure](experiments/normalized/C11_RETURN.md). The [measurement guide](experiments/normalized/README.md) contains protocols and run records. [Research log](docs/parallel_hypotheses/STATUS.md) records checks in date order.

This branch builds on the [official TRM implementation](README_UPSTREAM.md) from [SamsungSAILMontreal](https://github.com/SamsungSAILMontreal/TinyRecursiveModels). We retain the [MIT license](LICENSE), [November decision-stability project](README_STABILITY.md) and [earlier studies](docs/parallel_hypotheses/ARCHIVE.md). Their training plans and PDF notebooks are historical.
