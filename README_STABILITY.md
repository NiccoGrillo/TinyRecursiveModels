# TRM Decision Stability

November 2026 archive · [Current branch overview](README.md)

**Can a recurrent reasoner preserve a correct answer while continuing to compute?**

This project starts from [SamsungSAILMontreal/TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels), the official implementation of [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871). It studies whether changes to a reasoning state that leave the current output unchanged can affect future answer retention.

The working hypothesis is that useful internal computation and harmful future decision changes should be distinguished before imposing contraction on the whole latent state. This is a hypothesis to test, not a demonstrated improvement or a claim of publication novelty.

**Implementation branch · 24 November 2026.** The model learns residuals without hardcoded puzzle rules. Local calibration teaches geometry near answer embeddings. A signed score identifies incorrect candidates, and task loss trains recurrent corrections. The [CRAM checkpoint audit](docs/CRAM_REVIEW.md) motivates a matched-cost test of recovery from genuine errors against score-only search and cheap learned correctors. The training, paired evaluation and reporting pipeline is implemented. Start with the [Isambard training runbook](docs/RESIDUAL_TRAINING.md).

## Start here

**The [November 20 project guide (PDF)](docs/notebook/project_notebook.pdf) records the pre-implementation design.** The [training runbook](docs/RESIDUAL_TRAINING.md) gives current software status. Sections 2–3 explain the architecture and proposed learning recipe; Section 5 gives the decisive study. The attracting-answer-set alternative remains in Appendix B. The [previous 60-page notebook](docs/notebook/archive/project_notebook_v2_1.pdf) preserves the complete historical record. The [self-contained LaTeX source](docs/notebook/project_notebook.tex) works with XeLaTeX; [build instructions](docs/notebook/README.md) explain maintenance.

| File | Purpose |
| --- | --- |
| [Residual training](docs/RESIDUAL_TRAINING.md) | Hardware acceptance, development pilot, training matrix, checkpoint recovery and result tables |
| [AGENTS.md](AGENTS.md) | Context, commands, and scientific constraints for Codex |
| [Project](docs/PROJECT.md) | Research question, mathematics, and novelty boundaries |
| [Experiments](docs/EXPERIMENTS.md) | Runnable commands, metrics, and interpretation |
| [First checkpoint pilot](docs/PILOT.md) | Public weights, provenance, fixed CPU protocol, and reports |
| [Optional historical clock study](docs/NEXT_EXPERIMENT.md) | Frozen protocol, launch commands, interpretation and stopping criteria |
| [Research directions](docs/RESEARCH_DIRECTIONS.md) | Current architecture pointer and historical coupled-feedback deductions |
| [Resources](docs/RESOURCES.md) | Papers, code, and relevance |
| [Roadmap](docs/ROADMAP.md) | Next tasks, baselines, and decision gates |
| [Status](docs/STATUS.md) | Implemented, verified, and still untested |
| [Critic review](docs/CRITIC_REVIEW.md) | Objections incorporated and remaining risks |
| [Upstream README](README_UPSTREAM.md) | Original training recipes and attribution |

## CPU quickstart

Run from the repository root. Python 3.12 and PyTorch 2.7.0 CPU were used for verification.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experiments.txt
python -m pytest -q
python -m experiments.decision_stability.run \
  --smoke --out runs/smoke \
  --steps 8 --fork-steps 2 4 --horizon 4 --targeted --probe-horizon 2
python -m experiments.decision_stability.analyze runs/smoke
python -m experiments.decision_stability.report runs/smoke
```

The smoke test uses **random weights and two synthetic puzzles**. Its accuracy and perturbation effects are not research results. Output directories must be new. For trained weights, use the [checkpoint/data runbook](docs/EXPERIMENTS.md). No checkpoint or benchmark data is bundled, and no full training run has been performed for this project.

## Historical experiments and the residual operator

1. Extend a frozen TRM at a fixed recursion phase, logging retention, recovery, rule validity, margins, Q output, and latent changes.
2. At predetermined times, fork the same state and perturb only `z_L`. Assert identical immediate logits; compare clean, random ±, and optional future-margin gradient ± continuations.
3. Save JSONL records, reproducibility manifests, and independently recomputable summaries; generate readable Markdown/CSV reports with per-fork puzzle-paired uncertainty.
4. Fork the identical native full state into L=6/L=12 schedules with equal block budgets; distinguish intermediate excursions from native macro-output failures, and report paired exact binary-effect bounds.

Gradient arms are **offline sensitivity attacks** with extra compute. They are not a stopping policy, a validated predictor of spontaneous errors, or evidence of the cause of native failures.

For the optional historical clock study, reuse pilot inputs, run `.venv/bin/python scripts/fetch_attention_checkpoint.py`, then `bash scripts/run_clock_study.sh` on a GPU host with CUDA PyTorch. The [runbook](docs/NEXT_EXPERIMENT.md#checkpoints-and-launch) documents paths and overrides. The full 1,024-puzzle study has not been executed in this workspace; CPU-only implementation checks and strict attention-checkpoint compatibility have passed.

The separate `experiments/residual_reasoning/operators.py` prototype implements bounded low-rank residual mixing and its differentiable VJP. `tests/residual_reasoning/test_operators.py` checks exact counterexamples, metric bounds and training derivatives. These are mathematical/software checks, not a trained-model experiment.

The historical diagnostics live in `experiments/decision_stability/`. The new trainer lives in `experiments/residual_reasoning/` and has its own configs under `config/residual/`. One macro-step uses `H_cycles*(L_cycles+1)*L_layers` block evaluations: **42** at the original Sudoku settings. Probe and branch costs are logged separately.

## Upstream and licence

Base: [`c01103738605ba39d1430519b1ee0c62f4c707f8`](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/commit/c01103738605ba39d1430519b1ee0c62f4c707f8). Original Git history, [MIT licence](LICENSE), and [README](README_UPSTREAM.md) are preserved. Cite TRM and relevant prior work. These additions do not imply endorsement by upstream authors.
