# Learn which mazes can benefit from more reasoning

The [prospective protocol](VALUE.md) freezes the prediction, comparisons, test
and decision criteria. The [data audit](evidence/fresh.json) covers the new
test layouts. This folder contains a launchable evaluation, forward-only CPU
fixtures and an analysis of independently recorded outcomes. A job receipt or
a passing unit test alone supplies no evidence about the scientific hypothesis.

## Estimator and controls

For each frozen reader, score the training archive twice. The short choice
uses its own isolated prefix with no later duplicate information. The long
choice sees the original eight attempts at all three times. Fit three small
probability models from early information. Multiply the estimated chance of
an early error by the conditional chance of recovery, then subtract the
estimated chance of losing a correct answer. The matched confidence rival
uses the first probability by itself. A monotone calibration of either raw
scalar priority would produce the same ordering, aside from ties. Both raw
rules are also tested live.

* [priority.py](priority.py) defines early observations, the regularized fits and the conditional gain calculation.
* [rollout.py](rollout.py) commits the four policies before any later solver state exists, sharing only identical continuations.
* [value.py](value.py) fits on the private archive, seals coefficients, runs separate timed policies, saves decisions, then grades.
* [report.py](report.py) independently verifies parameters, forecasts, stable sorting, sharing and outcome consistency before calculating paired intervals.

## Reproduce the inputs

From the repository root, let OLD point to the existing private input tree.
The [generator](../maze_transfer/GENERATOR.md) and two preceding wall-mask
audits are prerequisites. Use the existing decision subdirectory there.
Generate only a missing file. In particular do not replace archived inputs.

~~~bash
python -m experiments.decision_campaign.data "$OLD" "$OLD/decision/value.csv" \
  8053631 8192 "$PRIVATE/value.json" \
  --exclude decision/test.csv experiments/live_budget/evidence/fresh.json \
  --exclude decision/generation.csv experiments/paired_generation/evidence/fresh.json
cmp "$PRIVATE/value.json" experiments/marginal_value/evidence/fresh.json
~~~

The generator invocation for a missing input is the executable from
[maze_transfer](../maze_transfer/GENERATOR.md) with arguments 8053631, 8192
and the worker count. Preserve the audit order above. Data and checkpoints
stay private.

## Isambard package

Prepare a separate root with jobs, src, data, bank and readers subdirectories.
Start from the same verified data tree and image as [live_budget](../live_budget/PLAN.md).
In this root only, use decision/value.csv as data/test.csv. Recompute the file
list in data/source.sha256. Retain the original branch development table as
data/dev.csv and both continued EBR checkpoint directories. Keep the four
frozen readers and receipts in readers/9682669, with readers.sha256 at the
root covering the actual reader files. Copy the following private records
from the completed archive job to bank/9673365.

~~~text
summary.json
train_17.npz      train_53.npz
dev_17.npz        dev_53.npz
~~~

Use the flat live1 sources at src/value1, including live.py, adaptive.py,
their original dependencies, decision.slurm, PLAN.md, fresh.json and
validation.json. Add value.py, priority.py, rollout.py, VALUE.md, value.slurm
and queue_value.sh from this directory. Copy this study's evidence/fresh.json
to src/value1/value.json. Preserve live1's original fresh.json for provenance.
Regenerate hashes.txt covering the package with basenames. The analysis and
test files stay outside this flat package.

One foreground issuer starts each request only when a global slot is free.
From that root, using the existing PH_SIF, request the two independent
one-GPU jobs. Each job repeats the inexpensive archive fits so it requires no
checkpoint from the other job. The five-hour limit applies to each request.

~~~bash
bash src/value1/queue_value.sh value1 300 17
bash src/value1/queue_value.sh value1 300 53
~~~

For a single allocation with both deployments in sequence, use the additional
[wrapper](../decision_campaign/dualvalue.slurm) with the exact same value1
package. The ledger contains one entry with seed field `both`. Each fresh
process writes under `jobs/JOBID/SEED/JOBID`. Copy the same small files in
that structure when reproducing. The report charges the allocation once.

## Independent audit

Use an evidence folder holding the complete src/value_requests.txt ledger as
jobs.txt, including unsuccessful requests. Save the corresponding pipe-delimited
accounting output with a header as allocation.psv. Request job-level rows with
JobIDRaw, State, ExitCode, ElapsedRaw, TimelimitRaw and AllocTRES. For each
successful job retain environment.json, score.json, groups.npz, policy.json,
development.json and audit.json under jobs/JOBID. Keep raw grids outside the
repository. If the private selections.npz is also available, the report checks
it against the recorded pre-label digest and every corresponding compact field.

~~~bash
OMP_NUM_THREADS=1 python -m pytest -q experiments/marginal_value experiments/live_budget
python -m experiments.marginal_value.report --evidence "$PRIVATE/records" \
  --out "$PRIVATE/report.json"
~~~

The primary gain-minus-risk estimate concerns the actual grids selected after
live compact execution. Replay compares the same route masks against the
noncompact full-depth outputs. If the two disagree, report the discrepancy.
The report also gives the uniform routing expectation and the best possible
choice of exactly five continuations given the known full-size outcomes.
Those secondary quantities omit compact numerical changes. The test is
conditional on the existing reader fits and the two continued solvers.
