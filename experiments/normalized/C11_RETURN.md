# Read C11 before designing the next training

26 December 2026 · [Protocol](C11_LOCK.md) · [Design and run record](C11_RUN.md) · [Research priorities](../../docs/parallel_hypotheses/RESEARCH.md)

**Access pause.** The [stored snapshot](evidence/c11.json) was taken at 13:52:38 UTC on 23 December. It documents training in progress then. Neither the final state nor a test score is known. The operator expects access on 5 January 2027. Nothing here schedules a job.

## 1. Gather the minimum evidence when logins resume

Use the existing normalized project directory containing `c11/requests.txt`. Run the existing standard-library [snapshot](c11_snapshot.py) there. It reads Slurm accounting and hashes the large artifacts in place. The four training IDs in scoring order are 9914526, 9914528, 9914529 and 9914524. The evaluation is 9915119. Use a fresh private destination outside the checkout. The following commands run from the local repository root, with `PH_NORMALIZED` set to the absolute normalized directory on Isambard.

```sh
set -eu
umask 077
host=u6aag.aip2.isambard
remote=${PH_NORMALIZED:?Set the normalized Isambard project path}
stage=$(mktemp -d)
ssh "$host" "cd '$remote' && test -r c11/requests.txt && python3 -" \
  < experiments/normalized/c11_snapshot.py > "$stage/c11.json"
python -c 'from pathlib import Path
import sys
from experiments.normalized.c11_review import ledger, read
ledger(read(Path(sys.argv[1])))' "$stage/c11.json"
for file in receipts.sha256 sealed.json aggregate.json outcomes.npz
do
  scp "$host:$remote/c11/jobs/9915119/$file" "$stage/$file"
done
python -m experiments.normalized.c11_review "$stage" > "$stage/review.json"
cat "$stage/review.json"
```

Run as a script or in a subshell so an error stops the sequence. No weights, predictions or test answers need to move. The outcome arrays contain per-slot grade flags and reader indices. Keep them private.

## 2. Establish what completed

The [local check](c11_review.py) uses Python and NumPy. It binds the four original exports and their audit and trace digests to the seal, checks the exact nine bank receipts, deployment order, clocks and donor swaps, and recomputes the [locked statistics](c11_stats.py). The fingerprints of every original and both partner controls must match the [C9 archive](evidence/c9_matched.json), including the exact position picked by the local reader. These fingerprints verify grades and choices. The remote scorer separately checks grid identities. The local code does not regrade grids or independently establish how Slurm ran a job.

* **HOLD or missing accounting.** Inspect the individual ledger entries. Keep the last published records intact. Missing accounting, changed PRNG streams, a partial bank set and failure of a scientific prediction are different events. If accounting has expired, preserve the receipts and recover independent job evidence. Do not mark the original run verified by editing the JSON.
* **Interrupted job.** Preserve its request and logs. Inspect the last valid checkpoint, its original source and remaining work before deciding on a resume. A replacement gets a new ID and a documented lineage check. The original reviewer deliberately accepts only the original five requests.
* **REPLAYED.** The statistics were reproduced. Both positive and negative outcomes can pass this check. Store only reviewed summaries and digests in Git. Refresh the run ledger, results table and build timestamp together. Add a dedicated C11 result table before changing the notebook headline. The current generator displays status only.

If two reports disagree, inspect the source manifests and the NumPy version in the seal. Preserve both artifacts. Avoid picking whichever result is favorable.

## 3. Read the decision in order

1. **Coverage.** Peer Team versus ordinary eight starts. Require a positive strict availability change for seeds 17, 53 and 107 individually and a pooled paired 95% lower limit above zero. The test is conditional on one generator fit. Report rescues, losses, sole successes lost and actual denominators.
2. **Returns.** Apply the same rule to the frozen local reader's strict returns. A system claim needs both. Show the strict retrieval rate and how ranking changed where both sets had a solution. Report exact separately for the paper comparisons.
3. **Attribution.** Peer Team versus Peer isolates the group objective under donor access. Solo Team removes donor access. Swap feeds Peer Team the next draw's donors for the same maze. Report how many donor grids and final grids differ. Follow the original two-comparison rule for a claim about the particular donor attempts. See [the swap limitation](C9_MATCHED.md#what-c11-can-distinguish).
4. **Cost.** Each live policy uses 8 × 42 steps, 84 serial and 336 total, plus guidance and reader costs. Report measured batch-16 GH200 time. Swap and Half have no standalone live timing. Keep teacher training, generator training and deployed storage separate.
5. **Scope.** The teacher-701 warm-up dominated the pooled training gains. Check other folds and all deployed solvers before interpreting transfer. No changing the primary variant or training horizon after seeing scores.

Before any later submission, inspect the actual queue including pending requests. At most five jobs at once. A single job exceeding ten GPU-hours requires fresh authorization. Use Isambard for all training.

## Offline checks

From the repository root with NumPy and pytest installed, run the following small checks. The snapshot tests also import the training module and require its PyTorch dependencies.

```sh
python -m pytest -q experiments/normalized/test_c9_matched.py \
  experiments/normalized/test_c11_review.py experiments/normalized/test_c11_stats.py
python -m experiments.normalized.c11_review experiments/normalized/evidence
```

The second command is a negative check against the pre-break snapshot. It should exit 2 with HOLD until the snapshot changes. The [input digest list](evidence/inputs.sha256) reproduces the `inputs.txt` hash in both C11 manifests. It contains relative names and digests only.
