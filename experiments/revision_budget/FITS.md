# Four longer fits before fresh scoring

At 05:02 UTC on 21 December 2026 both training jobs had finished and no budget evaluation had been submitted. Jobs 9732044 and 9732732 used 847 and 895 GPU seconds respectively, including both preflights. The [full training audit](evidence/training.json) has SHA-256 `997a79b7fcc214c0294d73630bfd5e2e12dbed0b7bd91ec38c734bb3a3f24ded`. Both seeds matched the original first 8,000 draws of batches and both arms matched through 16,000. The original and extended learning rate schedules differ.

| New valid drafts on 128 selected failures of four starts | Original 8k | Extended at 8k | Extended at 12k | Extended at 16k |
| --- | ---: | ---: | ---: | ---: |
| 17 paired | 49 | 53 | 62 | 62 |
| 17 private | 51 | 56 | 62 | 65 |
| 53 paired | 31 | 41 | 46 | 47 |
| 53 private | 40 | 44 | 50 | 52 |

These counts measure panels containing a new valid draft. They were recorded on previously examined reserved rows after four initial guesses, with deliberate overrepresentation of failures. The natural development slice has very few failures. It does not show comparable progress. Only [the locked evaluation](EVALUATION.md) measures the change in returned answers after eight original guesses on a representative new sample. All four final weights are eligible without selection.
