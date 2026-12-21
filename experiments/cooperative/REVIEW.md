# C3 scientific review

See the [locked protocol](LOCK.md) for the comparison and its limits.

* Energy calibration can change during training. A reader that sees those scores might prefer one solver without seeing better answers. Use an energy-free pointwise reader for all comparisons and report availability separately.
* Evaluate all layouts before slicing by the difficulty of the four frozen attempts. Conditioning on failures of trained arms would change the comparison group.
* The position shuffle uses only four phase classes. It preserves some long-range relationships. An observed loss measures sensitivity to partial disruption. A model trained with only marginal probabilities would be needed to isolate a benefit from intact records.
* Training feedback depends on each model's own proposals. This comparison concerns end-to-end systems trained under the same feedback rule. It cannot isolate a single inference operation.
* A performance gain over retries might come from training alone. Test sharing against independently trained private and single controls. A two-fit confidence interval quantifies uncertainty over layouts conditional on these weights.
