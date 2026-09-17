# Evaluation suites

Each file defines a list of scenarios. A scenario fixes the operational domain (no randomization),
so every controller is measured on exactly the same conditions. Seeds start at `base_seed`, far
from anything used in training, and are deterministic and **paired**: `seed = base_seed + episode`, the same
for every scenario in the suite, so sweep values are compared on the same path, weather draw and start.

Override keys are dotted paths into the environment config. If the key points to a `{min, max}`
node in the base config, a scalar value sets both bounds (i.e. fixes it); nested keys such as
`ornstein_uhlenbeck` are kept.

Run: `python -m scripts.evaluate --model <zip> --suite nominal`
     `python -m scripts.evaluate --controller nmpc --suite propeller_fault`

Evaluation starts the vessel at rest on the path (`--start rest`, default) and computes the tracking metrics after a
30 s settling window (`--settle`); `recovery_cte_max` and `*_full` keep the transient. Ten episodes per scenario.

`selection` is for choosing between models/hyperparameters. `holdout` uses different parameter values and a
combined scenario; it is reported once, at the end, and must not be used for selection.
