# Evaluation suites

Each file defines a list of scenarios. A scenario fixes the operational domain (no randomization),
so every controller is measured on exactly the same conditions. Seeds start at `base_seed`, far
from anything used in training, and are deterministic: `seed = base_seed + 1000*scenario_index + episode`.

Override keys are dotted paths into the environment config. If the key points to a `{min, max}`
node in the base config, a scalar value sets both bounds (i.e. fixes it); nested keys such as
`ornstein_uhlenbeck` are kept.

Run: `python -m scripts.evaluate --model <zip> --suite nominal`
     `python -m scripts.evaluate --controller nmpc --suite propeller_fault`

`selection` is for choosing between models/hyperparameters. `holdout` is reported once, at the end,
and must not be used for selection.
