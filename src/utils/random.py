"""Utilities for RNG control and simple sampling helpers."""

import random, numpy as np, torch

from typing import Optional, List


def set_seed(seed: Optional[int]) -> None:
    """Set random seeds and backend reproducibility/performance flags."""
    random.seed(seed)
    np.random.seed(seed)

def sample_clipped_value(rng: np.random.Generator, spec: dict) -> float | List[float]:
    """
    Sample a value from a config-like mapping and clip to [min, max].

    Uses clipped Gaussian if both mean and std are provided, otherwise uniform.
    """

    lo = np.asarray(spec["min"], dtype=float)
    hi = np.asarray(spec["max"], dtype=float)
    if "mean" in spec and "std" in spec:
        mean, std = np.asarray(spec["mean"], dtype=float).reshape(-1), np.diag(np.atleast_1d(np.asarray(spec["std"], dtype=float)))
        sampled = rng.multivariate_normal(mean, std)
    else:
        sampled = rng.uniform(lo, hi)

    return np.clip(sampled, lo, hi).squeeze().tolist()
