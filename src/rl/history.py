"""
Observation history ("frame stacking") for the trajectory-tracking environment.

A policy that only sees the current observation cannot tell which vessel it is driving: under domain
randomization it has to pick one driving style that works for every vessel in the range. Given the last k
observations (which contain velocities, azimuth angles and propeller speeds) it can in principle infer how the
vessel responds and adapt. `env.history_length: k` in the config switches this on; 1 (default) is the original
memoryless observation.

`make_flat_env` is the single place where the flattened environment is built, so training, evaluation and the
viewers always agree on the observation layout.
"""

from collections import deque
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np


class HistoryObservation(gym.ObservationWrapper):
    """Concatenate the last `k` flat observations, oldest first. At reset the history is filled with the first one."""

    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        assert k >= 1 and len(env.observation_space.shape) == 1, "wrap a flattened (1-D Box) observation"
        self.k = int(k)
        low = np.tile(env.observation_space.low, self.k)
        high = np.tile(env.observation_space.high, self.k)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=env.observation_space.dtype)
        self._frames: deque = deque(maxlen=self.k)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frames.clear()
        for _ in range(self.k):
            self._frames.append(obs)
        return self.observation(None), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(obs)
        return self.observation(None), reward, terminated, truncated, info

    def observation(self, observation):
        return np.concatenate(list(self._frames)).astype(self.observation_space.dtype)


def make_flat_env(cfg: Dict[str, Any], history_length: Optional[int] = None, **env_kwargs) -> gym.Env:
    """
    Flattened TrajTrackingEnv, with the last k observations stacked when k > 1.

    history_length: overrides `cfg["history_length"]` (used by the evaluator, which reads k from the trained
                    model's observation size so a model is always fed the layout it was trained on).
    """
    from src.rl.env import TrajTrackingEnv
    env = gym.wrappers.FlattenObservation(TrajTrackingEnv(cfg, **env_kwargs))
    k = int(history_length if history_length is not None else cfg.get("history_length", 1))
    return HistoryObservation(env, k) if k > 1 else env


def history_length_of_model(model, base_obs_dim: int) -> int:
    """How many stacked observations a trained model expects (1 for the original memoryless policies)."""
    dim = int(np.prod(model.observation_space.shape))
    if dim % base_obs_dim != 0:
        raise ValueError(f"model observation size {dim} is not a multiple of the environment's {base_obs_dim}")
    return dim // base_obs_dim
