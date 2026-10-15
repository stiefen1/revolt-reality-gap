from python_vehicle_simulator.lib.path import PWLPath
from python_vehicle_simulator.lib.weather import Current, Wind

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
import numpy as np


class ISafetyFilter(ABC):
    """Maps a (possibly unsafe) RL command to a safe one. Called at each RL decision step."""

    def setup(self, dt: float, dp_mode: bool) -> None:
        """dt: time between two calls (RL decision period)."""
        pass

    def reset(self) -> None:
        pass

    @abstractmethod
    def __call__(self, u_rl: np.ndarray, states: np.ndarray, path: PWLPath, V_des: float,
                 current: Optional[Current] = None, wind: Optional[Wind] = None) -> Tuple[np.ndarray, Dict]:
        """Returns the safe command and an info dict (at least {'u_rl', 'intervened'})."""