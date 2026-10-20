from python_vehicle_simulator.lib.path import PWLPath
from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.vehicles.revolt3 import RevoltParameters3DOF

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
import numpy as np


def vessel_disturbance(x: np.ndarray, current: Optional[Current], wind: Optional[Wind],
                       vessel: RevoltParameters3DOF) -> np.ndarray:
    """Generalized wind and current forces in body frame, as in NMPCBase."""
    tau = np.zeros(3)
    psi = x[5]
    if wind is not None:
        u_rw, v_rw = wind.u(psi) - x[6], wind.v(psi) - x[7]
        gamma_w = wind.gamma_w(psi)
        q = 0.5 * wind.get_air_density() * (u_rw**2 + v_rw**2)
        tau += q * np.array([
            -vessel.cx * np.cos(gamma_w) * vessel.proj_area_f,
            vessel.cy * np.sin(gamma_w) * vessel.proj_area_l,
            vessel.cn * np.sin(2 * gamma_w) * vessel.proj_area_l * vessel.loa,
        ])
    if current is not None:
        nu = np.take(x, [6, 7, 11])
        nu_r = nu - np.array([current.u(psi), current.v(psi), 0.0])
        tau += vessel.CA(nu) @ nu - vessel.CA(nu_r) @ nu_r + vessel.D @ (nu - nu_r)
    return np.asarray(tau, dtype=float).reshape(-1)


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