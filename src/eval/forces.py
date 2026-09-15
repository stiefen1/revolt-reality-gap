"""
Generalized-force decomposition of the ReVolt 3-DOF model, computed from a state.

Mirrors the formulas in ``ReVolt3.__dynamics__`` and ``ReVolt3Dynamics.continuous_time_dynamics``
without touching them, so a recorded episode can show *why* the vessel accelerated the way it did.
All forces are in the body frame: [surge N, sway N, yaw N·m].

    M nu_dot = tau_thrust + tau_wind + tau_current + tau_damping + tau_coriolis
"""

from typing import Dict, Optional

import numpy as np
import numpy.typing as npt

from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.vehicles.revolt3 import RevoltParameters3DOF, RevoltThrusterParameters


def thrust_allocation(actuators_params: RevoltThrusterParameters, azimuth: npt.NDArray) -> npt.NDArray:
    """Numpy version of ``RevoltThrusterParameters.Alpha``: column i maps thruster i's force to [X, Y, N]."""
    xy = actuators_params.xy
    cols = []
    for i in range(3):
        a = azimuth[i]
        cols.append([np.cos(a), np.sin(a), xy[i, 0] * np.sin(a) - xy[i, 1] * np.cos(a)])
    return np.array(cols).T  # (3, 3)


def decompose_forces(
        states: npt.NDArray,
        wind: Wind,
        current: Current,
        vessel_params: RevoltParameters3DOF,
        actuators_params: RevoltThrusterParameters,
        theta: Optional[npt.NDArray] = None,
        dp_mode: bool = False,
) -> Dict[str, npt.NDArray]:
    """
    Split the generalized force acting on the hull into its physical contributions.

    Returns a dict with (3,) arrays: ``thrust_0..2`` (per thruster), ``thrust`` (sum), ``wind``, ``current``,
    ``damping``, ``coriolis``, ``total``, plus ``nu_dot`` = Minv @ total.
    """
    states = np.asarray(states, float)
    yaw = states[5]
    nu = states[[6, 7, 11]]
    azimuth, prop_speed = states[12:15], states[15:18]
    theta = np.ones(6) if theta is None else np.asarray(theta, float)
    dp_mask = np.array([1.0, 1.0, 1.0 if dp_mode else 0.0])

    # Thrusters (same as continuous_time_dynamics)
    effectiveness = theta[3:6] * dp_mask
    f = effectiveness * actuators_params.k_pos * prop_speed * np.abs(prop_speed)
    alpha = thrust_allocation(actuators_params, azimuth)
    thrust_i = [alpha[:, i] * f[i] for i in range(3)]

    # Wind (same as __dynamics__)
    u_rw, v_rw = wind.u(yaw) - nu[0], wind.v(yaw) - nu[1]
    gamma_w = wind.gamma_w(yaw)
    tau_coeff = 0.5 * wind.get_air_density() * (u_rw ** 2 + v_rw ** 2)
    tau_wind = np.array([
        tau_coeff * (-vessel_params.cx * np.cos(gamma_w)) * vessel_params.proj_area_f,
        tau_coeff * (vessel_params.cy * np.sin(gamma_w)) * vessel_params.proj_area_l,
        tau_coeff * (vessel_params.cn * np.sin(2 * gamma_w)) * vessel_params.proj_area_l * vessel_params.loa,
    ])

    # Current: Coriolis correction to relative velocity + damping of the current itself
    v_c = np.array([current.u(yaw), current.v(yaw), 0.0])
    CA = vessel_params.CA
    tau_current = (CA(nu) @ nu - CA(nu - v_c) @ (nu - v_c)) + vessel_params.D @ v_c

    tau_damping = -vessel_params.D @ nu
    tau_coriolis = -(CA(nu) + vessel_params.CRB(nu)) @ nu

    total = sum(thrust_i) + tau_wind + tau_current + tau_damping + tau_coriolis
    return {
        "thrust_0": thrust_i[0], "thrust_1": thrust_i[1], "thrust_2": thrust_i[2],
        "thrust": sum(thrust_i),
        "wind": tau_wind,
        "current": tau_current,
        "damping": tau_damping,
        "coriolis": tau_coriolis,
        "total": total,
        "nu_dot": vessel_params.Minv @ total,
    }
