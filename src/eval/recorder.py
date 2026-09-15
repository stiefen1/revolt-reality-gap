"""
Episode recorder for TrajTrackingEnv.

Collects, once per environment step, everything needed to explain the vessel's motion afterwards:
true state, EKF estimate and covariance, raw measurements, wind and current (nominal and actual),
the generalized-force decomposition, policy action, actuator command, fault vector, target waypoints,
reward terms and task metrics. Saved as one ``.npz`` per episode (no display, no extra dependencies),
so it runs unchanged on IDUN and locally. The viewer (pygame) and the evaluator both read these files.

Usage:
    rec = EpisodeRecorder(env, meta={"model": "...", "scenario": "..."})
    obs, info = env.reset(seed=...)
    rec.start()
    ...
    obs, r, term, trunc, info = env.step(action)
    rec.step(action, r, info)
    ...
    rec.save("runs/eval/.../episode_003.npz")
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from python_vehicle_simulator.vehicles.revolt3 import RevoltParameters3DOF, RevoltThrusterParameters
from src.eval.forces import decompose_forces

FORCE_KEYS = ("thrust_0", "thrust_1", "thrust_2", "thrust", "wind", "current", "damping", "coriolis")
NOMINAL_PARAM_KEYS = ("m", "mp", "volume", "volume_iz", "cx", "cy", "cn", "proj_area_f", "proj_area_l",
                      "Xudot", "Yvdot", "Yrdot", "Nvdot", "Xu", "Yv", "Yr", "Nv", "Nr")


def _param_table(vessel_params: RevoltParameters3DOF, actuators_params: RevoltThrusterParameters) -> Dict[str, Any]:
    """Episode parameters next to their nominal values, for the parameter panel and for DR bookkeeping."""
    nominal_v, nominal_a = RevoltParameters3DOF(), RevoltThrusterParameters()
    out: Dict[str, Any] = {}
    for k in NOMINAL_PARAM_KEYS:
        out[k] = {"value": float(getattr(vessel_params, k)), "nominal": float(getattr(nominal_v, k))}
    for k in ("T_n", "T_a", "k_pos"):
        out[k] = {"value": np.asarray(getattr(actuators_params, k), float).tolist(),
                  "nominal": np.asarray(getattr(nominal_a, k), float).tolist()}
    out["rg"] = {"value": np.asarray(vessel_params.rg, float).tolist(), "nominal": np.asarray(nominal_v.rg, float).tolist()}
    return out


class EpisodeRecorder:
    def __init__(self, env, meta: Optional[Dict[str, Any]] = None):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.meta: Dict[str, Any] = dict(meta or {})
        self._rows: Dict[str, List[Any]] = {}
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Call right after env.reset(). Captures per-episode data and the initial state."""
        e = self.env
        self._rows = {}
        self._started = True
        self.meta.update({
            "episode_seed": int(e.episode_seed),
            "dt": float(e.dt), "action_repeat": int(e.action_repeat), "max_steps": int(e.max_steps),
            "n_active_thrusters": int(e.n_active_thrusters), "dp_mode": bool(e.dp_mode),
            "fault_params": np.asarray(e.fault_params, float).tolist(),
            "wind_nominal": {"beta": float(e.wind._beta_0), "norm": float(e.wind._norm_0)},
            "current_nominal": {"beta": float(e.current._beta_0), "norm": float(e.current._norm_0)},
            "params": _param_table(e.own_vessel.vessel_params, e.own_vessel.actuator_params),
            "reward_params": dict(e.reward_params),
            # geometry for the viewer: hull outline and thruster positions in the body frame (x forward, y starboard)
            "hull_body_xy": np.asarray(e.own_vessel.initial_geometry, float)[:2].T.tolist(),
            "thruster_body_xy": np.asarray(e.own_vessel.actuator_params.xy, float).tolist(),
            "thrust_f_max": np.asarray(e.own_vessel.actuator_params.f_max, float).tolist(),
        })
        self.path_waypoints = np.asarray(e.path.waypoints, float)[:, :2]
        self._append(action=np.full(2 * e.n_active_thrusters, np.nan), reward=np.nan, info=e._get_info())

    def step(self, action, reward: float, info: Dict[str, Any]) -> None:
        assert self._started, "call start() after env.reset()"
        self._append(action=np.asarray(action, float), reward=float(reward), info=info)

    # ------------------------------------------------------------------ data
    def _append(self, action, reward, info) -> None:
        e = self.env
        s = np.asarray(e.own_vessel.states, float)
        nav = e.own_vessel.navigation
        est = nav.state_estimator
        x_hat = np.asarray(est.x, float).ravel()
        P = np.asarray(est.P, float)
        idx = [0, 1, 5]
        forces = decompose_forces(s, e.wind, e.current, e.own_vessel.vessel_params, e.own_vessel.actuator_params,
                                  theta=e.fault_params, dp_mode=e.dp_mode)
        meas = nav.prev.get("measurements") if isinstance(nav.prev, dict) else None
        targets = np.asarray(e.get_target_wpts(), float)[:, :2]
        rp = e.reward_params
        d, se, p = info["cross_track_error"], info["speed_error"], info["power"]
        row = {
            "t": e._step * e.action_repeat * e.dt,
            "states": s,
            "x_hat": x_hat,
            "P_pos_yaw": P[np.ix_(idx, idx)].ravel(),
            "measurements": np.full(9, np.nan) if meas is None else np.asarray(meas, float),
            "wind_actual": np.array([e.wind.beta, e.wind.norm], float),
            "current_actual": np.array([e.current.beta, e.current.norm], float),
            "action": action,
            "command": (np.full(6, np.nan) if np.isnan(action).any()
                        else e.map_action_to_command(action, n_active_thrusters=e.n_active_thrusters)),
            "targets": targets.ravel(),
            "reward": reward,
            "reward_path": rp["mu_path"] * np.exp(-d * rp["lambda_path"]),
            "reward_speed": rp["mu_speed"] * np.exp(-se * rp["lambda_speed"]),
            "reward_power": rp["mu_power"] * np.exp(-p * rp["lambda_power"]),
        }
        for k in FORCE_KEYS:
            row[f"force_{k}"] = forces[k]
        row["nu_dot"] = forces["nu_dot"]
        for k, v in info.items():
            if k != "episode_seed":
                row[f"info_{k}"] = float(v)
        for k, v in row.items():
            self._rows.setdefault(k, []).append(v)

    # ------------------------------------------------------------------ output
    def to_dict(self) -> Dict[str, np.ndarray]:
        out = {k: np.asarray(v) for k, v in self._rows.items()}
        out["path_waypoints"] = self.path_waypoints
        out["meta_json"] = np.array(json.dumps(self.meta, default=_json_default))
        return out

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.to_dict())
        return path

    @staticmethod
    def load(path) -> Dict[str, Any]:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        data["meta"] = json.loads(str(data.pop("meta_json")))
        return data


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")
