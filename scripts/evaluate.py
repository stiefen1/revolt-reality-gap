"""
Evaluate a controller (trained policy or NMPC) on a fixed scenario suite and write per-episode metrics.

Runs headless (no display), identically on IDUN and locally. Output per suite:
    <out>/results.csv        one row per episode: scenario, seed, metrics
    <out>/summary.json       mean / std per scenario
    <out>/episodes/*.npz     full recordings (see src/eval/recorder.py) when --record is on (default)

Usage:
    python -m scripts.evaluate --model models/SAC/<run>/<name>.zip --suite nominal
    python -m scripts.evaluate --model ... --suite damping_sweep --episodes 1 --no-record
    python -m scripts.evaluate --controller nmpc --config configs/train_local.yaml --suite propeller_fault
"""

import argparse, warnings, copy, csv, json, os, time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Registry helpers (pure Python, no torch) -------------------------------------------------------

LOST_PATH_THRESHOLD_M = 5.0
RECOVERY_THRESHOLD_M = 1.0   # recovered = within this distance of the path ...
RECOVERY_HOLD_S = 10.0       # ... and staying there for at least this long


def load_suite(name_or_path: str) -> Dict[str, Any]:
    import yaml
    p = Path(name_or_path)
    if not p.exists():
        p = Path("configs/eval") / f"{name_or_path}.yaml"
    with open(p) as f:
        suite = yaml.safe_load(f)
    suite["_path"] = str(p)
    return suite


def set_fixed(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    """Set cfg[dotted] = value; if the target is a {min, max} node, fix both bounds to value."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    leaf = keys[-1]
    if isinstance(node.get(leaf), dict) and "min" in node[leaf] and "max" in node[leaf] and not isinstance(value, dict):
        node[leaf]["min"] = value
        node[leaf]["max"] = value
    else:
        node[leaf] = value


VESSEL_DR_GROUPS = ("hull", "HydrodynamicParameters", "actuators", "propeller_effectiveness")


def scenario_env_cfg(base_env_cfg: Dict[str, Any], scenario: Dict[str, Any]) -> Dict[str, Any]:
    """
    Env config for one scenario: the base (training) config with the vessel's domain-randomization ranges
    removed, then the scenario's overrides applied. Without the removal a DR-trained model would be evaluated
    on a randomized vessel even in the `nominal` suite (the training yaml next to the model keeps the ranges).
    Weather, target speed and sensor-noise ranges stay unless overridden: they are part of the task.
    """
    cfg = copy.deepcopy(base_env_cfg)
    vessel = cfg.get("odm", {}).get("vessel", {})
    for group in VESSEL_DR_GROUPS:
        vessel.pop(group, None)
    for k, v in (scenario.get("overrides") or {}).items():
        if k.startswith("env."):
            k = k[4:]
        set_fixed(cfg, k, v)
    return cfg


def episode_seed(base_seed: int, ep: int) -> int:
    """Episode `ep` uses the same seed in every scenario of a suite (paired design): the same path, weather
    draw and initial state are compared across sweep values, so a scenario difference is not an episode draw."""
    return int(base_seed) + int(ep)


def recovery_time(t1: np.ndarray, cte: np.ndarray, threshold: float = RECOVERY_THRESHOLD_M,
                  hold_s: float = RECOVERY_HOLD_S) -> float:
    """First time the cross-track error is within `threshold` and stays there for `hold_s` seconds; NaN if never.
    Measures how fast a controller gets back on the path from a bad start (use with --start random)."""
    inside = cte <= threshold
    step_s = float(t1[1] - t1[0]) if len(t1) > 1 else 1.0
    need = max(1, int(round(hold_s / step_s)))
    run = 0
    for k, ok in enumerate(inside):
        run = run + 1 if ok else 0
        if run >= need:
            return float(t1[k - need + 1])
    return float("nan")


def episode_metrics(rec_dict: Dict[str, np.ndarray], settle_s: float = 30.0) -> Dict[str, float]:
    """
    Per-episode metrics. Tracking metrics (cte_*, speed_err_rms, lost_path, time_to_lose_s, est_err_rms_m) are
    computed after a settling window of `settle_s` seconds so the initial transient (random start up to 1 m/s
    off the path) does not dominate them; `recovery_cte_max` is the largest cross-track error inside the window,
    `recovery_time_s` the time until the vessel is within 1 m of the path and stays there for 10 s, and `*_full`
    keep the whole-episode values. Energy and progress are over the whole episode.
    """
    t = rec_dict["t"]
    cte_all = rec_dict["info_cross_track_error"][1:]
    se_all = rec_dict["info_speed_error"][1:]
    power = rec_dict["info_power"][1:]
    prog = rec_dict["info_progress"]
    est_all = np.linalg.norm(rec_dict["states"][:, :2] - rec_dict["x_hat"][:, :2], axis=1)[1:]
    t1 = t[1:]
    after = t1 >= settle_s
    if not after.any():
        after = np.ones_like(t1, bool)
    cte, se, est = cte_all[after], se_all[after], est_all[after]
    lost = np.where(cte > LOST_PATH_THRESHOLD_M)[0]
    lost_full = np.where(cte_all > LOST_PATH_THRESHOLD_M)[0]
    step_s = float(t[1] - t[0]) if len(t) > 1 else 1.0
    return {
        "duration_s": float(t[-1]),
        "steps": int(len(cte_all)),
        "settle_s": float(settle_s),
        "return": float(np.nansum(rec_dict["reward"])),
        "cte_mean": float(cte.mean()), "cte_rms": float(np.sqrt(np.mean(cte ** 2))),
        "cte_p95": float(np.percentile(cte, 95)), "cte_max": float(cte.max()),
        "cte_rms_full": float(np.sqrt(np.mean(cte_all ** 2))), "cte_max_full": float(cte_all.max()),
        "recovery_cte_max": float(cte_all[~after].max()) if (~after).any() else float("nan"),
        "recovery_time_s": recovery_time(t1, cte_all),
        "speed_err_rms": float(np.sqrt(np.mean(se ** 2))),
        "energy": float(power.sum() * step_s),   # per-step power integrated over time (comparable across control periods)
        "progress_final": float(prog[-1]), "progress_m": float(rec_dict["info_progress_m"][-1]),
        "lost_path": bool(len(lost) > 0),
        "lost_path_full": bool(len(lost_full) > 0),
        "time_to_lose_s": float(t1[after][lost[0]]) if len(lost) else float("nan"),
        "est_err_rms_m": float(np.sqrt(np.mean(est ** 2))),
    }


# Controllers -------------------------------------------------------------------------------------

class PolicyController:
    name = "policy"

    def __init__(self, model_path: str):
        from stable_baselines3 import SAC, PPO
        try:
            self.model = SAC.load(model_path, device="cpu")
        except Exception:
            self.model = PPO.load(model_path, device="cpu")
        self.control_period_s = None  # set from env
        self.obs_dim = int(np.prod(self.model.observation_space.shape))   # tells the evaluator how much history to stack

    def reset(self, env) -> None:
        e = env.unwrapped
        self.control_period_s = e.dt * e.action_repeat

    def act(self, env, obs) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(action, float)


class NMPCController:
    """
    Runs the project's NMPC through the same Gymnasium env as the policy, so metrics are comparable.
    Re-solved every `control_period_s` (default 0.2 s, like scripts/nmpc_tracking.py) by running the env with a
    matching action_repeat; the episode keeps the same duration in seconds. Recorded as `control_period_s`.
    """
    name = "nmpc"

    def __init__(self, horizon: int = 30, singularity_weight: float = 1e-4, control_period_s: float = 0.2):
        self.horizon = horizon
        self.singularity_weight = singularity_weight
        self.requested_control_period_s = control_period_s
        self.ctrl = None
        self.guidance = None
        self.control_period_s = None

    def adapt_env_cfg(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Re-solve every `control_period_s` (default 0.2 s, as in scripts/nmpc_tracking.py) while keeping the
        episode duration in seconds unchanged."""
        dt = float(cfg["dt"])
        repeat = max(1, int(round(self.requested_control_period_s / dt)))
        duration_s = float(cfg["max_steps"]) * float(cfg["action_repeat"]) * dt
        cfg = dict(cfg)
        cfg["action_repeat"] = repeat
        cfg["max_steps"] = int(round(duration_s / (repeat * dt)))
        return cfg

    def reset(self, env) -> None:
        from src.vessel.nmpc import NMPCTrajectoryTrackerRevolt
        from src.vessel.guidance import TrajectoryTrackingGuidance
        e = env.unwrapped
        self.control_period_s = e.dt * e.action_repeat
        if self.ctrl is None or self.ctrl.dp_mode != e.dp_mode:
            self.ctrl = NMPCTrajectoryTrackerRevolt(self.horizon, e.dt, dp_mode=e.dp_mode,
                                                    singularity_weight=self.singularity_weight)
        self.ctrl.reset(np.zeros(6))
        self.guidance = TrajectoryTrackingGuidance(e.path, float(e.V_des[0]), e.dt, self.horizon)

    def act(self, env, obs) -> np.ndarray:
        e = env.unwrapped
        n = e.n_active_thrusters
        x_est = np.asarray(e.own_vessel.navigation.prev["states"], float)
        self.guidance.desired_speed = float(e.V_des[0])
        x_ref, _ = self.guidance.__get__(x_est, e.current, e.wind, [], [])
        u, _ = self.ctrl(x_ref, x_est, e.current, e.wind, [], [])
        u = np.asarray(u, float).ravel()
        a_lo, a_hi = e.azimuth_angles_range["min"], e.azimuth_angles_range["max"]
        s_lo, s_hi = e.thruster_speeds_range["min"], e.thruster_speeds_range["max"]
        action = np.concatenate([
            (u[0:n] - (a_lo + a_hi) / 2) / ((a_hi - a_lo) / 2),
            (u[3:3 + n] - (s_lo + s_hi) / 2) / ((s_hi - s_lo) / 2),
        ])
        return np.clip(action, -1.0, 1.0)


# Main loop ---------------------------------------------------------------------------------------

def run_suite(controller, base_env_cfg: Dict[str, Any], suite: Dict[str, Any], out_dir: Path,
              episodes: Optional[int], max_steps: Optional[int], record: bool, meta: Dict[str, Any],
              start: str = "rest", settle_s: float = 30.0) -> List[Dict[str, Any]]:
    import gymnasium as gym
    from src.rl.history import make_flat_env
    from src.eval.recorder import EpisodeRecorder

    rows: List[Dict[str, Any]] = []
    n_eps = episodes or int(suite.get("episodes_per_scenario", 3))
    base_seed = int(suite.get("base_seed", 900000))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "episodes").mkdir(exist_ok=True)

    for si, scenario in enumerate(suite["scenarios"]):
        cfg = scenario_env_cfg(base_env_cfg, scenario)
        cfg["odm"]["vessel"]["initial_state"] = start
        if max_steps:
            cfg["max_steps"] = int(max_steps)
        if hasattr(controller, "adapt_env_cfg"):
            cfg = controller.adapt_env_cfg(cfg)
        theta = tuple(scenario.get("theta", (1.0,) * 6))
        env = make_flat_env(cfg, history_length=1, fault_params=theta)
        if getattr(controller, "obs_dim", None):      # a policy trained on stacked observations gets the same stack here
            k = controller.obs_dim // env.observation_space.shape[0]
            if k * env.observation_space.shape[0] != controller.obs_dim:
                raise ValueError(f"model expects {controller.obs_dim} observations, env gives {env.observation_space.shape[0]}")
            if k > 1:
                env.close(); env = make_flat_env(cfg, history_length=k, fault_params=theta)
        for ep in range(n_eps):
            seed = episode_seed(base_seed, ep)
            t0 = time.time()
            obs, info = env.reset(seed=seed)
            controller.reset(env)
            rec = EpisodeRecorder(env, meta=meta | {"suite": suite["name"], "scenario": scenario["name"],
                                                      "controller": controller.name, "sweep": scenario.get("sweep", {}),
                                                      "control_period_s": controller.control_period_s})
            rec.start()
            while True:
                action = controller.act(env, obs)
                obs, reward, terminated, truncated, info = env.step(action)
                rec.step(action, reward, info)
                if terminated or truncated:
                    break
            data = rec.to_dict()
            m = episode_metrics(data, settle_s=settle_s)
            row = {"suite": suite["name"], "scenario": scenario["name"], "episode": ep, "seed": seed,
                   "controller": controller.name, "control_period_s": controller.control_period_s, "start": start,
                   **{f"sweep_{k}": v for k, v in (scenario.get("sweep") or {}).items()},
                   **m, "wall_s": round(time.time() - t0, 1)}
            rows.append(row)
            if record:
                rec.save(out_dir / "episodes" / f"{scenario['name']}_ep{ep}_seed{seed}.npz")
            print(f"  {scenario['name']:>16s} ep{ep} seed={seed}: cte_rms={m['cte_rms']:.2f} m  max={m['cte_max']:.2f} m  "
                  f"progress={m['progress_m']:.0f} m  lost={m['lost_path']}  ({row['wall_s']} s)", flush=True)
        env.close()
    return rows


def write_outputs(rows: List[Dict[str, Any]], out_dir: Path, meta: Dict[str, Any]) -> None:
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    metric_keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ("episode", "seed", "control_period_s", "settle_s")
                   and not k.startswith("sweep_")]
    summary: Dict[str, Any] = {"meta": meta, "scenarios": {}}
    warnings.filterwarnings("ignore", message="Mean of empty slice")          # time_to_lose_s is NaN when never lost
    warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
    for scen in dict.fromkeys(r["scenario"] for r in rows):
        rs = [r for r in rows if r["scenario"] == scen]
        summary["scenarios"][scen] = {
            "n": len(rs),
            "sweep": {k[6:]: rs[0][k] for k in rs[0] if k.startswith("sweep_")},
            **{k: {"mean": float(np.nanmean([r[k] for r in rs])),
                   "std": float(np.nanstd([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0} for k in metric_keys},
            "lost_path_rate": float(np.mean([r["lost_path"] for r in rs])),
            "lost_path_rate_full": float(np.mean([r["lost_path_full"] for r in rs])),
        }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a policy or NMPC on a scenario suite.")
    p.add_argument("--model", type=str, default=None, help="Trained model .zip (config .yaml is found next to it)")
    p.add_argument("--controller", choices=["policy", "nmpc"], default=None, help="Default: policy if --model is given")
    p.add_argument("--config", type=str, default=None, help="Base env config (required for nmpc; default = model's yaml)")
    p.add_argument("--suite", type=str, required=True, help="Suite name in configs/eval/ or path to a yaml")
    p.add_argument("--out", type=str, default=None, help="Output dir (default runs/eval/<run>/<suite>)")
    p.add_argument("--episodes", type=int, default=None, help="Episodes per scenario (default from suite)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=30, help="NMPC horizon (steps of dt)")
    p.add_argument("--control-period", type=float, default=0.2, help="NMPC re-solve period in seconds (default 0.2 = native)")
    p.add_argument("--no-record", action="store_true", help="Skip saving .npz recordings")
    p.add_argument("--start", choices=["random", "rest"], default="rest",
                   help="Initial state: rest (default: at rest on the path, bow along it) or random (velocity/heading as in training)")
    p.add_argument("--settle", type=float, default=30.0,
                   help="Settling window [s]: tracking metrics are computed after it (default 30; 0 = whole episode)")
    args = p.parse_args()

    from src.utils.configs import load_config
    controller_kind = args.controller or ("policy" if args.model else None)
    if controller_kind is None:
        p.error("give --model or --controller nmpc")

    if args.model:
        cfg_path = args.config or str(Path(args.model).with_suffix(".yaml"))
        if not Path(cfg_path).exists():
            yamls = sorted(Path(args.model).parent.glob("*.yaml"))
            if not yamls:
                p.error(f"no config found next to {args.model}; pass --config")
            cfg_path = str(yamls[0])
        run_name = f"{Path(args.model).parent.name}_{Path(args.model).stem}"
    else:
        cfg_path = args.config or "configs/train_local.yaml"
        run_name = f"nmpc_h{args.horizon}_T{args.control_period:g}"
    base_env_cfg = load_config(Path(cfg_path))["env"]

    controller = (PolicyController(args.model) if controller_kind == "policy"
                  else NMPCController(horizon=args.horizon, control_period_s=args.control_period))
    suite = load_suite(args.suite)
    out_dir = Path(args.out) if args.out else Path("runs/eval") / run_name / suite["name"]
    meta = {"model": args.model, "config": cfg_path, "suite_file": suite["_path"], "run_name": run_name,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    manifest = Path(args.model).parent / "manifest.json" if args.model else None
    if manifest and manifest.exists():
        with open(manifest) as f:
            meta["train_manifest"] = json.load(f)

    print(f"Controller: {controller.name}   suite: {suite['name']} ({len(suite['scenarios'])} scenarios)   out: {out_dir}")
    meta["start"] = args.start
    meta["settle_s"] = args.settle
    rows = run_suite(controller, base_env_cfg, suite, out_dir, args.episodes, args.max_steps, not args.no_record, meta,
                     start=args.start, settle_s=args.settle)
    write_outputs(rows, out_dir, meta)
    print(f"\nWrote {len(rows)} episodes -> {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
