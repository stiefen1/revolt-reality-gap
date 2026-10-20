"""
Arena: compare agents (RL / NMPC) on identical rounds sampled from the operational domain model (env.odm).

Usage:
    python -m src.test.arena -c configs/arena.yaml
"""
from src.test.configs import ArenaCfg
from src.rl.configs import EnvCfg
from src.vessel.guidance import TrajectoryTrackingGuidance
from src.vessel.navigation import NavigationRevolt
from src.vessel.randomization import get_randomized_revolt_params

from python_vehicle_simulator.vehicles.revolt3 import ReVolt3, RevoltThrusterParameters, RevoltParameters3DOF, RevoltSternThrusterParams, RevoltBowThrusterParams
from python_vehicle_simulator.lib.control import IControl
from python_vehicle_simulator.lib.weather import Wind, Current
from python_vehicle_simulator.lib.path import PWLPath

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Dict, List
import numpy as np, pathlib, argparse, time, traceback

THRUSTERS = RevoltThrusterParameters()
METRICS = ("path_rmse", "path_max", "speed_rmse", "mean_power", "energy", "duration", "psf_intervention", "failed")


def build_agent(agent_cfg: Dict) -> IControl:
    kwargs = {k: v for k, v in agent_cfg.items() if k not in ("id", "type", "name")}
    match agent_cfg["type"]:
        case "rl":
            if kwargs.get("psf") is not None:
                from src.rl.psf import PredictiveSafetyFilter
                kwargs["psf"] = PredictiveSafetyFilter(**kwargs["psf"])
            elif kwargs.get("cbf") is not None:
                from src.rl.cbf import DiscreteControlBarrierFunction
                kwargs["psf"] = DiscreteControlBarrierFunction(**kwargs.pop("cbf"))
            elif kwargs.get("hocbf") is not None:
                from src.rl.cbf import HigherOrderControlBarrierFunction
                kwargs["psf"] = HigherOrderControlBarrierFunction(**kwargs.pop("hocbf"))
            match kwargs.pop("alg"):
                case "SAC":
                    from src.rl.sac_controller import SACTrajTrackingController
                    return SACTrajTrackingController(**kwargs)
                case "PPO":
                    from src.rl.ppo_controller import PPOTrajTrackingController
                    return PPOTrajTrackingController(**kwargs)
                case alg:
                    raise ValueError(f"Invalid algorithm {alg} provided in RL mode. Should be either 'SAC' or 'PPO'.")
        case "nmpc":
            from src.vessel.nmpc import NMPCTrajectoryTrackerRevolt
            return NMPCTrajectoryTrackerRevolt(**kwargs)
        case mode:
            raise ValueError(f"Invalid agent type {mode}. Must be either 'rl' or 'nmpc'.")


def sample_path(guidance_cfg: Dict, simple_path: bool, seed: int, max_iter: int = 100) -> PWLPath:
    """Same sampling procedure as TrajTrackingEnv.sample_new_path."""
    rng = np.random.default_rng(seed)
    for k in range(max_iter):
        path = PWLPath.sample(**guidance_cfg, initial_angle=float(rng.uniform(-180, 180)), seed=seed + 10_000 * k) # type: ignore
        smoothed = path.smooth(guidance_cfg["smooth_radius"])
        if not simple_path or smoothed.is_simple():
            return smoothed
    raise RuntimeError("No valid path found.")


def propeller_power(u: np.ndarray) -> float:
    """Power proxy from commanded propeller speeds: P_i ~ k_i |n_i|^3 (thrust f = k n|n|, torque ~ n^2)."""
    n = u[3:6]
    k = np.where(n >= 0, THRUSTERS.k_pos, THRUSTERS.k_neg)
    return float(np.sum(k * np.abs(n) ** 3))


def run_round(task: Dict) -> Dict:
    """Simulate one agent on one round. Executed in a worker process."""
    agent_cfg, scenario, seed, env_cfg = task["agent"], task["scenario"], task["seed"], task["env"]
    odm = scenario["odm"]
    dt = env_cfg["dt"]
    n_steps = env_cfg["max_steps"] # Keep number of simulation steps the same no matter what the action repeat is
    v_des = float(odm["vessel"]["target_speed"]["value"])
    v_max = float(env_cfg["odm"]["vessel"]["target_speed"]["max"])
    out = {"agent_id": agent_cfg["id"], "round": task["round"]}

    try:
        agent = build_agent(agent_cfg)
        dp_mode = getattr(agent, "dp_mode", odm["vessel"]["dp_mode"])
        path = sample_path(odm["guidance"], env_cfg.get("simple_path", True), seed)

        # Apply domain randomization to ReVolt's parameters
        randomization = odm["vessel"].get("randomization", {})
        hull_params, (port_params, starboard_params, bow_params) = get_randomized_revolt_params(randomization)

        vessel = ReVolt3(
            dt,
            dp_mode=dp_mode,
            control=agent,
            guidance=TrajectoryTrackingGuidance(path, v_des, agent_cfg.get("dt", dt), agent_cfg.get("horizon", 1)),
            navigation=NavigationRevolt(np.zeros(18), dt, dp_mode=dp_mode, seed=seed,
                                        R_se=np.diag(odm["navigation"]["states"]["noise_covariance"]["value"])),
            actuator_params=RevoltThrusterParameters(port=port_params, starboard=starboard_params, bow=bow_params),
            vessel_params=hull_params
        )

        # Same initial state distribution as TrajTrackingEnv._build_env, optionally with the heading close to the path direction
        psi_min, psi_max = -np.pi, np.pi
        if task.get("max_heading_error_deg") is not None:
            line = path.as_linestring()
            p0, p1 = line.coords[0], line.interpolate(min(1.0, line.length)).coords[0] # (north, east)
            psi_path, dpsi = np.arctan2(p1[1] - p0[1], p1[0] - p0[0]), np.deg2rad(task["max_heading_error_deg"])
            psi_min, psi_max = psi_path - dpsi, psi_path + dpsi
        x_min = np.array([-1, -1, 0, 0, 0, psi_min, -v_max, -v_max / 10, 0, 0, 0, -0.1, *THRUSTERS.alpha_min, *THRUSTERS.speed_min])
        x_max = np.array([1, 1, 0, 0, 0, psi_max, v_max, v_max / 10, 0, 0, 0, 0.1, *THRUSTERS.alpha_max, *THRUSTERS.speed_max])
        vessel.reset(random=True, seed=seed, x_min=x_min, x_max=x_max)

        weather = {}
        for key, cls in (("wind", Wind), ("current", Current)):
            c = odm[key]
            weather[key] = cls(
                c["angle"]["value"], c["speed"]["value"],
                attraction_beta=c["angle"]["ornstein_uhlenbeck"]["attraction"],
                amplitude_beta=c["angle"]["ornstein_uhlenbeck"]["amplitude"],
                attraction_norm=c["speed"]["ornstein_uhlenbeck"]["attraction"],
                amplitude_norm=c["speed"]["ornstein_uhlenbeck"]["amplitude"],
                dt=dt, seed=seed,
            )
        wind, current = weather["wind"], weather["current"]

        path_err, speed_err, power, interventions = [], [], [], []
        for _ in range(n_steps):
            states, _, term, *_ = vessel.step(current, wind, [], [])
            wind.step()
            current.step()

            east, north = path.closest_point(states[0], states[1])
            path_err.append(np.hypot(states[0] - north, states[1] - east))
            speed_err.append(np.linalg.norm(states[6:8]) - v_des)
            power.append(propeller_power(np.asarray(vessel.control.prev["u"])))
            interventions.append((vessel.control.prev["info"] or {}).get("intervened", np.nan))
            if term:
                break

        # Metrics are evaluated after the initial transient (first skip_seconds)
        k0 = int(round(task["skip_seconds"] / dt))
        if k0 >= len(power):
            raise ValueError(f"skip_seconds={task['skip_seconds']} is longer than the episode ({len(power) * dt:.1f}s).")
        duration = len(power) * dt
        path_err, speed_err, power, interventions = (np.asarray(a, dtype=float)[k0:] for a in (path_err, speed_err, power, interventions))
        out |= {
            "path_rmse": float(np.sqrt(np.mean(path_err ** 2))),
            "path_max": float(np.max(path_err)),
            "speed_rmse": float(np.sqrt(np.mean(speed_err ** 2))),
            "mean_power": float(np.mean(power)),
            "energy": float(np.sum(power) * dt),
            "duration": duration,
            "psf_intervention": float(np.nanmean(interventions)) if np.any(np.isfinite(interventions)) else np.nan, # fraction of time the PSF modified the command
            "failed": False,
        }
    except Exception:
        print(f"[Arena] Agent {agent_cfg['id']} failed on round {task['round']}:\n{traceback.format_exc()}")
        out |= {m: np.nan for m in METRICS} | {"failed": True}

    print(f"[Arena] round {task['round']:>4d} | agent {agent_cfg['id']} done | path_rmse={out['path_rmse']:.3f}")
    return out


def _init_worker() -> None:
    import torch
    torch.set_num_threads(1) # avoid CPU oversubscription across workers


class Arena:
    def __init__(self, cfg: Dict):
        self.cfg = ArenaCfg(cfg=cfg)
        self.env_cfg = EnvCfg(cfg=self.cfg.env)

    @staticmethod
    def from_yaml(path_to_cfg: str | pathlib.Path) -> "Arena":
        return Arena(cfg=ArenaCfg.from_yaml(path_to_cfg=path_to_cfg).as_dict())

    def fight(self, save_dir: str | pathlib.Path | None = None) -> pathlib.Path:
        """
        Runs n_rounds sampled from the odm to compare performance between agents.
        Every agent faces exactly the same scenario (path, initial state, weather, noise) at a given round.

        Each trajectory is summarized by (ignoring the first project.skip_seconds, i.e. the initial transient):
        - Path tracking accuracy  (RMS / max cross-track error [m])
        - Speed tracking accuracy (RMS speed error [m/s])
        - Power consumption       (proxy sum_i k_i |n_i|^3 from commanded propeller speeds, mean and integrated)

        Results are saved as a .npz where each metric is an array of shape (n_agents, n_rounds).
        """
        agents = self.cfg.agents
        n_rounds = self.cfg.n_rounds

        self.env_cfg.reset(seed=self.cfg.env["odm"].get("seed", 42))
        scenarios = self.env_cfg(n=n_rounds)
        seeds = [self.env_cfg.base_seed + r + 1 for r in range(n_rounds)] # seeds used by EnvCfg to sample each scenario

        tasks = [
            {"agent": agent, "scenario": scenarios[r], "seed": seeds[r], "round": r, "env": self.cfg.env,
             "skip_seconds": self.cfg.skip_seconds, "max_heading_error_deg": self.cfg.max_heading_error_deg}
            for r in range(n_rounds) for agent in agents
        ]

        print(f"[Arena] {len(agents)} agents x {n_rounds} rounds on {self.cfg.n_workers} workers")
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=self.cfg.n_workers, initializer=_init_worker) as ex:
            results = list(ex.map(run_round, tasks))
        print(f"[Arena] Done in {time.time() - t0:.1f}s")

        return self.save(results, scenarios, seeds, save_dir)

    def save(self, results: List[Dict], scenarios: List[Dict], seeds: List[int], save_dir: str | pathlib.Path | None = None) -> pathlib.Path:
        agents = self.cfg.agents
        row = {agent["id"]: i for i, agent in enumerate(agents)}
        summary = {m: np.full((len(agents), len(scenarios)), np.nan) for m in METRICS}
        for res in results:
            for m in METRICS:
                summary[m][row[res["agent_id"]], res["round"]] = res[m]

        odm = [s["odm"] for s in scenarios]
        save_dir = pathlib.Path(save_dir) if save_dir is not None else self.cfg.output_dir / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / "results.npz"
        np.savez(
            path,
            **summary,
            agent_ids=np.array([a["id"] for a in agents]),
            agent_names=np.array([a.get("name", f"{a['type']}_{a['id']}") for a in agents]),
            seeds=np.array(seeds),
            target_speed=np.array([o["vessel"]["target_speed"]["value"] for o in odm]),
            wind_speed=np.array([o["wind"]["speed"]["value"] for o in odm]),
            wind_angle=np.array([o["wind"]["angle"]["value"] for o in odm]),
            current_speed=np.array([o["current"]["speed"]["value"] for o in odm]),
            current_angle=np.array([o["current"]["angle"]["value"] for o in odm]),
        )
        self.cfg.save_to(save_dir / "arena.yaml")
        print(f"[Arena] Results saved to {path}")
        return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare agents in the arena.")
    parser.add_argument("-c", "--config", type=str, default="configs/arena.yaml")
    args = parser.parse_args()
    Arena.from_yaml(args.config).fight()
