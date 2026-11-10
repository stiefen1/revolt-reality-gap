"""Load a YAML config, train the two RARL players, and save their models."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.rarl import RARL

from src.rl.configs import TrainCfg
from src.rl.rarl.dynamics import TrajTrackingDynamics
from src.rl.rarl.rarl_env import AdversaryEnv, ProtagonistEnv
from src.utils.configs import apply_overrides


def find_ppo_model(models_dir: Path, experiment: str, seed) -> Path:
    """Final model of the PPO run of `experiment` with this seed (models/PPO/<run>/<experiment>.zip)."""
    found = [info.parent / f"{experiment}.zip" for info in sorted(models_dir.glob("PPO/*/run_info.json"))
             if json.loads(info.read_text()).get("seed") == seed and (info.parent / f"{experiment}.zip").is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {experiment} PPO model with seed {seed} in {models_dir}/PPO, found {found}")
    return found[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--combinations", help="SLURM array combinations.json")
    args = parser.parse_args()
    cfg = TrainCfg.from_yaml(args.config)

    task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    combo = {}
    if task_id is not None and args.combinations:
        with open(args.combinations) as f:
            combo = json.load(f)[int(task_id)]
        cfg = TrainCfg(apply_overrides(cfg.as_dict(), [f"{k}={v}" for k, v in combo.items()]))

    rl = cfg.rl
    rarl = rl["rarl"]
    force_limits = np.asarray(rarl["force_limits"], dtype=float)
    # Optional (off by default): force cost in the adversary's reward (see AdversaryEnv) and a
    # linear ramp of the force limits, round k uses min(1, k / force_ramp_rounds) x force_limits.
    force_cost = float(rarl.get("adversary_force_cost", 0.0))
    ramp_rounds = int(rarl.get("force_ramp_rounds", 0))
    device = cfg.as_dict().get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    # Create one folder for this run's models and one for round checkpoints,
    # grouped by method like the PPO/SAC runs: models/RARL_PPO/<run_name>/.
    root = Path(__file__).resolve().parents[3]
    method = f"RARL_{rl['protagonist']['alg']['name']}"

    # Warm start: the protagonist starts from the trained PPO model of this experiment and seed.
    init_from = rarl.get("init_protagonist_from")
    init_path = None
    if init_from:
        init_path = find_ppo_model(root / cfg.io["final_model_dir"], init_from,
                                   cfg.as_dict().get("seed", {}).get("global"))

    run_name = f"{datetime.now():%Y_%m_%d_%H_%M_%S_%f}"
    if task_id is not None:
        run_name += f"_task{task_id}"
    run_name += f"_seed{cfg.as_dict().get('seed', {}).get('global')}"
    model_dir = root / cfg.io["final_model_dir"] / method / run_name
    checkpoint_dir = root / cfg.io["checkpoints"]["dir"] / method / run_name
    model_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    cfg.save_to(model_dir / "train_config.yaml")
    cfg.save_to(checkpoint_dir / "train_config.yaml")

    # Record which SLURM job and overrides produced this run.
    run_info = {
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": task_id,
        "seed": cfg.as_dict().get("seed", {}).get("global"),
        "force_limits": rarl["force_limits"],
        "adversary_force_cost": force_cost,
        "force_ramp_rounds": ramp_rounds,
        "init_protagonist_from": None if init_path is None else str(init_path),
        "overrides": combo,
    }
    for run_dir in (model_dir, checkpoint_dir):
        (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    # Each player needs its own simulation and learner settings.
    # seed.global seeds the protagonist and seed.global + 1 the adversary,
    # unless a player's hyperparams set a seed explicitly.
    seed = cfg.as_dict().get("seed", {}).get("global")
    envs, kwargs = {}, {}
    for offset, role in enumerate(("protagonist", "adversary")):
        dynamics = TrajTrackingDynamics(cfg.env, force_limits=rarl["force_limits"])
        env = (AdversaryEnv(dynamics, force_cost=force_cost, cost_limits=force_limits)
               if role == "adversary" else ProtagonistEnv(dynamics))
        envs[role] = gym.wrappers.FlattenObservation(env)
        player = rl[role]
        kwargs[role] = dict(
            policy=player["policy"]["type"],
            policy_kwargs=player["policy"].get("kwargs", {}),
            device=device,
            verbose=1,
            tensorboard_log=(str(root / cfg.io["logging"]["dir"] / run_name)
                             if cfg.io["logging"].get("enabled", True) else None),
            **{"seed": None if seed is None else seed + offset,
               **player["alg"].get("hyperparams", {})},
        )

    try:
        model = RARL(
            protagonist_algorithm=rl["protagonist"]["alg"]["name"],
            adversary_algorithm=rl["adversary"]["alg"]["name"],
            protagonist_env=envs["protagonist"],
            adversary_env=envs["adversary"],
            protagonist_kwargs=kwargs["protagonist"],
            adversary_kwargs=kwargs["adversary"],
        )
        if init_path is not None:
            # Same network and observations as the PPO run, so its weights (and
            # optimizer state) load directly; training then continues from them.
            model.protagonist.set_parameters(str(init_path), device=device)
            print(f"Protagonist initialized from {init_path}")
        model.protagonist.get_env().seed(seed)
        model.adversary.get_env().seed(None if seed is None else seed + 1)

        # RARL.learn trains the protagonist, then the adversary, for one round.
        for round_number in range(1, int(rarl["rounds"]) + 1):
            print(f"RARL round {round_number}/{rarl['rounds']}")
            if ramp_rounds:
                limits = min(1.0, round_number / ramp_rounds) * force_limits
                for env in envs.values():
                    env.unwrapped.dynamics.force_limits = limits
            model.learn(
                protagonist_timesteps=int(float(rarl["protagonist_timesteps"])),
                adversary_timesteps=int(float(rarl["adversary_timesteps"])),
            )
            # Mean |force| [surge N, sway N, yaw Nm] the protagonist trained against this round.
            protagonist_env = envs["protagonist"].unwrapped
            mean_force = protagonist_env.force_sum / max(protagonist_env.force_steps, 1)
            protagonist_env.force_sum[:] = 0
            protagonist_env.force_steps = 0
            limits = protagonist_env.dynamics.force_limits
            with open(checkpoint_dir / "force_usage.csv", "a") as f:
                if round_number == 1:
                    f.write("round,limit_surge,limit_sway,limit_yaw,force_surge,force_sway,force_yaw\n")
                f.write(",".join(str(v) for v in [round_number, *limits.round(3), *mean_force.round(3)]) + "\n")
            round_dir = checkpoint_dir / f"round_{round_number:03d}"
            round_dir.mkdir()
            model.protagonist.save(round_dir / "protagonist")
            model.adversary.save(round_dir / "adversary")

        model.protagonist.save(model_dir / "protagonist")
        model.adversary.save(model_dir / "adversary")
        print(f"Models saved to: {model_dir}")
    finally:
        for env in envs.values():
            env.close()
