"""Load a PPO/SAC model and evaluate it on fixed-seed episodes.

Uses the same environment and episode seeds as src.rl.rarl.test_rarl, so plain
and RARL policies are tested on identical episodes.
"""

import argparse
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO, SAC

from src.rl.evaluation import evaluate
from src.rl.rarl.dynamics import TrajTrackingDynamics
from src.rl.rarl.rarl_env import ProtagonistEnv
from src.utils.configs import load_config, load_model_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    algorithms = {"PPO": PPO, "SAC": SAC}
    device = cfg.get("device", "cpu")

    # Load the policy and, optionally, a trained RARL adversary to test against.
    model_path = Path(cfg["model_path"])
    saved_cfg = load_model_config(model_path)
    algorithm = saved_cfg["rl"]["alg"]["name"]
    model = algorithms[algorithm].load(model_path, device=device)
    adversary = None
    if cfg.get("adversary_model_path"):
        saved_adversary = load_model_config(Path(cfg["adversary_model_path"]))
        algorithm = saved_adversary["rl"]["adversary"]["alg"]["name"]
        adversary = algorithms[algorithm].load(cfg["adversary_model_path"], device=device)

    # Test conditions come from the test YAML. Without an adversary the
    # external force is zero, so this matches TrajTrackingEnv exactly.
    evaluation = cfg["evaluation"]
    render = evaluation.get("render", False)
    dynamics = TrajTrackingDynamics(
        cfg["env"], force_limits=cfg.get("force_limits", [0.0, 0.0, 0.0]),
        render_mode="human" if render else None,
    )
    env = gym.wrappers.FlattenObservation(ProtagonistEnv(dynamics, adversary))

    # Save results next to the tested model so each CSV is traceable.
    label = f"_{evaluation['label']}" if evaluation.get("label") else ""
    rewards_path = model_path.parent / f"test{label}_{datetime.now():%Y_%m_%d_%H_%M_%S_%f}.csv"
    evaluate(
        model, env, rewards_path, evaluation["n_episodes"],
        seed_offset=evaluation.get("seed_offset", 1_000_000), render=render,
    )
