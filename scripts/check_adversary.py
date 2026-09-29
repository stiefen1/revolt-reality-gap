"""Check that a RARL adversary can learn to hurt a frozen, trained controller.

Freezes one trained protagonist, trains only an adversary against it (the same
AdversaryEnv, hyperparameters and force limits as RARL training), and evaluates
the protagonist every chunk of training on fixed validation episodes:

    no force                  reference performance
    constant backward push    a simple hand-made disturbance, for comparison
    learned adversary         after each training chunk

If the learned adversary lowers the protagonist's reward clearly (towards or
below the constant push), the adversary can learn and RARL training is worth
running. If not, check the adversary's observations, reward sign or learning rate.

Writes <out>/progress.csv and <out>/adversary.zip.

Usage (from the repository root):
    python scripts/check_adversary.py
    python scripts/check_adversary.py --protagonist models/PPO/<run>/ppo_screen_01.zip --timesteps 204800
"""

import argparse
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium")

import gymnasium as gym
from stable_baselines3 import PPO, SAC

from src.rl.rarl.dynamics import TrajTrackingDynamics
from src.rl.rarl.rarl_env import AdversaryEnv, ProtagonistEnv
from src.utils.configs import load_config, load_model_config


class ConstantPush:
    """Hand-made adversary: the same normalized action every step."""

    def __init__(self, action) -> None:
        self.action = np.asarray(action, dtype=np.float32)

    def predict(self, observation, deterministic=False):
        return self.action, None


class Deterministic:
    """Evaluate a learned adversary with its most likely action, without sampling noise."""

    def __init__(self, model) -> None:
        self.model = model

    def predict(self, observation, deterministic=False):
        return self.model.predict(observation, deterministic=True)


def evaluate(protagonist, adversary, env_cfg: dict, force_limits, n_episodes: int, seed_offset: int) -> np.ndarray:
    """Episode rewards of the deterministic protagonist against `adversary` on fixed seeds."""
    env = gym.wrappers.FlattenObservation(
        ProtagonistEnv(TrajTrackingDynamics(env_cfg, force_limits=force_limits), adversary))
    rewards = []
    for episode in range(1, n_episodes + 1):
        obs, _ = env.reset(seed=seed_offset + episode)
        total, done = 0.0, False
        while not done:
            action, _ = protagonist.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        rewards.append(total)
    env.close()
    return np.array(rewards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protagonist", help="Frozen controller (.zip); default: PPO seed 0 under models/PPO")
    parser.add_argument("--config", default="configs/rarl/train_cluster.yaml",
                        help="Supplies env, adversary hyperparameters and force limits")
    parser.add_argument("--timesteps", type=int, default=102_400, help="Adversary training steps")
    parser.add_argument("--chunks", type=int, default=5, help="Evaluations during training")
    parser.add_argument("--episodes", type=int, default=10, help="Validation episodes per evaluation")
    parser.add_argument("--seed-offset", type=int, default=2_000_000,
                        help="Validation episode seeds; kept apart from the test seeds (1,000,001+)")
    parser.add_argument("--seed", type=int, default=0, help="Adversary training seed")
    parser.add_argument("--out", default="results/adversary_check")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    env_cfg, rarl = cfg["env"], cfg["rl"]["rarl"]
    force_limits = [float(f) for f in rarl["force_limits"]]
    adversary_cfg = cfg["rl"]["adversary"]

    if args.protagonist is None:
        matches = sorted(glob.glob("models/PPO/*_seed0/*.zip"))
        if not matches:
            sys.exit("No protagonist given and no models/PPO/*_seed0/*.zip found; use --protagonist")
        args.protagonist = matches[0]
    saved = load_model_config(Path(args.protagonist))["rl"]
    algorithm = (saved.get("alg") or saved["protagonist"]["alg"])["name"]
    protagonist = {"PPO": PPO, "SAC": SAC}[algorithm].load(args.protagonist, device="cpu")
    print(f"Frozen protagonist: {args.protagonist}")
    print(f"Force limits [surge N, sway N, yaw Nm]: {force_limits}")

    rows = []

    def record(label: str, steps: int, adversary) -> None:
        r = evaluate(protagonist, adversary, env_cfg, force_limits, args.episodes, args.seed_offset)
        rows.append({"condition": label, "adversary_steps": steps, "mean_reward": r.mean(),
                     "min_reward": r.min(), "change_vs_no_force": np.nan})
        print(f"  {label:<32} {r.mean():8.0f}   (worst episode {r.min():.0f})")

    print(f"\nProtagonist reward over {args.episodes} validation episodes:")
    record("no force", 0, None)
    record("constant backward push", 0, ConstantPush([-1.0, 0.0, 0.0]))

    # Same setup as RARL's adversary phase, with the protagonist frozen.
    adversary_env = gym.wrappers.FlattenObservation(
        AdversaryEnv(TrajTrackingDynamics(env_cfg, force_limits=force_limits), protagonist=protagonist))
    adversary = {"PPO": PPO, "SAC": SAC}[adversary_cfg["alg"]["name"]](
        adversary_cfg["policy"]["type"], adversary_env,
        policy_kwargs=adversary_cfg["policy"].get("kwargs", {}), device="cpu", verbose=0,
        **{"seed": args.seed, **adversary_cfg["alg"].get("hyperparams", {})})
    adversary_env.reset(seed=args.seed)

    chunk = args.timesteps // args.chunks
    for i in range(1, args.chunks + 1):
        adversary.learn(total_timesteps=chunk, reset_num_timesteps=False)
        record(f"learned adversary, {adversary.num_timesteps:,} steps", adversary.num_timesteps,
               Deterministic(adversary))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    progress = pd.DataFrame(rows)
    baseline = progress.loc[0, "mean_reward"]
    progress["change_vs_no_force"] = 100 * (progress["mean_reward"] - baseline) / baseline
    progress.to_csv(out / "progress.csv", index=False)
    adversary.save(out / "adversary")

    push = progress.loc[1, "change_vs_no_force"]
    final = progress["change_vs_no_force"].iloc[-1]
    best = progress["change_vs_no_force"].iloc[2:].min()
    print(f"\nChange vs no force: constant push {push:+.0f}%, learned adversary final {final:+.0f}% "
          f"(strongest {best:+.0f}%)")
    if best <= min(push, -5):
        print("PASS: the adversary learned a disturbance at least as strong as the constant push.")
    elif best <= -5:
        print("PARTIAL: the adversary hurts the protagonist, but less than the constant push. "
              "It may need more training (--timesteps).")
    else:
        print("FAIL: the adversary did not learn to hurt the protagonist. Check its observations, "
              "reward sign and learning rate before RARL training.")
    print(f"Saved {out / 'progress.csv'} and {out / 'adversary.zip'}")
