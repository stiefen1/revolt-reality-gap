"""Shared episode loop for normal and RARL evaluation."""

import csv
from pathlib import Path

SEED_OFFSET = 1_000_000  # Default first test seed, above every training seed.


def episode_seed(episode: int, seed_offset: int = SEED_OFFSET) -> int:
    """Seed of test episode `episode` (counted from 1), shared by every evaluation script."""
    return seed_offset + episode


def evaluate(model, env, rewards_path: Path, n_episodes: int, *, seed_offset: int = SEED_OFFSET, render: bool = False) -> None:
    """Write per-step rewards and close the environment, including on failure."""
    try:
        if n_episodes < 1:
            raise ValueError("n_episodes must be at least 1")

        with rewards_path.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "seed", "step", "reward"])

            for episode in range(1, n_episodes + 1):
                seed = episode_seed(episode, seed_offset)
                obs, _ = env.reset(seed=seed)
                step = 0
                total_reward = 0.0
                done = False

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    step += 1
                    total_reward += reward
                    writer.writerow([episode, seed, step, reward])
                    if render:
                        env.render()

                print(f"Episode {episode}: total reward = {total_reward:.2f}")
    finally:
        env.close()

    print(f"Rewards saved to: {rewards_path}")
