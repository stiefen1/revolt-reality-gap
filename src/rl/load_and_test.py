"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
from stable_baselines3.sac import SAC
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg

# path_to_weights = "Z:/dev/revolt-reality-gap/models/SAC/2026_08_04_16_03_33_task0/demo.zip"
path_to_weights = "models/SAC/2026_08_25_11_57_29/demo_local.zip"
path_to_cfg = path_to_weights.replace("zip", "yaml")
# path_to_weights = "checkpoints/SAC/2026_08_03_16_07_28/demo_40000_steps.zip"
# path_to_cfg = "checkpoints/SAC/2026_08_03_16_07_28/demo.yaml"

env = TrajTrackingEnv(
    EnvCfg.from_yaml(path_to_cfg).as_dict(),
    render_mode="human",
)
env = gym.wrappers.FlattenObservation(env)

# Load trained PPO model
model = SAC.load(os.path.join(Path.cwd(), path_to_weights))

# Run episode using trained model
obs, info = env.reset()
for _ in range(1000):
    action, states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    env.render() 
    if terminated or truncated:
        obs, info = env.reset()

