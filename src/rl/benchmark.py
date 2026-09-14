"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
from stable_baselines3.sac import SAC
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg

#path_to_weights = "C:\\Users\\Syver\\OneDrive - NTNU\\høst 26\\prosjektoppgave\\Repo\\revolt-reality-gap\\models\\SAC\\2026_08_24_10_54_21_task3\\demo_cluster.zip"
path_to_weights = "models/Experiment_14_sept/models/vanilla/SAC/2026_09_14_11_06_08_task1/vanilla.zip"
path_to_cfg = path_to_weights.replace("zip", "yaml")
#path_to_cfg = "configs/benchmark_config.yaml"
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
for _ in range(10): #number of episodes. 
    acc_reward = 0
    reward_list = []
    for _ in range(100): #length of each episode
        action, states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        acc_reward += reward
        #env.render() 
        if terminated or truncated:
            obs, info = env.reset()
    reward_list.append(acc_reward)
    acc_reward = 0
    env.reset()

