"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
import torch as th
from stable_baselines3.sac import SAC
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg

#path_to_weights = "C:\\Users\\Syver\\OneDrive - NTNU\\høst 26\\prosjektoppgave\\Repo\\revolt-reality-gap\\models\\SAC\\2026_08_24_10_54_21_task3\\demo_cluster.zip"
path_to_weights = "models/hydro_params_and_time_consts/SAC/2026_09_22_15_20_53_task1/hydro_and_time_consts.zip"
#path_to_weights = "models/eksperiment_14_sept/models/vanilla/SAC/2026_09_14_11_06_08_task0/vanilla.zip"
path_to_cfg = path_to_weights.replace("zip", "yaml")
path_to_cfg_override = "configs/bench/benchmark_everything.yaml"
#path_to_cfg = "configs/benchmark_config.yaml"
# path_to_weights = "checkpoints/SAC/2026_08_03_16_07_28/demo_40000_steps.zip"
# path_to_cfg = "checkpoints/SAC/2026_08_03_16_07_28/demo.yaml"
original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
override_config = EnvCfg.from_yaml(path_to_cfg_override).as_dict()
cfg = original_config | override_config
env = TrajTrackingEnv(
    cfg,
    render_mode="human",
)
env = gym.wrappers.FlattenObservation(env)

# Load trained PPO model
model = SAC.load(os.path.join(Path.cwd(), path_to_weights), device=th.device('cpu'))
feature_extractor = model.actor.features_extractor

import numpy as np
# Run episode using trained model
obs, info = env.reset()
for _ in range(1000):
    obs_tensor = th.tensor([obs])
    print("encoded prv info ", feature_extractor.get_enc_prv_info(obs_tensor))
    action, states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    #print("distance ", info["AE"]["d"], " , SE: ", info["AE"]["se"])
    env.render()
    if terminated or truncated:
        obs, info = env.reset()

