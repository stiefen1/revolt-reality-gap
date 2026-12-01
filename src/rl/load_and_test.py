"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
import torch as th
from stable_baselines3.sac import SAC
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.PHASE3.phase3_env import Phase3TrajTrackingEnv
from src.rl.configs import EnvCfg

#path_to_weights = "C:\\Users\\Syver\\OneDrive - NTNU\\høst 26\\prosjektoppgave\\Repo\\revolt-reality-gap\\models\\SAC\\2026_08_24_10_54_21_task3\\demo_cluster.zip"
# path_to_weights = "models/damping/SAC/2026_09_22_14_59_54_task6/damping.zip"
path_to_weights = "models/28_nov/models/thrust_extreme/SAC/2026_12_01_13_36_45_task2/thrust_extreme.zip"
# path_to_weights = "models/28_nov/models/thrust_extreme_dr/SAC/2026_12_01_13_36_45_task0/thrust_extreme_dr.zip"
#path_to_weights = "models/eksperiment_14_sept/models/vanilla/SAC/2026_09_14_11_06_08_task0/vanilla.zip"
path_to_cfg = path_to_weights.replace("zip", "yaml")
# path_to_cfg_override = "configs/bench/benchmark.yaml"
#path_to_cfg = "configs/benchmark_config.yaml"
# path_to_weights = "checkpoints/SAC/2026_08_03_16_07_28/demo_40000_steps.zip"
# path_to_cfg = "checkpoints/SAC/2026_08_03_16_07_28/demo.yaml"
original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
# override_config = EnvCfg.from_yaml(path_to_cfg_override).as_dict()
# cfg = original_config | override_config
cfg = original_config
cfg["action_repeat"] = 5 #default
cfg["wpts_space_multiplicator"] *= 1 #Temp! #this is to emulate training 
print(cfg["odm"]["vessel"]["actuators"]["k_pos"]["min"])
cfg["odm"]["vessel"]["actuators"]["k_pos"]["min"] = [0.0275, 0.0275, 1]
cfg["odm"]["vessel"]["actuators"]["k_pos"]["max"] = [0.0275, 0.0275, 1]
# cfg["odm"]["vessel"]["target_speed"]["min"] = 0.2
# cfg["odm"]["vessel"]["target_speed"]["max"] = 0.3

env = TrajTrackingEnv(
    cfg,
    render_mode="human",
)
# env = Phase3TrajTrackingEnv(
#     cfg,
#     render_mode="human",
#     history_width = 13
# )
env = gym.wrappers.FlattenObservation(env)

# Load trained PPO model
model = SAC.load(os.path.join(Path.cwd(), path_to_weights), device=th.device('cpu'))
print(model.policy)
print(type(model.actor.features_extractor))
import numpy as np
# Run episode using trained model
obs, info = env.reset()
for _ in range(2000):
    action, states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    #print("distance ", info["AE"]["d"], " , SE: ", info["AE"]["se"])
    env.render()
    if terminated or truncated:
        obs, info = env.reset()

