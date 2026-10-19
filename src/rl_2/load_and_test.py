from pathlib import Path

import gymnasium as gym, torch as th
from src.rl_2.env import CustomEnv
import os, pathlib, argparse
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.sac import SAC
import numpy as np

path_to_weights = "models/phase2_model/test.zip"

n_envs = 1
vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv


# env = make_vec_env(
#     CustomEnv,
#     n_envs=1,
#     seed=43,
#     vec_env_cls=vec_env_cls,
#     wrapper_class=gym.wrappers.FlattenObservation,
# )

env = CustomEnv()
env = gym.wrappers.FlattenObservation(env)

model = SAC.load(os.path.join(Path.cwd(), path_to_weights), device=th.device('cpu'))




obs, info = env.reset()
pred = np.zeros(shape=(2000, 10))
true = np.zeros(shape=(2000, 10))
for i in range(2000):
    action, states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    pred[i, :] = info["pred_latent_space"]
    true[i, :] = info["true_latent_space"]
    # print(np.rad2deg(np.arccos(reward/2)))
    # print("pred: ", info["pred_latent_space"][0], " true: ", info["true_latent_space"][0])
    #env.render()
    if terminated or truncated:
        obs, info = env.reset()

import matplotlib.pyplot as plt
for j in range(10):
    fig, ax = plt.subplots()
    ax.plot(pred[:, j])
    ax.plot(true[:, j])
    fig.suptitle(str(j))

plt.show()