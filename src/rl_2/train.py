#from src.rl.env import TrajTrackingEnv
from src.rl_2.env import CustomEnv
from src.rl.configs import TrainCfg
from src.rl_2.custom_feature_extraction import CustomCNN

from typing import Dict
import time
import gymnasium as gym, torch as th
from stable_baselines3.ppo import PPO
from stable_baselines3.sac import SAC

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from datetime import datetime
import os, pathlib, argparse
from stable_baselines3.common.env_checker import check_env



total_timesteps = 3e10 # 3. million




features_extractor_kwargs=dict(features_dim=8)
policy_kwargs = dict(net_arch=dict(pi=[32, 32], 
                                   qf=[32, 32]), 
                     features_extractor_class=CustomCNN, 
                     features_extractor_kwargs=features_extractor_kwargs)
# policy_kwargs = dict(net_arch=dict(pi=[32, 32], 
#                                    qf=[32, 32]))

learning_rate=0.0004
train_freq = (20, "step")
batch_size=64
buffer_size=500
# policy_kwargs = dict(net_arch=dict(pi=[256, 256], qf=[256, 256]))

n_envs = 1
vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv


# env = CustomEnv()
# print("start env checker")
# check_env(env)
# print("past env checker")

env = make_vec_env(
    CustomEnv,
    n_envs=1,
    seed=42,
    vec_env_cls=vec_env_cls,
    wrapper_class=gym.wrappers.FlattenObservation,
)

time_stamp = int(time.time())
checkpoints_path = "checkpoint/test/{}/".format(time_stamp)
model_path = "models/phase_2_model/test/{}/".format(time_stamp)

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path=checkpoints_path,
    name_prefix="phase2rlprefix"
)

tensorboard_path = "tb_demo/phase2testingstuff/"
log_dir = "logger/phase2/testing/{}/".format(time_stamp)
new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

# env = Monitor(env, log_dir)


print("Training model")
device = th.device(th.accelerator.current_accelerator().type if th.accelerator.is_available() else 'cpu')



model = SAC("MlpPolicy", env=env, verbose=1, tensorboard_log=tensorboard_path, train_freq=train_freq,batch_size=batch_size,buffer_size=buffer_size, stats_window_size=1, learning_rate=0.004, device=device,policy_kwargs=policy_kwargs)
model.set_logger(new_logger)

# hyper_params = {
#         hyperparams:
#       learning_rate: 0.0003
#       batch_size: 256
#       tau: 0.005
#       gamma: 0.99
#       gradient_steps: 1
#       learning_starts: 100 #default
#       batch_size: 256 #default
#       train_freq: 1 #default => each step
# }
# hyper_params = dict()


model.learn(
        total_timesteps=total_timesteps,
        tb_log_name = str(time_stamp),
        callback=checkpoint_callback,
        log_interval=1
    )
model.save(model_path)

