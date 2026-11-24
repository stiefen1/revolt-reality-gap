"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
import torch as th
from stable_baselines3.sac import SAC
from pathlib import Path
import pathlib
from src.PHASE3.phase3_env import Phase3TrajTrackingEnv
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg
from src.rl.configs import TrainCfg
from src.rl.train import _make_tb_run_name
import numpy as np
from src.PHASE2.fifo import Fifo
import pickle
from stable_baselines3.common.callbacks import CheckpointCallback
from src.PHASE2.adaptation_module import Nett
from src.PHASE2.scale import scale
import matplotlib.pyplot as plt
import torch.nn as nn
from src.rl.custom_features_extraction import CustomFeatureExtraction
from stable_baselines3.common.logger import configure

# path_to_weights = "models/wind/SAC/2026_11_13_11_23_25_task0/wind.zip"
# adaptation_model_path = "models/wind/SAC/2026_11_13_11_23_25_task0/wind/phase2models/huston/checkpoint_21.th"
# path_to_weights = "models/damping/damping/SAC/2026_11_05_12_49_44_task1/damping.zip"
# adaptation_model_path = "models/damping/damping/SAC/2026_11_05_12_49_44_task1/damping/phase2models/71/checkpoint_23.th"

def start_phase_3_training(path_to_weights, checkpoint):
    path_to_cfg = path_to_weights.replace("zip", "yaml")
    original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
    train_cfg = TrainCfg.from_yaml(path_to_cfg)
    cfg = original_config
    cfg["odm"]["seed"] = 504
    cfg["max_steps"] = 500
    cfg["odm"]["vessel"]["target_speed"]["min"] = 0.2


    if not os.path.isdir(path_to_weights[:-4] + "/phase3models"):
        os.makedirs(path_to_weights[:-4] + "/phase3models")
    train_cfg.save_to(path_to_weights[:-4] + "/phase3models/final_model.yaml") # where the final model parameters will be saved


    print(cfg["odm"]["vessel"]["target_speed"]["min"])

    #Turn of wind and current:
    print(cfg["odm"]["wind"])

    device = th.device(th.accelerator.current_accelerator().type if th.accelerator.is_available() else 'cpu')
        


    #Opening the OG model
    env = TrajTrackingEnv(
        cfg,
        render_mode="human",
    )
    env = gym.wrappers.FlattenObservation(env)
    model = SAC.load(os.path.join(Path.cwd(), path_to_weights), env=env, device=device)

    #Generate a new model with. history as observations.
    env_phase3 = Phase3TrajTrackingEnv(
        cfg,
        render_mode="human",
        history_width = checkpoint["history_width"]
    )


    #Copy all the kwargs from src.rl.train
    rl_cfg = train_cfg.rl
    io_cfg = train_cfg.io
    features_extractor_net_size = rl_cfg["custom_features_extraction"]["net_size"]
    features_extractor_latent_space_dim = rl_cfg["custom_features_extraction"]["latent_space_dim"]
    prv_info_bucket = ["rel_wind_uv", "time_constants", "wind_coef", "mass_matrix", "coriolis_matrix_no_munk_moment", "munk_moment", "damping_matrix", "thrust_power_coef"]
    obs_space_full = cfg["observation_space"]
    observation_space_names_and_dim = {}
    count_full_dim = 0
    prv_info_dim = 0
    for k, v in obs_space_full.items():
        observation_space_names_and_dim[k] = len(v[0])
        count_full_dim += len(v[0])
        if(k in prv_info_bucket):
            prv_info_dim += len(v[0])
    observation_space_ordinary_dim = count_full_dim - prv_info_dim
    custom_extractor_kwargs = dict(
        features_extractor_class=CustomFeatureExtraction,
        features_extractor_kwargs = {
            "net_size":features_extractor_net_size,
            "prv_info_dim":prv_info_dim,
            "latent_space_dim":features_extractor_latent_space_dim,
            "observation_space_ordinary_dim":observation_space_ordinary_dim,
            "observation_space_names_and_dim":observation_space_names_and_dim,
            "prv_info_bucket":prv_info_bucket,
            "device":device,
            "phase":3,
            "checkpoint" : checkpoint
        }
    )


    policy_kwargs = rl_cfg["policy"]["kwargs"] | custom_extractor_kwargs
    alg_cfg = rl_cfg["alg"]
    env_phase3 = gym.wrappers.FlattenObservation(env_phase3)
    model_phase3 = SAC(rl_cfg["policy"]["type"], env_phase3, verbose=1, policy_kwargs=policy_kwargs, device=device, **alg_cfg.get("hyperparams", {}))
    d = {k: v for k, v in model_phase3.policy.state_dict().items() if "adaptation_net1" in k}
    d = d | model.policy.state_dict()

    model_phase3.policy.load_state_dict(d)
    extractor = model_phase3.actor.features_extractor
    # extractor.load_adaptation_module(adaptation_model_path)
    extractor.phase = 3 #

    #Before any training, store this model for further evaluations. 
    train_cfg.save_to(path_to_weights[:-4] + "/phase3models/initial_model_before_training.yaml") # where the final model parameters will be saved
    model_phase3.save(path_to_weights[:-4] + "/phase3models/initial_model_before_training")

    
    root_dir = pathlib.Path(__file__).parent.parent.parent # rl-afd directory
    logger_path = os.path.join(root_dir, "logger/phase3log/" + path_to_weights[:-4])
    new_logger = configure(logger_path, ["stdout", "csv", "tensorboard"])


    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=path_to_weights[:-4] + "/phase3models/checkpoint",
        name_prefix= "huan"
    )
    model_phase3.set_logger(new_logger)
    model_phase3.learn(
        total_timesteps=1e6,
        tb_log_name="ehhh",
        callback=checkpoint_callback,
        log_interval=1
    )




    # train_cfg.save_to(os.path.join(checkpoints_path, proj_cfg["experiment_name"] + ".yaml")) # where the checkpoints will be saved

    # Save NN weights
    model_phase3.save(path_to_weights[:-4] + "/phase3models/final_model")
    






    # y = []
    # y_hat = []
    # looser = []
    # m = pickle.load(open("src/PHASE3/min_max.pkl", "rb"))
    # [min, max] = m
    # criterion = nn.MSELoss()
    # history = Fifo(10, 50)

    # for i in range(5000):
            
    #     action, states = model.predict(obs, deterministic=True)
    #     obs, reward, terminated, truncated, info = env.step(action)
        
    #     angles = np.take(info["True_states"], [12, 13])
    #     thruster_speeds = np.take(info["True_states"], [15, 16]) #TODO Be aware that we uses tru states for thrust and angles
    #     rel_current = np.array(info["Current"].uv0(info["Est_ETA"][5])) - info["Est_NU"][0:2] #TODO, be aware that we uses estimated uvr to get current.

        
    #     history.add(np.hstack([np.take(info["True_states"], [6, 7, 11]).copy(), np.take(info["Raw_Meas"], [3, 4, 5]).copy(),  np.dot(thruster_speeds, np.cos(angles)), np.dot(thruster_speeds, np.sin(angles)), *rel_current]))
    #     h = np.stack([[np.flipud(history.get()).T]])
    #     # h = np.stack([[history.get().T]])
    #     h, _, _ = scale(h, min, max)
    #     h = np.take(h, [3, 4, 5, 6, 7, 8, 9], axis=2)


    #     obs_tensor = th.tensor(np.array([obs]))
    #     label = extractor.get_enc_prv_info(obs_tensor).detach().numpy().copy()

    #     env.render()

        
    #     if terminated or truncated:
    #         obs, info = env.reset()
    #         history = Fifo(width=10, height=50)





