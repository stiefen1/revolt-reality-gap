"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
import torch as th
from stable_baselines3.sac import SAC
from pathlib import Path
import pathlib
from src.PHASE3.phase3_env import Phase3TrajTrackingEnv, PHASE3_SEED_OFFSET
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
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env


def start_phase_3_training(path_to_weights, checkpoint, run_name):
    out_dir = path_to_weights[:-4] + "/phase3models/" + run_name #One folder per run, so parallel runs do not overwrite each other
    path_to_cfg = path_to_weights.replace("zip", "yaml")
    original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
    train_cfg = TrainCfg.from_yaml(path_to_cfg)
    cfg = original_config
    cfg["odm"]["seed"] = 504
    cfg["max_steps"] = 500
    cfg["odm"]["vessel"]["target_speed"]["min"] = 0.2


    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    train_cfg.save_to(out_dir + "/final_model.yaml") # where the final model parameters will be saved


    print(cfg["odm"]["vessel"]["target_speed"]["min"])

    #Turn of wind and current:
    print(cfg["odm"]["wind"])

    device = th.device(th.accelerator.current_accelerator().type if th.accelerator.is_available() else 'cpu')
    seed_cfg = train_cfg.as_dict()["seed"]


    #Opening the OG model
    env = TrajTrackingEnv(
        cfg,
        render_mode="human",
    )
    env = gym.wrappers.FlattenObservation(env)
    model = SAC.load(os.path.join(Path.cwd(), path_to_weights), env=env, device=device)
    
    rl_cfg = train_cfg.rl
    n_envs = rl_cfg.get("n_envs", 1)
    #Generate a new model with. history as observations.
    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    
    env_phase3 = make_vec_env(
        Phase3TrajTrackingEnv,
        n_envs=n_envs,
        seed=seed_cfg["global"] + PHASE3_SEED_OFFSET, # not the scenarios phase 1 was trained on
        vec_env_cls=vec_env_cls,
        env_kwargs={"cfg": train_cfg.env, "history_width":checkpoint["history_width"], **{k: checkpoint[k] for k in ("input_type", "use_true_states", "min_", "max_")}}, 
        wrapper_class=gym.wrappers.FlattenObservation,
    )


    #Copy all the kwargs from src.rl.train
    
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
        },
        share_features_extractor=True
    )


    policy_kwargs = rl_cfg["policy"]["kwargs"] | custom_extractor_kwargs
    alg_cfg = rl_cfg["alg"]
    
    model_phase3 = SAC(rl_cfg["policy"]["type"], env_phase3, verbose=1, policy_kwargs=policy_kwargs, device=device, **alg_cfg.get("hyperparams", {}))
    d = {k: v for k, v in model_phase3.policy.state_dict().items() if "adaptation_net1" in k}
    d = d | model.policy.state_dict()

    model_phase3.policy.load_state_dict(d)
    #The entropy coeff is not part of the policy state_dict, so it is carried over separately.
    if model.log_ent_coef is not None and model_phase3.log_ent_coef is not None:
        with th.no_grad():
            model_phase3.log_ent_coef.copy_(model.log_ent_coef)
    extractor = model_phase3.actor.features_extractor
    # extractor.load_adaptation_module(adaptation_model_path)
    extractor.phase = 3 #

    #Before any training, store this model for further evaluations. 
    train_cfg.save_to(out_dir + "/initial_model_before_training.yaml") # where the final model parameters will be saved
    model_phase3.save(out_dir + "/initial_model_before_training")

    
    root_dir = pathlib.Path(__file__).parent.parent.parent # rl-afd directory
    logger_path = os.path.join(root_dir, "logger/phase3log/" + path_to_weights[:-4] + "/" + run_name)
    new_logger = configure(logger_path, ["stdout", "csv", "tensorboard"])


    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=out_dir + "/checkpoint",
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
    model_phase3.save(out_dir + "/final_model")
    












