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

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

# path_to_weights = "models/wind/SAC/2026_11_13_11_23_25_task0/wind.zip"
# adaptation_model_path = "models/wind/SAC/2026_11_13_11_23_25_task0/wind/phase2models/huston/checkpoint_21.th"
# path_to_weights = "models/damping/damping/SAC/2026_11_05_12_49_44_task1/damping.zip"
# adaptation_model_path = "models/damping/damping/SAC/2026_11_05_12_49_44_task1/damping/phase2models/71/checkpoint_23.th"

def start_phase_alternating_training(path_to_weights, checkpoint, total_alternatings, time_step_per_phase):
    path_to_cfg = path_to_weights.replace("zip", "yaml")
    original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
    train_cfg = TrainCfg.from_yaml(path_to_cfg)
    cfg = original_config
    cfg["odm"]["seed"] = 504
    cfg["max_steps"] = 500
    cfg["odm"]["vessel"]["target_speed"]["min"] = 0.2


    if not os.path.isdir(path_to_weights[:-4] + "/phaseAlt"):
        os.makedirs(path_to_weights[:-4] + "/phaseAlt")
    train_cfg.save_to(path_to_weights[:-4] + "/phaseAlt/final_model.yaml") # where the final model parameters will be saved


    device = th.device(th.accelerator.current_accelerator().type if th.accelerator.is_available() else 'cpu')
    #Load the OG model
    env = TrajTrackingEnv(
        cfg,
        render_mode="human",
    )
    env = gym.wrappers.FlattenObservation(env)
    model = SAC.load(os.path.join(Path.cwd(), path_to_weights), env=env, device=device)
    
    
    ## Lot of settings to create new Phase 3.
    rl_cfg = train_cfg.rl
    io_cfg = train_cfg.io
    seed_cfg = train_cfg.as_dict()["seed"]
    n_envs = rl_cfg.get("n_envs", 1)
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
            "checkpoint" : checkpoint,
            "load_model": False  #Do not load any adaptation module
        },
        share_features_extractor=True
    )
    
    
    
    
    
    
    
    
    
    ## CREATE NEW ENV
    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    env_phase3 = make_vec_env(
        Phase3TrajTrackingEnv,
        n_envs=n_envs,
        seed=seed_cfg["global"] + PHASE3_SEED_OFFSET, # not the scenarios phase 1 was trained on
        vec_env_cls=vec_env_cls,
        env_kwargs={"cfg": train_cfg.env, "history_width":checkpoint["history_width"]}, 
        wrapper_class=gym.wrappers.FlattenObservation,
    )

    policy_kwargs = rl_cfg["policy"]["kwargs"] | custom_extractor_kwargs
    alg_cfg = rl_cfg["alg"]
    model_phase3 = SAC(rl_cfg["policy"]["type"], env_phase3, verbose=1, policy_kwargs=policy_kwargs, device=device, **alg_cfg.get("hyperparams", {}))
    print("policy", model_phase3.policy)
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
    model_phase3.save(path_to_weights[:-4] + "/Alternating_Scheme/initial_model_before_training")
    train_cfg.save_to(path_to_weights[:-4] + "/Alternating_Scheme/initial_model_before_training.yaml") # where the final model parameters will be saved
    

    
    root_dir = pathlib.Path(__file__).parent.parent.parent # rl-afd directory




    
    
    
    
    





    # train_cfg.save_to(os.path.join(checkpoints_path, proj_cfg["experiment_name"] + ".yaml")) # where the checkpoints will be saved

    # Save NN weights
    
    for i in range(total_alternatings):
        
        #
        #               FIRST FREEZE ACTOR, ONLY F.E
        #
        #
 

        
        logger_path = os.path.join(root_dir, "logger/Alternating_Scheme/" + path_to_weights[:-4] + "/Alternating_A" + str(i))
        new_logger = configure(logger_path, ["stdout", "csv", "tensorboard"])
        model_phase3.set_logger(new_logger)
        checkpoint_callback = CheckpointCallback(
            save_freq=10000,
            save_path=path_to_weights[:-4] + "/Alternating_Scheme/checkpoint_A" + str(i),
            name_prefix= "huan"
        )
        for param in model_phase3.actor.parameters():
            param.requires_grad = False
        for param in model_phase3.actor.features_extractor.parameters(): #Since we use common F.E for actor / critic, this also freezes critic f.e, ie they are the same.
            param.requires_grad = True
            
        model_phase3.learn( #Only train F.E
            total_timesteps=time_step_per_phase,
            tb_log_name="ehh",
            callback=checkpoint_callback,
            log_interval=io_cfg["logging"]["interval"]
        )

        
        
        
        #
        #
        #           NOW FREEZE F.E, ONLY ACTOR
        #
        #
        
        
        logger_path = os.path.join(root_dir, "logger/Alternating_Scheme/" + path_to_weights[:-4] + "/Alternating_B" + str(i))
        new_logger = configure(logger_path, ["stdout", "csv", "tensorboard"])
        model_phase3.set_logger(new_logger)
        checkpoint_callback = CheckpointCallback(
            save_freq=10000,
            save_path=path_to_weights[:-4] + "/Alternating_Scheme/checkpoint_B" + str(i),
            name_prefix= "huan"
        )
        for param in model_phase3.actor.parameters():
            param.requires_grad = True
        for param in model_phase3.actor.features_extractor.parameters():
            param.requires_grad = False
        model_phase3.learn(#Only train rest of actor.
            total_timesteps=time_step_per_phase,
            tb_log_name="ehh",
            callback=checkpoint_callback,
            log_interval=io_cfg["logging"]["interval"]
        )
        
        
        
    model_phase3.save(path_to_weights[:-4] + "/Alternating_Scheme/final_model")
    train_cfg.save_to(path_to_weights[:-4] + "/Alternating_Scheme/final_model.yaml") # where the final model parameters will be saved
        
    




