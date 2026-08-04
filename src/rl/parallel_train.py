import gymnasium as gym, torch as th
from src.rl.env import TrajTrackingEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv # Explicit import for clarity

def make_env(path_to_cfg):
    env = TrajTrackingEnv(
        path_to_cfg=path_to_cfg
    )
    return gym.wrappers.FlattenObservation(env) # Needed for Dict observation space


if __name__ == "__main__":
    from typing import Dict

    from stable_baselines3.ppo import PPO
    from stable_baselines3.sac import SAC

    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.callbacks import CheckpointCallback
    from datetime import datetime
    import os, pathlib, argparse

    ALGS: Dict[str, SAC.__class__ | PPO.__class__] = {"SAC": SAC, "PPO": PPO}


    # Initialize the parser
    parser = argparse.ArgumentParser(description="Process a YAML configuration file.")

    # Add the YAML file path argument
    parser.add_argument(
        "-c", "--config",
        type=str,
        required=True,
        help="Path to the input YAML configuration file"
    )

    # Parse the command-line arguments
    args = parser.parse_args()

    root_dir = pathlib.Path(__file__).parent.parent.parent # rl-afd directory
    today_and_now = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

    temp_env = TrajTrackingEnv(path_to_cfg=args.config)
    cfg = temp_env.cfg
    rl_cfg = cfg["rl"]
    io_cfg = cfg["io"]
    proj_cfg = cfg["project"]
    checkpoints_cfg = io_cfg["checkpoints"]
    name_prefix = proj_cfg["experiment_name"]
    alg = rl_cfg["alg"]
    requested_device = cfg["device"]
    hpc_cfg = cfg["hpc"]

    n_envs = 1 if hpc_cfg["array"]["enabled"] is False else hpc_cfg["array"]["size"]
    vec_env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)

    # Create path for final model
    models_path = os.path.join(root_dir, io_cfg["final_model_dir"], alg, today_and_now, name_prefix)
    os.makedirs(pathlib.Path(models_path).parent, exist_ok=True)

    # Export observation space (will be loaded at test time)
    env.export_observation_space_ranges_to(str(models_path) + '.json')

    if requested_device == "cuda" and not th.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    else:
        device = requested_device

    print(f"Training device: {device}")

    env = gym.wrappers.FlattenObservation(env) # Needed for Dict observation space

    # save NN weights at a given frequency
    checkpoints_path = os.path.join(root_dir, checkpoints_cfg.pop("dir"), alg, today_and_now)
    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoints_cfg.pop("save_freq"),
        save_path=checkpoints_path,
        name_prefix=name_prefix
    )

    tensorboard_path = os.path.join(root_dir, io_cfg["logging"]["dir"]) # You can check the learning curve by opening a new terminal and typing tensorboard --logdir=tensorboard_logs
    resume_from = rl_cfg.get("resume_from", None)
    alg_cls = ALGS[alg]

    # Load from checkpoints or instantiate model
    if resume_from is not None:
        model = alg_cls.load(resume_from, env)
    else:
        model = alg_cls( # Or SAC # PPO
            rl_cfg["policy"]["type"],
            env,
            verbose=1,
            tensorboard_log=tensorboard_path,
            policy_kwargs=rl_cfg["policy"]["kwargs"],
            device=device
        )

    model.learn(
        total_timesteps=int(float(rl_cfg["total_timesteps"])),
        tb_log_name=name_prefix,
        callback=checkpoint_callback,
        log_interval=io_cfg["logging"]["interval"]
    )

    # Save NN weights
    model.save(models_path)

