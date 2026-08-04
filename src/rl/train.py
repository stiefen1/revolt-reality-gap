if __name__ == "__main__":
    from src.rl.env import TrajTrackingEnv
    from src.rl.configs import TrainCfg
    from typing import Dict

    import gymnasium as gym, torch as th
    from stable_baselines3.ppo import PPO
    from stable_baselines3.sac import SAC

    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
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

    cfg = TrainCfg.from_yaml(pathlib.Path(args.config))

    rl_cfg = cfg.rl
    io_cfg = cfg.io
    seed_cfg = cfg.as_dict()["seed"]
    proj_cfg = cfg.as_dict()["project"]
    checkpoints_cfg = io_cfg["checkpoints"]
    name_prefix = proj_cfg["experiment_name"]
    alg_cfg = rl_cfg["alg"]
    n_envs = rl_cfg.get("n_envs", 1)
    requested_device = cfg.as_dict()["device"]
    checkpoints_path = os.path.join(root_dir, checkpoints_cfg.pop("dir"), alg_cfg["name"], today_and_now)
    os.makedirs(pathlib.Path(checkpoints_path), exist_ok=True)

    # Create path for final model
    models_path = os.path.join(root_dir, io_cfg["final_model_dir"], alg_cfg["name"], today_and_now, name_prefix)
    os.makedirs(pathlib.Path(models_path).parent, exist_ok=True)

    # Export observation space (will be loaded at test time)
    cfg.save_to(str(models_path) + '.yaml') # where the final model parameters will be saved
    cfg.save_to(os.path.join(checkpoints_path, proj_cfg["experiment_name"] + ".yaml")) # where the checkpoints will be saved

    if requested_device == "cuda" and not th.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but not available. "
            "Check that the PyTorch version matches the cluster's CUDA driver (see nvidia-smi)."
        )
    else:
        device = requested_device

    print(f"Training device: {device}")

    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    env = make_vec_env(
        TrajTrackingEnv,
        n_envs=n_envs,
        seed=seed_cfg["global"],
        vec_env_cls=vec_env_cls,
        env_kwargs={"cfg": cfg.env},
        wrapper_class=gym.wrappers.FlattenObservation,
    )
    print(f"Vectorized env: {n_envs} workers ({vec_env_cls.__name__})")

    # save NN weights at a given frequency
    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoints_cfg.pop("save_freq"),
        save_path=checkpoints_path,
        name_prefix=name_prefix
    )

    tensorboard_path = os.path.join(root_dir, io_cfg["logging"]["dir"]) # You can check the learning curve by opening a new terminal and typing tensorboard --logdir=tensorboard_logs
    resume_from = rl_cfg.get("resume_from", None)
    alg_cls = ALGS[alg_cfg["name"]]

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
            device=device,
            **{key: float(val) for key, val in alg_cfg.get("hyperparams", {}).items()} # type: ignore
        )

    model.learn(
        total_timesteps=int(float(rl_cfg["total_timesteps"])),
        tb_log_name=name_prefix,
        callback=checkpoint_callback,
        log_interval=io_cfg["logging"]["interval"]
    )

    # Save NN weights
    model.save(models_path)
