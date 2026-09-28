"""Exercise the train/test scripts with tiny environments and real PPO/SAC models."""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO, SAC

from src.rl import train, load_and_test
from src.rl.rarl import train_rarl, test_rarl
from src.utils.configs import load_config, load_model_config


class PlayerEnv(gym.Env):
    def __init__(self, role="protagonist", events=None):
        self.role = role
        self.events = events if events is not None else []
        self.adversary = self.protagonist = None
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({"state": self.action_space})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {"state": np.zeros(1, dtype=np.float32)}, {}

    def step(self, action):
        opponent = self.adversary if self.role == "protagonist" else self.protagonist
        self.events.append((self.role, None if opponent is None else opponent.num_timesteps))
        return {"state": np.zeros(1, dtype=np.float32)}, 1., True, False, {}


def kwargs(algorithm):
    result = dict(policy="MlpPolicy", device="cpu", seed=42, policy_kwargs={"net_arch": [8]})
    if algorithm == "SAC":
        result.update(buffer_size=32, batch_size=2, learning_starts=0)
    else:
        result.update(n_steps=4, batch_size=4, n_epochs=1)
    return result


def training_config(algorithm):
    parameters = kwargs(algorithm)
    return {
        "device": "cpu", "seed": {"global": 42}, "env": {"max_steps": 500},
        "io": {"final_model_dir": "models", "checkpoints": {"dir": "checkpoints", "save_freq": 4},
               "logging": {"dir": "tb_logs", "enabled": False, "interval": 100}},
        "rl": {"total_timesteps": 4, "alg": {"name": algorithm, "hyperparams": {
            key: value for key, value in parameters.items()
            if key not in ("policy", "policy_kwargs", "device")}},
            "policy": {"type": parameters["policy"], "kwargs": parameters["policy_kwargs"]}},
    }


class RunSavingTests(unittest.TestCase):
    def test_legacy_and_current_configs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "demo.yaml").write_text("rl: {alg: {name: SAC}}\n")
            for name in ("demo.zip", "demo_10000_steps.zip"):
                self.assertEqual(load_model_config(root / name)["rl"]["alg"]["name"], "SAC")
            cfg = {"rl": {"alg": {"name": "PPO"}}, "run": {"name": "PPO_original"}}
            (root / "train_config.yaml").write_text(yaml.safe_dump(cfg))
            self.assertEqual(load_model_config(root / "demo.zip"), cfg)
            (root / "round_001").mkdir()
            self.assertEqual(load_model_config(root / "round_001/protagonist.zip"), cfg)

    def check_layout(self, root, name, cfg):
        for parent in ("models", "checkpoints", "tb_logs", "episode_logs/train"):
            self.assertEqual(load_config(root / parent / name / "train_config.yaml"), cfg)

    def check_evaluations(self, root, name, expected_count, env_cfg):
        directory = root / "episode_logs/test" / name
        configs = list(directory.glob("test_config_*.yaml"))
        self.assertEqual(len(configs), expected_count)
        self.assertEqual(len(list(directory.glob("step_rewards_*.csv"))), expected_count)
        for config_path in configs:
            metadata = load_config(config_path)
            suffix = config_path.stem.removeprefix("test_config_")
            self.assertEqual(metadata["rewards_file"], f"step_rewards_{suffix}.csv")
            self.assertEqual(metadata["run_name"], name)
            self.assertEqual(metadata["env"], env_cfg)
            self.assertNotIn("config", metadata)
            with (directory / metadata["rewards_file"]).open() as f:
                self.assertEqual(list(csv.reader(f)), [
                    ["episode", "step", "reward"], ["1", "1", "1.0"], ["2", "1", "1.0"]])

    def test_normal_training_resume_and_evaluation(self):
        for algorithm, model_class in (("PPO", PPO), ("SAC", SAC)):
            with self.subTest(algorithm=algorithm), TemporaryDirectory() as temp:
                root = Path(temp)
                cfg = training_config(algorithm)
                original = deepcopy(cfg)
                with patch.object(train, "ROOT", root), \
                     patch.object(train, "TrajTrackingEnv", lambda cfg: PlayerEnv()), \
                     patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "3"}), \
                     redirect_stdout(io.StringIO()):
                    train.train(cfg)
                    self.assertEqual(cfg, original)
                    model_dir = next((root / "models").iterdir())
                    name = model_dir.name
                    self.assertRegex(name, rf"^{algorithm}_\d{{4}}(?:_\d{{2}}){{5}}_\d{{6}}_task3$")
                    saved = load_model_config(model_dir / "final.zip")
                    self.check_layout(root, name, saved)
                    self.assertTrue((root / "episode_logs/train" / name / "0.monitor.csv").is_file())
                    checkpoint = root / "checkpoints" / name / "model_4_steps.zip"
                    self.assertTrue(checkpoint.is_file())
                    if algorithm == "SAC":
                        self.assertTrue(checkpoint.with_name("model_replay_buffer_4_steps.pkl").is_file())
                        self.assertTrue((model_dir / "final_replay_buffer.pkl").is_file())

                    for resume_path in (checkpoint, model_dir / "final.zip"):
                        requested = deepcopy(cfg)
                        requested["rl"]["resume_from"] = str(resume_path)
                        requested["env"] = {"max_steps": 1}
                        before = set((root / "models").iterdir())
                        train.train(requested)
                        resumed_dir, = set((root / "models").iterdir()) - before
                        resumed_cfg = load_model_config(resumed_dir / "final.zip")
                        self.assertEqual(resumed_cfg["env"], cfg["env"])
                        self.assertEqual(resumed_cfg["run"]["resumed_from"], str(resume_path.resolve()))
                        model = model_class.load(resumed_dir / "final.zip")
                        self.assertEqual(model.num_timesteps, 8)
                        if algorithm == "SAC":
                            model.load_replay_buffer(resumed_dir / "final_replay_buffer.pkl")
                            # SB3 checkpoints run before the current transition is stored.
                            self.assertEqual(model.replay_buffer.size(), 7 if resume_path == checkpoint else 8)
                    self.assertEqual(load_model_config(model_dir / "final.zip"), saved)

                test_cfg = {"model_path": str(checkpoint), "env": {"max_steps": 2},
                            "evaluation": {"n_episodes": 2, "label": "a / b"},
                            "config": {"base": "missing.yaml"}}
                test_original = deepcopy(test_cfg)
                with patch.object(load_and_test, "ROOT", root), \
                     patch.object(load_and_test, "TrajTrackingEnv", lambda cfg, render_mode: PlayerEnv()), \
                     redirect_stdout(io.StringIO()):
                    load_and_test.evaluate_model(test_cfg)
                    load_and_test.evaluate_model(test_cfg)
                self.assertEqual(test_cfg, test_original)
                self.check_evaluations(root, name, 2, test_cfg["env"])
                self.assertEqual(len(list((root / "episode_logs/test" / name).glob("step_rewards_a_b_*.csv"))), 2)

    def test_rarl_round_checkpoints_and_evaluation(self):
        for protagonist in ("PPO", "SAC"):
            with self.subTest(protagonist=protagonist), TemporaryDirectory() as temp:
                root = Path(temp)
                cfg = training_config(protagonist)
                cfg["rl"] = {
                    "protagonist": cfg["rl"], "adversary": training_config("PPO")["rl"],
                    "rarl": {"rounds": 2, "protagonist_timesteps": 4,
                             "adversary_timesteps": 4, "force_limits": [1, 1, 1]},
                }
                events = []
                with patch.object(train_rarl, "ROOT", root), \
                     patch.object(train_rarl, "TrajTrackingDynamics"), \
                     patch.object(train_rarl, "ProtagonistEnv", lambda dynamics: PlayerEnv("protagonist", events)), \
                     patch.object(train_rarl, "AdversaryEnv", lambda dynamics: PlayerEnv("adversary", events)), \
                     patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "3"}), \
                     redirect_stdout(io.StringIO()):
                    train_rarl.train(cfg)
                self.assertEqual(events, [("protagonist", None)] * 4 + [("adversary", 4)] * 4
                                 + [("protagonist", 4)] * 4 + [("adversary", 8)] * 4)
                model_dir = next((root / "models").iterdir())
                name = model_dir.name
                label = "RARL_PPO" if protagonist == "PPO" else "RARL_SAC_vs_PPO"
                self.assertRegex(name, rf"^{label}_\d{{4}}(?:_\d{{2}}){{5}}_\d{{6}}_task3$")
                saved = load_model_config(model_dir / "protagonist.zip")
                self.check_layout(root, name, saved)
                for role, algorithm in (("protagonist", protagonist), ("adversary", "PPO")):
                    self.assertTrue((model_dir / f"{role}.zip").is_file())
                    self.assertTrue((root / "episode_logs/train" / name / f"{role}.monitor.csv").is_file())
                    for round_number in (1, 2):
                        path = root / "checkpoints" / name / f"round_{round_number:03d}" / f"{role}.zip"
                        self.assertEqual(load_model_config(path), saved)
                        model = {"PPO": PPO, "SAC": SAC}[algorithm].load(path)
                        self.assertEqual(model.num_timesteps, round_number * 4)
                self.assertFalse(list(root.rglob("*.pkl")))
                round_dir = root / "checkpoints" / name / "round_001"
                test_cfg = {"model_path": str(round_dir / "protagonist.zip"), "env": {"max_steps": 2},
                            "force_limits": [1, 1, 1], "evaluation": {"n_episodes": 2}}
                with patch.object(test_rarl, "ROOT", root), \
                     patch.object(test_rarl, "TrajTrackingDynamics"), \
                     patch.object(test_rarl, "ProtagonistEnv", lambda dynamics, adversary: PlayerEnv()), \
                     redirect_stdout(io.StringIO()):
                    test_rarl.evaluate_model(test_cfg)
                    test_cfg["adversary_model_path"] = str(round_dir / "adversary.zip")
                    test_rarl.evaluate_model(test_cfg)
                self.check_evaluations(root, name, 2, test_cfg["env"])
                directory = root / "episode_logs/test" / name
                for label in ("with_adversary", "no_adversary"):
                    self.assertEqual(len(list(directory.glob(f"step_rewards_{label}_*.csv"))), 1)


if __name__ == "__main__":
    unittest.main()
