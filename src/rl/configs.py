from typing import List, Dict, Optional, Any
from pathlib import Path

from src.utils.configs import load_config
from src.utils.random import set_seed
from src.utils.node import sample_node

import numpy as np, json, yaml, os

class EnvCfg:
    cfg: Dict
    path_to_cfg: Path
    base_seed: int

    def __init__(
            self,
            cfg: Dict,
    ):
        self.cfg = cfg
        self.reset(seed=self.cfg["odm"].get("seed", 42))
        self.rng = np.random.default_rng(self.cfg["odm"].get("seed", 42))
    @staticmethod
    def from_yaml(path_to_cfg: Path | str) -> "EnvCfg":
        if isinstance(path_to_cfg, str):
            path_to_cfg = Path(path_to_cfg)
        return EnvCfg(cfg=load_config(path_to_cfg)["env"])

    def reset(self, seed: Optional[int] = None) -> None:
        set_seed(seed=seed)

        if seed is not None:
            self.base_seed = seed
            self.rng = np.random.default_rng(seed)

        # __call__ advances this before generating each scenario.
        self.scenario_seed = self.base_seed - 1
        
    def sample_scenario(self, seed: int) -> Dict:
        rng = np.random.default_rng(seed)
        return sample_node(rng, self.cfg)

    def __getitem__(self, item: Any) -> Any:
        return self.cfg[item]

    def __call__(self, n: int = 1, save_dir: Optional[str] = None, filenames: str = 'scenario_') -> List[Dict]:
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
        
        scenarios = []
        for i in range(n):
            self.scenario_seed += 1
            scenario = self.sample_scenario(seed=self.scenario_seed)
            if save_dir is not None:
                with open(os.path.join(save_dir, filenames + str(i) + '.json'), "w") as f:
                    json.dump(scenario, f, indent=4)
            scenarios.append(scenario)
        return scenarios

    @property
    def observation_space(self) -> Dict:
        out = {}
        for key, val in self.cfg["observation_space"].items():
            out = out | {key: {"min": np.atleast_1d(np.asarray(val[0], dtype=np.float32)), "max": np.atleast_1d(np.asarray(val[1], dtype=np.float32))}}
        return out

    def as_dict(self) -> Dict:
        return self.cfg


class TrainCfg:
    def __init__(
            self,
            cfg: Dict
    ):
        self.cfg = cfg

    @staticmethod
    def from_yaml(path_to_cfg: Path | str) -> "TrainCfg":
        if isinstance(path_to_cfg, str):
            path_to_cfg = Path(path_to_cfg)
        return TrainCfg(cfg=load_config(path_to_cfg))

    def save_to(self, path: Path | str) -> None:
        with open(path, "w") as f:
            yaml.dump(self.cfg, f, sort_keys=False, default_flow_style=None)

    @property
    def env(self) -> Dict:
        return self.cfg["env"]

    @property
    def hpc(self) -> Dict:
        return self.cfg["hpc"]

    @property
    def rl(self) -> Dict:
        return self.cfg["rl"]

    @property
    def io(self) -> Dict:
        return self.cfg["io"]

    def as_dict(self) -> Dict:
        return self.cfg

if __name__ == "__main__":
    import os
    sg = EnvCfg.from_yaml("configs/train.yaml")
    scenarios = sg(n=10, save_dir=os.path.join('scenarios'), filenames='test_')
    print(scenarios[-1])
