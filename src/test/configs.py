from typing import Dict
import pathlib, yaml

class ArenaCfg:
    def __init__(
            self,
            cfg: Dict
    ):
        self.cfg = cfg

    @staticmethod
    def from_yaml(path_to_cfg: str | pathlib.Path) -> "ArenaCfg":
        with open(path_to_cfg, "r") as f:
            cfg = yaml.safe_load(f)
        return ArenaCfg(cfg=cfg)

    def as_dict(self) -> Dict:
        return self.cfg
