from src.test.configs import ArenaCfg

from typing import Dict
import pathlib

class Arena:
    def __init__(
            self,
            cfg: Dict
    ):
        self.cfg = ArenaCfg(cfg=cfg)

    @staticmethod
    def from_yaml(path_to_cfg: str | pathlib.Path) -> "Arena":
        return Arena(cfg=ArenaCfg.from_yaml(path_to_cfg=path_to_cfg).as_dict())