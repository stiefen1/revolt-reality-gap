from typing import Dict, List, Optional
from src.utils.configs import load_config
import pathlib, yaml, glob, os

class ArenaCfg:
    def __init__(
            self,
            cfg: Dict
    ):
        self.cfg = cfg

    @staticmethod
    def from_yaml(path_to_cfg: str | pathlib.Path) -> "ArenaCfg":
        return ArenaCfg(cfg=load_config(pathlib.Path(path_to_cfg)))

    def save_to(self, path: str | pathlib.Path) -> None:
        with open(path, "w") as f:
            yaml.dump(self.cfg, f, sort_keys=False, default_flow_style=None)

    def as_dict(self) -> Dict:
        return self.cfg

    @property
    def agents(self) -> List[Dict]:
        agents_raw: Optional[List[Dict]] = self.cfg.get("agents", None)
        assert isinstance(agents_raw, list) and len(agents_raw) > 0, "'agents' must be a non-empty list in the arena configuration"

        agents: List[Dict] = []
        for agent_raw in agents_raw:
            if 'ids' in agent_raw.keys():
                ids_range = agent_raw['ids']
                ids = [k for k in range(ids_range[0], ids_range[1] + 1)]
                paths = [str(pathlib.Path(f).resolve()) for f in pathlib.Path(agent_raw["path"]).iterdir() if f.is_dir()]
                print(f"Found {len(paths)} sub-folders in {agent_raw['path']}")
                for id, path in zip(ids, paths):
                    yaml_files_inside_target_folder = [str(f.resolve()) for f in pathlib.Path(path).iterdir() if f.suffix.lower() in ['.yaml', '.yml']]
                    cfg = load_config(pathlib.Path(yaml_files_inside_target_folder[0]))
                    agents.append(
                        {
                            'id': id,
                            'type': 'rl',
                            'name': f"cfg{int(id)}",
                            'alg': cfg['rl']['alg']['name'],
                            'path_to_params': path
                        }
                    )
            elif 'id' in agent_raw.keys():
                agents.append(agent_raw)
        return agents

    @property
    def env(self) -> Dict:
        return self.cfg["env"]

    @property
    def n_rounds(self) -> int:
        return int(self.cfg["project"]["n_rounds"])

    @property
    def n_workers(self) -> int:
        return int(self.cfg["project"].get("n_workers", 1))

    @property
    def skip_seconds(self) -> float:
        return float(self.cfg["project"].get("skip_seconds", 0.0))

    @property
    def max_heading_error_deg(self) -> Optional[float]:
        value = self.cfg["project"].get("max_heading_error_deg")
        return None if value is None else float(value)

    @property
    def output_dir(self) -> pathlib.Path:
        project = self.cfg["project"]
        return pathlib.Path(project.get("output_root", "runs/")) / "arena" / project.get("experiment_name", "arena")
