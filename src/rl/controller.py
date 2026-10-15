from python_vehicle_simulator.lib.control import IControl
from python_vehicle_simulator.lib.obstacle import Obstacle
from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.lib.path import PWLPath
from src.utils.normalize import normalize
from src.rl.configs import EnvCfg
from src.rl.wrapper import RLWrapper
from typing import List, Tuple, Dict, Optional, Any
from matplotlib.axes import Axes
import numpy as np, numpy.typing as npt, os, glob
from abc import ABC, abstractmethod
from src.rl.safety import ISafetyFilter
class RLTrajTrackingController(IControl, RLWrapper, ABC):
    model: Any
    dt: float                       # Provided in .yaml                       
    n_wpts: int                     # Provided in .yaml
    action_repeat: int              # Provided in .yaml
    wpts_space_multiplicator: int   # Provided in .yaml    
    max_steps: int                  # Provided in .yaml 
    simple_path: bool               # Provided in .yaml  

    def __init__(
            self,
            path_to_params: str,
            weights_filename: Optional[str] = None,
            env_config_filename: Optional[str] = None,
            initial_commands: Tuple[float, ...] = tuple(6*[0.0]),
            psf: Optional[ISafetyFilter] = None,
    ):
        super().__init__(initial_commands=np.array(initial_commands))
        
        if env_config_filename is None:
            yaml_files = glob.glob(os.path.join(path_to_params, "*.yaml"))
            if not yaml_files:
                raise FileNotFoundError(f"No YAML config files found in {path_to_params}")
            config_path = yaml_files[0]
            print(f"Auto-detected env config: {config_path}")
        else:
            config_path = os.path.join(path_to_params, env_config_filename)
        
        if weights_filename is None:
            zip_files = glob.glob(os.path.join(path_to_params, "*.zip"))
            if not zip_files:
                raise FileNotFoundError(f"No ZIP model files found in {path_to_params}")
            path_to_model = zip_files[0]
            print(f"Auto-detected model weights: {path_to_model}")
        else:
            path_to_model = os.path.join(path_to_params, weights_filename)

        self.cfg = EnvCfg.from_yaml(config_path)
        print(f"Loaded environment configuration from {config_path}")
        self.dp_mode = self.cfg["odm"]["vessel"]["dp_mode"]
        
        self.setup_env()
        self.init_observation_space()
        self.load_model(path_to_model)
        self.targets = []
        self.counter: int = self.action_repeat - 1
        self.psf = psf
        if self.psf is not None:
            self.psf.setup(self.dt * self.action_repeat, self.dp_mode) # filter runs at the RL decision rate
        
    def reset(self, initial_commands: npt.NDArray, seed: Optional[int] = None):
        self.prev = {'u': initial_commands, 'info': None}
        psf = getattr(self, "psf", None) # reset() is also called by IControl.__init__, before psf is set
        if psf is not None:
            psf.reset()

    def init_observation_space(self) -> None:
        self.load_ranges_from_cfg()

    def load_ranges_from_cfg(self) -> None:
        for key, val in self.cfg.observation_space.items():
            setattr(self, key + "_range", val)

    def setup_env(self) -> None:
        for key, val in self.cfg.as_dict().items():
            setattr(self, key, val)

    @abstractmethod
    def load_model(self, path_to_model: str) -> None:
        pass

    @property
    def n_active_thrusters(self) -> int:
        return 3 if self.dp_mode else 2

    def _get_obs(self, states: npt.NDArray, current: Current, wind: Wind, path: PWLPath, V_des: List[float], *args, **kwargs) -> npt.NDArray:
        if not isinstance(V_des, (list, np.ndarray)):
            V_des = [V_des] * self.n_wpts

        self.targets = path.get_target_wpts_from( # type: ignore
            states[0], states[1],
            self.action_repeat * self.dt * self.wpts_space_multiplicator * V_des[0],
            self.n_wpts
        )

        out = {}
        for obs_name in self.cfg.observation_space.keys():
            obs_range = getattr(self, obs_name + "_range")
            out[obs_name] = normalize(
                getattr(self, "get_" + obs_name)(states=states, current=current, V_des=V_des, targets=self.targets, n_active_thrusters=self.n_active_thrusters),
                obs_range["min"],
                obs_range["max"]
            ).astype(np.float32)

        # Concatenate in alphabetical order (matches FlattenObservation in training)
        return np.concatenate([out[key] for key in sorted(out.keys())]).astype(np.float32)

    def __get__(self, states_des: np.ndarray, states: np.ndarray, current: Current, wind: Wind, obstacles: List[Obstacle], target_vessels: List, path: PWLPath, V_des: List[float], *args, **kwargs) -> Tuple[np.ndarray, Dict]:
        """
        Compute control commands using the trained model.
        
        Args:
            states_des: Desired states
            states: Current states
            current: Current conditions
            wind: Wind conditions
            obstacles: List of obstacles
            target_vessels: List of target vessels
            path: Path object for trajectory tracking
            V_des: Desired speed
            
        Returns:
            Control commands and additional info
        """
        if path is None or V_des is None:
            return self.prev['u'], {}
        
        if not(self.counter == self.action_repeat - 1):
            self.counter += 1
            return self.prev['u'], self.prev['info']

        observation = self._get_obs(states, current, wind, path, self.n_wpts*[V_des], *args, **kwargs)

        # Retrieve action from NN (azimuth angles, thruster speeds)
        action, _ = self.model.predict(observation, deterministic=True)

        # reset counter
        self.counter = 0

        control_commands = self.map_action_to_command(action, n_active_thrusters=self.n_active_thrusters)

        info = {}
        if self.psf is not None:
            control_commands, info = self.psf(control_commands, states, path, V_des, current, wind)

        return control_commands, info
    
    def __plot__(self, ax:Axes, *args, verbose:int=0, **kwargs) -> Axes:
        if verbose >= 4:
            for target in self.targets: # target are in NE frame
                ax.scatter(target[1], target[0], c='red')
        return ax