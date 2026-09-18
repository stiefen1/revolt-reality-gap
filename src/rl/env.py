import gymnasium as gym, numpy as np, numpy.typing as npt, os, json
from typing import Dict, LiteralString, Optional, Tuple, List, Literal
from python_vehicle_simulator.lib.weather import Wind, Current
from python_vehicle_simulator.utils.math_fn import ssa
from python_vehicle_simulator.utils.math_fn import Rzyx
from python_vehicle_simulator.lib.thruster import ROTATION_MATRIX
from python_vehicle_simulator.lib.path import PWLPath

from python_vehicle_simulator.vehicles.revolt3 import ReVolt3, RevoltThrusterParameters, RevoltParameters3DOF

from src.utils.normalize import normalize
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from src.vessel.navigation import NavigationRevolt
from src.rl.configs import EnvCfg
from src.rl.wrapper import RLWrapper

DEFAULT_CENTER_NE = (0, 0)

# Sampled operational-domain keys (odm.vessel.<group>.<key>) -> RevoltParameters3DOF / RevoltThrusterParameters fields.
# Anything not listed in the config keeps its nominal value, so configs without these groups behave as before.
HULL_KEYS = {k: k for k in ("m", "mp", "volume", "volume_iz", "cx", "cy", "cn", "proj_area_f", "proj_area_l", "rg", "rp")}
HYDRODYNAMIC_KEYS = {"X_u_dot": "Xudot", "Y_v_dot": "Yvdot", "Y_r_dot": "Yrdot", "N_v_dot": "Nvdot",
                     "X_u": "Xu", "Y_v": "Yv", "Y_r": "Yr", "N_v": "Nv", "N_r": "Nr"}
ACTUATOR_KEYS = ("T_n", "T_a")


def _sampled_value(node):
    return node["value"] if isinstance(node, dict) and "value" in node else node


def build_vessel_params(odm_vessel: Dict) -> Tuple[RevoltParameters3DOF, RevoltThrusterParameters]:
    """
    Build per-episode vessel and thruster parameters from a sampled operational domain model.

    odm_vessel: the sampled `odm.vessel` node. Optional groups: `hull`, `HydrodynamicParameters`, `actuators`.
    """
    kwargs = {}
    for group, mapping in (("hull", HULL_KEYS), ("HydrodynamicParameters", HYDRODYNAMIC_KEYS)):
        for key, node in (odm_vessel.get(group) or {}).items():
            if key not in mapping:
                raise ValueError(f"odm.vessel.{group}.{key} is not supported. Supported: {sorted(mapping)}")
            value = _sampled_value(node)
            kwargs[mapping[key]] = np.asarray(value, float) if key in ("rg", "rp") else float(value)
    vessel_params = RevoltParameters3DOF(**kwargs)

    # Damping must stay dissipative: x^T D x > 0 for all x
    min_eig = np.linalg.eigvalsh(0.5 * (vessel_params.D + vessel_params.D.T)).min()
    if min_eig <= 0:
        raise ValueError(f"Sampled damping matrix is not positive definite (min eigenvalue {min_eig:.2f}). "
                         f"Check the ranges in odm.vessel.HydrodynamicParameters. D =\n{vessel_params.D}")

    actuators_params = RevoltThrusterParameters()
    for key, node in (odm_vessel.get("actuators") or {}).items():
        if key not in ACTUATOR_KEYS:
            raise ValueError(f"odm.vessel.actuators.{key} is not supported. Supported: {list(ACTUATOR_KEYS)} "
                             f"(thrust effectiveness is randomized through theta / fault_params instead of k_pos)")
        value = np.broadcast_to(np.asarray(_sampled_value(node), float), actuators_params.T_n.shape).copy()
        setattr(actuators_params, key, value)

    return vessel_params, actuators_params

class TrajTrackingEnv(gym.Env, RLWrapper):
    dt: float                       # Provided in .yaml                       
    n_wpts: int                     # Provided in .yaml
    action_repeat: int              # Provided in .yaml
    wpts_space_multiplicator: int   # Provided in .yaml    
    max_steps: int                  # Provided in .yaml 
    simple_path: bool               # Provided in .yaml     
    reward_params: Dict             # Provided in .yaml     
    metadata = {"render_modes": ["human"], "render_fps": 30}
    actuators_params = RevoltThrusterParameters()

    def __init__(
            self,
            cfg: Dict,
            render_mode:Optional[Literal['human']] = None,
            map_bounds: float = 25,
            initial_angle_range: Tuple[float, float] = (-180, 180),
            fault_params: Tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    ):
        """
        Gymnasium navigation environment for vessel control.
        
        own_vessel:     Vessel to be controlled
        target_vessels: List of other vessels in environment
        obstacles:      List of obstacles to avoid
        wind:           Wind disturbance model
        current:        Current disturbance model
        render_mode:    Visualization mode ('human' or None)
        map_bounds:     Map boundary limits for rendering (±map_bounds for both x and y)
        """
        self.cfg = EnvCfg(cfg=cfg)
        self.map_bounds = map_bounds
        self.initial_angle_range = initial_angle_range
        self.base_fault_params = np.array(fault_params, float)
        self.fault_params = self.base_fault_params.copy()
        self.path_params = self.cfg["odm"]["guidance"]
        self.dp_mode = self.cfg["odm"]["vessel"]["dp_mode"]

        # Weather ranges
        self.current_speed_range = self.cfg["odm"]["current"]["speed"]
        self.current_angle_range = self.cfg["odm"]["current"]["angle"]

        # Target speed range
        ts = self.cfg["odm"]["vessel"]["target_speed"]
        self.V_range = (ts["min"], ts["max"])      # by key, not by the order the yaml happens to list them

        self._step = 0 # Current step (for plot purpose)
        self.render_mode = render_mode

        self.setup_env() # overrides default arguments with those provided in cfg
        self.init_action_space()
        self.init_observation_space() # override arguments provided in cfg (.json has priority over .yaml) 

        # Rendering 
        self.fig = None
        self.ax = None
        self.vessel_plot = None

    def reset(self, seed: int | None = None, options: Dict | None = None) -> Tuple[Dict, Dict]:
        """
        Start a new episode.

        seed:       Random seed for reproducible episodes
        options:    Additional configuration (unused)

        Returns:
            Tuple: (observation, info) for the initial state
        """
        # IMPORTANT: Must call this first to seed the random number generator.
        # Gymnasium convention: seed only on the first reset (or when given); np_random persists across episodes.
        super().reset(seed=seed, options=options)

        # One seed per episode drives everything stochastic below (scenario, path, initial state, sensors,
        # wind, current). An explicit seed reproduces exactly that episode; otherwise it is drawn from np_random,
        # so consecutive episodes differ and parallel workers (seeded with seed+rank) differ.
        self.episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        seed = self.episode_seed

        # Sample scenario
        self.cfg.reset(seed=seed)
        scenario = self.cfg(n=1)[0]
        odm = scenario["odm"]
        current_cfg = odm["current"]
        wind_cfg = odm["wind"]

        # Reset own vessel with this episode's (possibly randomized) parameters
        self.vessel_params, self.vessel_actuators_params = build_vessel_params(odm["vessel"])
        self.fault_params = self.sample_fault_params(odm["vessel"])
        self.own_vessel = ReVolt3(self.dt, vessel_params=self.vessel_params, actuators_params=self.vessel_actuators_params)

        # self.map_bounds
        x_init_min = np.array([-1+DEFAULT_CENTER_NE[0], -1+DEFAULT_CENTER_NE[1], 0, 0, 0, -np.pi, 
                               -self.V_range[1], -self.V_range[1]/10, 0, 0, 0, -0.1,
                               *self.actuators_params.alpha_min,
                               *self.actuators_params.speed_min])
        x_init_max = np.array([1+DEFAULT_CENTER_NE[0], 1+DEFAULT_CENTER_NE[1], 0, 0, 0, np.pi, 
                               self.V_range[1], self.V_range[1]/10, 0, 0, 0, 0.1,
                               *self.actuators_params.alpha_max,
                               *self.actuators_params.speed_max])
        
        self.own_vessel.reset(random=True, seed=seed, x_min=x_init_min, x_max=x_init_max)
        self.initial_state = self.cfg["odm"]["vessel"].get("initial_state", "random")
        self.prev_states = self.own_vessel.states.copy()

        # Sampled covariance is the noise the sensors actually produce; the EKF keeps its nominal R
        R_meas = np.diag(odm["navigation"]["states"]["noise_covariance"]["value"])
        self.own_vessel.navigation=NavigationRevolt(
                                        self.own_vessel.states,
                                        dt=self.dt,
                                        seed=seed,
                                        R_meas=R_meas,
                                        dp_mode=self.dp_mode,
                                        # The state estimator only knows the nominal model, never the randomized one
                                        vessel_params=RevoltParameters3DOF(),
                                        actuators_params=RevoltThrusterParameters(),
                                    )

        
        self.sample_new_path(smooth_radius=odm["guidance"]["smooth_radius"], seed=seed)
        self.init_target_speeds(odm["vessel"]["target_speed"]["value"])
        self.update_target_speed()

        if self.initial_state == "rest":
            # Start at rest on the path, bow along it (as in scripts/nmpc_tracking.py). Position keeps the random
            # +-1 m offset; velocities, azimuths and propeller speeds are zero. Used by evaluation suites so that
            # controllers designed to start on the path (NMPC) can be compared on the same episodes as the policy.
            s = self.own_vessel.states.copy()
            s[6:18] = 0.0
            tg = np.asarray(self.get_target_wpts())
            s[5] = np.arctan2(tg[1, 1] - tg[0, 1], tg[1, 0] - tg[0, 0]) if len(tg) > 1 else 0.0
            self.own_vessel.states = s
            self.own_vessel.navigation.reset(s, seed=seed)
            self.prev_states = s.copy()
        elif self.initial_state != "random":
            raise ValueError(f"odm.vessel.initial_state must be 'random' or 'rest', got {self.initial_state!r}")

        # Sample wind current values
        self.wind = Wind(
            wind_cfg["angle"]["value"],
            wind_cfg["speed"]["value"],
            attraction_beta=wind_cfg["angle"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_beta=wind_cfg["angle"]["ornstein_uhlenbeck"]["amplitude"],
            attraction_norm=wind_cfg["speed"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_norm=wind_cfg["speed"]["ornstein_uhlenbeck"]["amplitude"],
            dt=self.dt,
            seed=seed
        )

        self.current = Current(
            current_cfg["angle"]["value"],
            current_cfg["speed"]["value"],
            attraction_beta=current_cfg["angle"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_beta=current_cfg["angle"]["ornstein_uhlenbeck"]["amplitude"],
            attraction_norm=current_cfg["speed"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_norm=current_cfg["speed"]["ornstein_uhlenbeck"]["amplitude"],
            dt=self.dt,
            seed=seed
        )

        observation = self._get_obs()
        info = self._get_info()

        # Reset figure
        self.fig = None
        self.ax = None
        self.vessel_plot = None

        # Reset step (for plot purpose)
        self._step = 0

        return observation, info

    def step(self, action) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one timestep within the environment.

        action:     Action to take (normalized to [-1,1])    (6,)

        Returns:
            Tuple: (observation, reward, terminated, truncated, info)
        """
        self._step += 1

        # Step vessels
        for _ in range(self.action_repeat):
            self.own_vessel.step(self.current, self.wind, [], [], control_commands=self.map_action_to_command(action, n_active_thrusters=self.n_active_thrusters), theta=self.fault_params)
            self.wind.step()
            self.current.step()
        
        # Reward result of action
        reward = self.reward()

        # Get observation
        observation = self._get_obs()

        # might be useful for collision avoidance but unused here
        terminated = False

        # Whether episode end was reached or not
        truncated = self._step >= self.max_steps
        
        info = self._get_info()
        self.update_target_speed()

        self.prev_states = self.own_vessel.states.copy()

        return observation, reward, terminated, truncated, info

    #############################################
    ##### GET OBSERVATIONS FROM ENVIRONMENT #####
    ##### (methods defined in ObservationsMixin) #
    #############################################

    def sample_fault_params(self, odm_vessel: Dict) -> np.ndarray:
        """
        Per-episode fault vector theta. `odm.vessel.propeller_effectiveness` (scalar or one value per thruster,
        typically a {min, max} node sampled with the episode) scales theta[3:6], the propeller effectiveness the
        simulator applies to the thrust; the fixed `fault_params` given to the constructor is the base. The EKF
        and the NMPC never see theta, which is the point.
        """
        theta = np.array(self.base_fault_params, float)
        node = odm_vessel.get("propeller_effectiveness")
        if node is not None:
            eff = np.broadcast_to(np.asarray(_sampled_value(node), float), (3,))
            if np.any(eff < 0.0) or np.any(eff > 1.0):
                raise ValueError(f"odm.vessel.propeller_effectiveness must be in [0, 1], got {eff}")
            theta[3:6] = theta[3:6] * eff
        return theta

    def sample_new_path(self, smooth_radius: float, max_iter: int = 100, seed: Optional[int] = None) -> None:
        # Sample a new path
        valid = False
        for k in range(max_iter):
            self.straight_path: PWLPath = PWLPath.sample(
                **self.path_params,
                initial_angle=float(self.np_random.uniform(*self.initial_angle_range)),
                seed=seed + 10_000 * k
            ) # type: ignore
            self.path = self.straight_path.smooth(smooth_radius)
            if not(self.simple_path) or self.path.is_simple():
                valid = True
                break

        assert valid, f"No valid path found."

    def update_target_speed(self) -> None:
        target_wpts = self.get_target_wpts()
        self.V_des = []
        for target_wpt in target_wpts:
            next_idx = self.straight_path.get_next_waypoint_index(self.straight_path.progression(target_wpt[0], target_wpt[1]))
            self.V_des.append(self.V_des_along_path[next_idx - 1])

    def init_target_speeds(self, desired_speed: float) -> None:
        """
        Init all target speeds along the path beforehand, to input target speed at next local waypoint into observation space
        """
        n_global_wpts = self.straight_path.waypoints.shape[0]
        self.V_des_along_path = np.clip(
            self.np_random.normal(
                desired_speed, 
                (self.V_range[1]-self.V_range[0])/6, # standard deviation = range / 6
                size=n_global_wpts - 1 # N wpts lead to N-1 segments
            ),
            self.V_range[0],
            self.V_range[1]
        )
        self.V_des = [self.V_des_along_path[0]]

    def reward(self) -> float:
        """
        Compute reward based on distance to target, power consumption and fault diagnosis performance (to be implemented)
        
        Returns:
            float: Reward value (higher is better)
        """
        d = self.dist_to_target()
        se = self.speed_error()
        p = self.weighted_power_consumption()

        return self.reward_params["mu_path"] * np.exp(-d*self.reward_params["lambda_path"]) * (
                1 + self.reward_params["mu_speed"] * np.exp(-se*self.reward_params["lambda_speed"]) * (
                1 + self.reward_params["mu_power"] * np.exp(-p*self.reward_params["lambda_power"])
                )
            )
    
    def speed_error(self) -> float:
        return np.abs(np.linalg.norm(self.own_vessel.states[6:8]).astype(float) - self.V_des[0])

    def dist_to_target(self) -> float:
        """
        Calculate Euclidean distance to target path.
        
        Returns:
            float: Distance to path in meters
        """
        ne = np.array(self.own_vessel.eta.neyaw[0:2])
        closest_ne = self.path.closest_point(ne[0], ne[1]) # type: ignore
        target = np.array([closest_ne[1], closest_ne[0]])
        return np.linalg.norm(ne-target) # type: ignore
    
    def weighted_power_consumption(self, w: Optional[npt.NDArray] = None) -> float:
        if w is None:
            w = np.diag(np.concatenate([
                50 / (self.actuators_params.alpha_max - self.actuators_params.alpha_min)**2, # 10 / ...
                1 / (self.actuators_params.speed_max - self.actuators_params.speed_min)**2,
            ])) / 100.0

        dx = np.concatenate([self.own_vessel.states[12:15] - self.prev_states[12:15], self.own_vessel.states[15:18]])
        return float((dx @ w @ dx))
    
    def get_target_wpts(self) -> List[Tuple[float, float, float]]:
        # v_average = np.mean(self.V_range).astype(float)
        return self.path.get_target_wpts_from( # type: ignore
            self.own_vessel.states[0],
            self.own_vessel.states[1],
            self.action_repeat*self.dt*self.wpts_space_multiplicator*self.V_des[0],
            self.n_wpts
        )

    def _get_obs(self) -> Dict:
        """
        Convert internal state to normalized observation format.
        
        Returns:
            Dict: Normalized observations 
        """
        states = self.own_vessel.navigation.prev["states"] # type: ignore
        current: Current = self.own_vessel.navigation.prev["current"] or self.current
        self.targets = self.get_target_wpts()

        out = {}
        for obs_name in self.cfg.observation_space.keys():
            obs_range = getattr(self, obs_name + "_range")
            out = out | {
                obs_name: normalize(
                    getattr(self, "get_" + obs_name)(states=states, current=current, V_des=self.V_des, targets=self.targets, n_active_thrusters=self.n_active_thrusters),
                    obs_range["min"],
                    obs_range["max"]
                ).astype(np.float32)
            }
        return out

    def init_observation_space(self) -> None:
        """
        Initialize observation space with normalized ranges.
        
        Sets up Dict observation space with bounds [-1,1] for all components
        and defines mapping ranges for normalization.
        """
        out: dict[str, gym.spaces.Box]= {}
        for key, val in self.cfg.observation_space.items():
            out = out | {
                key: gym.spaces.Box(-1.0, 1.0, shape=val["min"].shape, dtype=np.float32) # Observation space is normalized to enhance learning stability
                }
        self.observation_space = gym.spaces.Dict(spaces=out) # type: ignore
        self.load_ranges_from_cfg()

    def load_ranges_from_cfg(self) -> None:
        for key, val in self.cfg.observation_space.items():
            setattr(self, key + "_range", val)

    def setup_env(self) -> None:
        for key, val in self.cfg.as_dict().items():
            setattr(self, key, val)

    def _get_info(self) -> Dict:
        """
        Per-step task metrics (true state, not the estimate). Used by the evaluator and the recorder;
        Stable-Baselines3 also exposes them through the Monitor wrapper.
        """
        states = self.own_vessel.states
        return {
            "cross_track_error": float(self.dist_to_target()),
            "speed_error": float(self.speed_error()),
            "power": float(self.weighted_power_consumption()),
            "progress": float(self.path.progression(states[0], states[1])),      # 0..1 along the smoothed path
            "progress_m": float(self.path.progression(states[0], states[1]) * self.path.length),
            "speed": float(np.linalg.norm(states[6:8])),
            "target_speed": float(self.V_des[0]),
            "episode_seed": self.episode_seed,
        }

    def init_action_space(self) -> None:
        """
        Initialize action space with normalized range [-1,1].
        
        Sets up Box action space matching vessel's control input dimensions.
        """
        # Observation space is normalized to enhance learning stability
        self.action_space = gym.spaces.Box(
            -np.ones(shape=(2 * self.n_active_thrusters,)), # 2 action per azimuth thrusters
            +np.ones(shape=(2 * self.n_active_thrusters,))
        ) # action space is -1, +1

    @property
    def n_active_thrusters(self) -> int:
        return 3 if self.dp_mode else 2
        
    def render(self, mode=None):
        """
        Render the environment for visualization.
        
        mode:       Render mode ('human' for matplotlib visualization)
        
        Creates and updates a 2D plot showing vessel position and target.
        """
        mode = mode or self.render_mode
        if mode not in ("human",):
            return

        if self.fig is None or self.ax is None:
            self.fig = plt.figure()
            self.ax = self.fig.add_subplot(111)
            self.vessel_plot, = self.ax.plot([], [], label='Vessel')
            self.actuators_plot: List[Line2D] = [self.ax.plot([], [], label=f'Th{i}')[0] for i in range(self.n_active_thrusters)]
            self.waypoints_plot = self.ax.scatter([], [], label='waypoints')
            self.ax.set_aspect('equal', adjustable='box')
            self.ax.plot(self.path.waypoints[:, 1], self.path.waypoints[:, 0], c='red') # type: ignore
            self.ax.set_xlabel('East')
            self.ax.set_ylabel('North')

            # Create arrow plots for wind and current using axis coordinates
            wind_coords = self.wind.get_arrow_coords(self.ax, 0)
            current_coords = self.current.get_arrow_coords(self.ax, 1)
            
            self.wind_arrow = self.ax.annotate('', xy=(wind_coords[2], wind_coords[3]), 
                                              xytext=(wind_coords[0], wind_coords[1]),
                                              xycoords='axes fraction', textcoords='axes fraction',
                                              arrowprops=dict(arrowstyle='->', color='red', lw=2))
            self.current_arrow = self.ax.annotate('', xy=(current_coords[2], current_coords[3]), 
                                                 xytext=(current_coords[0], current_coords[1]),
                                                 xycoords='axes fraction', textcoords='axes fraction',
                                                 arrowprops=dict(arrowstyle='->', color='blue', lw=2))
            
            # Add text labels for wind and current
            self.wind_text = self.ax.text(wind_coords[2] + 0.02, wind_coords[3] + 0.02,
                                         f'Wind: {self.wind.norm:.1f} m/s',
                                         transform=self.ax.transAxes, fontsize=10, color='red',
                                         bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
            self.current_text = self.ax.text(current_coords[2] + 0.02, current_coords[3] + 0.02,
                                            f'Current: {self.current.norm:.1f} m/s',
                                            transform=self.ax.transAxes, fontsize=10, color='blue',
                                            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
                
            self.ax.legend()
            plt.ion()
            plt.show()

        waypoints = np.array(self.get_target_wpts())

        # waypoints should be in format [[x1,y1], [x2,y2], ...] but path returns [[n1,e1], [n2,e2], ...]
        # Convert from North,East to East,North for plotting
        self.waypoints_plot.set_offsets(np.flip(waypoints[:, 0:2]))
        self.vessel_plot.set_data(*self.own_vessel.geometry_for_2D_plot) # type: ignore
        for i, actuator_plot in enumerate(self.actuators_plot):
            envelope = (ROTATION_MATRIX(self.own_vessel.states[12 + i]) @ self.actuators_params.geometries[i].T) + self.actuators_params.xy[i].reshape(-1, 1)
            envelope_in_ned_frame = Rzyx(*self.own_vessel.eta.to_numpy()[3:6].tolist())[0:2, 0:2] @ envelope + self.own_vessel.eta.to_numpy()[0:2, None]
            actuator_plot.set_data(envelope_in_ned_frame[1, :], envelope_in_ned_frame[0, :])

        # Keep the view centred on the vessel (map_bounds = half-width of the window in metres)
        north, east = self.own_vessel.states[0], self.own_vessel.states[1]
        self.ax.set_xlim(east - self.map_bounds, east + self.map_bounds)
        self.ax.set_ylim(north - self.map_bounds, north + self.map_bounds)

        # Update wind and current arrows
        wind_coords = self.wind.get_arrow_coords(self.ax, 0)
        current_coords = self.current.get_arrow_coords(self.ax, 1)
        
        self.wind_arrow.xy = (wind_coords[2], wind_coords[3])
        self.wind_arrow.xytext = (wind_coords[0], wind_coords[1])
        self.current_arrow.xy = (current_coords[2], current_coords[3])
        self.current_arrow.xytext = (current_coords[0], current_coords[1])
        
        # Update text labels
        self.wind_text.set_position((wind_coords[2] + 0.02, wind_coords[3] + 0.02))
        self.wind_text.set_text(f'Wind: {self.wind.norm:.1f} m/s')
        self.current_text.set_position((current_coords[2] + 0.02, current_coords[3] + 0.02))
        self.current_text.set_text(f'Current: {self.current.norm:.1f} m/s')

        self.ax.set_title(f"Step: {self._step} | Time: {self._step * self.action_repeat * self.dt} | V_des: {self.V_des[0]:.1f} | V: {np.linalg.norm(self.own_vessel.states[6:8]):.1f}")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


# # Register the environment so we can create it with gym.make()
# gym.register(
#     id="gymnasium_env/GymNavEnv-v0",
#     entry_point=GymNavEnv,
#     max_episode_steps=300,  # Prevent infinite episodes
# )

def check_environment() -> None:
    """
    Validate environment implementation using gymnasium checker.
    
    Creates test environment and runs standard validation checks
    to ensure compatibility with RL training frameworks.
    """
    from gymnasium.utils.env_checker import check_env
    from src.rl.configs import TrainCfg

    cfg = TrainCfg.from_yaml("configs/train.yaml")
    
    env = TrajTrackingEnv(
        cfg=cfg.env,
        render_mode='human'
    )

    # This will catch many common issues
    try:
        check_env(env)
        print("Environment passes all checks!")
    except Exception as e:
        print(f"Environment has issues: {e}")

    # Run an episode
    obs, info = env.reset()
    print("first observation returned by reset: ", obs)
    
    for step in range(500):
        action = env.action_space.sample()  # Random action
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        print(f"Step {step}: reward={reward:.3f}, distance={env.dist_to_target():.1f}m")
        
        if terminated or truncated:
            print(f"Episode ended at step {step}")
            env.reset()
            # break
    
    plt.show(block=True)  # Keep plot open

if __name__=="__main__":
    check_environment()
