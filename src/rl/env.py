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
from src.vessel.navigation import NavigationRevolt, Q_REVOLT, R_REVOLT
from src.rl.configs import EnvCfg
from src.rl.wrapper import RLWrapper

import pickle

DEFAULT_CENTER_NE = (0, 0)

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
        self.fault_params = np.array(fault_params)
        self.path_params = self.cfg["odm"]["guidance"]
        self.dp_mode = self.cfg["odm"]["vessel"]["dp_mode"]

        # Weather ranges
        self.current_speed_range = self.cfg["odm"]["current"]["speed"]
        self.current_angle_range = self.cfg["odm"]["current"]["angle"]
        
        self.debug = []
        # Target speed range
        self.V_range = tuple(self.cfg["odm"]["vessel"]["target_speed"].values())

        self._step = 0 # Current step (for plot purpose)
        self.render_mode = render_mode

        self.setup_env() # overrides default arguments with those provided in cfg
        self.init_action_space()
        self.init_observation_space() # override arguments provided in cfg (.json has priority over .yaml) 

        self.raw_meas = np.zeros(6)
        
        self.seed = 0
        self._episode_count = 0
        
        
        # Rendering 
        self.fig = None
        self.ax = None
        self.vessel_plot = None
        
        self.rng = np.random.default_rng(seed = 777)

    def reset(self, seed: int | None = None, options: Dict | None = None) -> Tuple[Dict, Dict]:
        """
        Start a new episode.

        seed:       Random seed for reproducible episodes
        options:    Additional configuration (unused)

        Returns:
            Tuple: (observation, info) for the initial state
        """
        # IMPORTANT: Must call this first to seed the random number generator
        super().reset(seed=seed, options=options)

        if seed is not None:
            self.seed = int(seed)
            self._episode_count = 0
        else:
            self._episode_count += 1
            self.seed = int(self.np_random.integers(2**32))

        # Sample scenario
        self.cfg.reset(self.seed)
        scenario = self.cfg(n=1)[0]
        odm = scenario["odm"]
        current_cfg = odm["current"]
        wind_cfg = odm["wind"]

        
        ###################################################
        #                DOMAIN RANDOMIZATION
        ##################################################
        
        #Initialize default vessel params, if not randomization is applied.

        default_vessel_params = RevoltParameters3DOF()
        default_actuators_params = RevoltThrusterParameters()
        
        #Hull-Parameters
        if(odm["vessel"]["hull"]["rg"]["used"]): rg = np.array(odm["vessel"]["hull"]["rg"]["value"]) #Dette funker fjell
        else: rg=default_vessel_params.rg    
        if(odm["vessel"]["hull"]["rp"]["used"]): rp = np.array(odm["vessel"]["hull"]["rp"]["value"])
        else: rp = default_vessel_params.rp
        if(odm["vessel"]["hull"]["m"]["used"]): m = odm["vessel"]["hull"]["m"]["value"]
        else: m = default_vessel_params.m
        if(odm["vessel"]["hull"]["volume"]["used"]): volume = odm["vessel"]["hull"]["volume"]["value"]
        else: volume = default_vessel_params.volume
        if(odm["vessel"]["hull"]["volume_iz"]["used"]): volume_iz = odm["vessel"]["hull"]["volume_iz"]["value"]
        else: volume_iz = default_vessel_params.volume_iz
        if(odm["vessel"]["hull"]["cx"]["used"]): cx = odm["vessel"]["hull"]["cx"]["value"] 
        else: cx = default_vessel_params.cx
        if(odm["vessel"]["hull"]["cy"]["used"]): cy = odm["vessel"]["hull"]["cy"]["value"]
        else: cy = default_vessel_params.cy
        if(odm["vessel"]["hull"]["cn"]["used"]): cn = odm["vessel"]["hull"]["cn"]["value"]
        else: cn = default_vessel_params.cn
        if(odm["vessel"]["hull"]["proj_area_f"]["used"]): proj_area_f = odm["vessel"]["hull"]["proj_area_f"]["value"]
        else: proj_area_f = default_vessel_params.proj_area_f
        if(odm["vessel"]["hull"]["proj_area_l"]["used"]): proj_area_l = odm["vessel"]["hull"]["proj_area_l"]["value"]
        else: proj_area_l = default_vessel_params.proj_area_l
        if(odm["vessel"]["hull"]["mp"]["used"]): mp = odm["vessel"]["hull"]["mp"]["value"]
        else: mp = default_vessel_params.mp

        #Actuators parameters: 
        if(odm["vessel"]["actuators"]["T_n"]["used"]): T_n = odm["vessel"]["actuators"]["T_n"]["value"]
        else: T_n = default_actuators_params.T_n
        if(odm["vessel"]["actuators"]["T_a"]["used"]): T_a = odm["vessel"]["actuators"]["T_a"]["value"]
        else: T_a = default_actuators_params.T_a
        if(odm["vessel"]["actuators"]["k_pos"]["used"]): k_pos = odm["vessel"]["actuators"]["k_pos"]["value"]
        else: k_pos = default_actuators_params.k_pos
        
        #Hydrodynamic Parameters:
        if(odm["vessel"]["HydrodynamicParameters"]["X_u_dot"]["used"]): Xudot = odm["vessel"]["HydrodynamicParameters"]["X_u_dot"]["value"]
        else: Xudot= default_vessel_params.Xudot
        if(odm["vessel"]["HydrodynamicParameters"]["Y_v_dot"]["used"]): Yvdot = odm["vessel"]["HydrodynamicParameters"]["Y_v_dot"]["value"]
        else: Yvdot= default_vessel_params.Yvdot
        if(odm["vessel"]["HydrodynamicParameters"]["Y_r_dot"]["used"]): Yrdot = odm["vessel"]["HydrodynamicParameters"]["Y_r_dot"]["value"]
        else: Yrdot= default_vessel_params.Yrdot
        if(odm["vessel"]["HydrodynamicParameters"]["N_v_dot"]["used"]): Nvdot = odm["vessel"]["HydrodynamicParameters"]["N_v_dot"]["value"]
        else: Nvdot= default_vessel_params.Nvdot
        if(odm["vessel"]["HydrodynamicParameters"]["X_u"]["used"]): Xu = odm["vessel"]["HydrodynamicParameters"]["X_u"]["value"]
        else: Xu= default_vessel_params.Xu
        if(odm["vessel"]["HydrodynamicParameters"]["Y_r"]["used"]): Yr = odm["vessel"]["HydrodynamicParameters"]["Y_r"]["value"]
        else: Yr= default_vessel_params.Yr
        if(odm["vessel"]["HydrodynamicParameters"]["Y_v"]["used"]): Yv = odm["vessel"]["HydrodynamicParameters"]["Y_v"]["value"]
        else: Yv= default_vessel_params.Yv
        if(odm["vessel"]["HydrodynamicParameters"]["N_v"]["used"]): Nv = odm["vessel"]["HydrodynamicParameters"]["N_v"]["value"]
        else: Nv= default_vessel_params.Nv
        if(odm["vessel"]["HydrodynamicParameters"]["N_r"]["used"]): Nr = odm["vessel"]["HydrodynamicParameters"]["N_r"]["value"]
        else: Nr = default_vessel_params.Nr
        
        # print("Xu", Xu)
        # print("Xudot", Xudot)
        # MASS_MATRIX_ENTRIES = np.array([-1.0, -1.0, -1.0, -1.0])
        # if(self.overwrite_mass_mat):
        #     e, f, g, h = [self.rng.uniform() for _ in range(4)]
        #     a = e*58 + 235
        #     b = f*65 + 275
        #     c = g*30.5 + 6
        #     d = h*126.37 + 266
        #     MASS_MATRIX_ENTRIES = np.array([a, b, c, d])
        #     self.MassMat = np.array([e, f, g, h])
            
            
        #NOT USED YET
        # X_uabs_u = odm["vessel"]["HydrodynamicParameters"]["X_uabs_u"]["value"]
        # Y_vabs_v = odm["vessel"]["HydrodynamicParameters"]["Y_vabs_v"]["value"]
        # Y_vabs_r = odm["vessel"]["HydrodynamicParameters"]["Y_vabs_r"]["value"]
        # Y_rabs_v = odm["vessel"]["HydrodynamicParameters"]["Y_rabs_v"]["value"]
        # Y_rabs_r = odm["vessel"]["HydrodynamicParameters"]["Y_rabs_r"]["value"]
        # N_vabs_v = odm["vessel"]["HydrodynamicParameters"]["N_vabs_v"]["value"]
        # N_vabs_r = odm["vessel"]["HydrodynamicParameters"]["N_vabs_r"]["value"]
        # N_rabs_v = odm["vessel"]["HydrodynamicParameters"]["N_rabs_v"]["value"]
        # N_rabs_r = odm["vessel"]["HydrodynamicParameters"]["N_rabs_r"]["value"]
        
        
        # creating instance of both vessel parameters, and also, actuator parameters based on DOMAIN RANDOMIZATION

        self.vessel_params = RevoltParameters3DOF(rg=rg, rp=rp, m=m, volume=volume, volume_iz=volume_iz, cx=cx, cy=cy, cn=cn, mp=mp,
                                                  Xu = Xu, Yv = Yv, Yr = Yr, Nv = Nv, Nr = Nr,
                                                  Xudot = Xudot, Yvdot=Yvdot, Yrdot = Yrdot, Nvdot = Nvdot,
                                                  proj_area_f=proj_area_f, proj_area_l=proj_area_l)

        self.actuators_params = RevoltThrusterParameters() #NOT SURE IF THIS SHOULD OVERWRITE; WHAT IS ALLREADY THERE; AND ALSO, HOW TO MAP T_n?
        self.actuators_params.k_pos = k_pos
        self.actuators_params.T_n = T_n
        self.actuators_params.T_a = T_a
        
        # These are the parameters, used in state estimation => DEFAULT USED

        self.vessel_params_navigation = RevoltParameters3DOF()

        self.actuators_params_navigation = RevoltThrusterParameters() 

        
        # Vessel and actuator parameters, are passed on. Further more, they are passed on to ReVolt3Dynamics. Which is used in the def step. 
        self.own_vessel = ReVolt3(self.dt, dp_mode=self.dp_mode, vessel_params=self.vessel_params, actuators_params=self.actuators_params)
        #self.own_vessel = ReVolt3(self.dt) #Use this if you want default values, and not domain randomization

        
        
        # self.map_bounds
        x_init_min = np.array([-1+DEFAULT_CENTER_NE[0], -1+DEFAULT_CENTER_NE[1], 0, 0, 0, -np.pi, 
                               -self.V_range[1], -self.V_range[1]/10, 0, 0, 0, -0.1,
                               *self.actuators_params.alpha_min,
                               *self.actuators_params.speed_min])
        x_init_max = np.array([1+DEFAULT_CENTER_NE[0], 1+DEFAULT_CENTER_NE[1], 0, 0, 0, np.pi, 
                               self.V_range[1], self.V_range[1]/10, 0, 0, 0, 0.1,
                               *self.actuators_params.alpha_max,
                               *self.actuators_params.speed_max])
        
        self.own_vessel.reset(random=True, seed=self.seed, x_min=x_init_min, x_max=x_init_max)
    
        self.prev_states = self.own_vessel.states.copy()

        nav_cfg = odm["navigation"]["states"]
        R_se = np.diag(nav_cfg["noise_covariance"]["value"])
        # Configs saved before these keys existed fall back to the defaults
        R_meas = np.diag(nav_cfg["measurement_noise_covariance"]["value"]) if "measurement_noise_covariance" in nav_cfg else R_REVOLT
        Q_se = np.diag(nav_cfg["process_noise_covariance"]["value"]) if "process_noise_covariance" in nav_cfg else Q_REVOLT

    
        self.own_vessel.navigation=NavigationRevolt(
                                        self.own_vessel.states,
                                        dt=self.dt,
                                        seed=self.seed,
                                        Q_se=Q_se,
                                        R_se=R_se,
                                        R_meas=R_meas,
                                        dp_mode=self.dp_mode,
                                        actuators_params=self.actuators_params_navigation,
                                        vessel_params=self.vessel_params_navigation
                                    )

        
        self.sample_new_path(smooth_radius=odm["guidance"]["smooth_radius"], seed=self.seed)
        self.init_target_speeds(odm["vessel"]["target_speed"]["value"])
        self.update_target_speed()

        # Sample wind current values
        self.wind = Wind(
            wind_cfg["angle"]["value"],
            wind_cfg["speed"]["value"],
            attraction_beta=wind_cfg["angle"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_beta=wind_cfg["angle"]["ornstein_uhlenbeck"]["amplitude"],
            attraction_norm=wind_cfg["speed"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_norm=wind_cfg["speed"]["ornstein_uhlenbeck"]["amplitude"],
            dt=self.dt,
            seed=self.seed
        )

        self.current = Current(
            current_cfg["angle"]["value"],
            current_cfg["speed"]["value"],
            attraction_beta=current_cfg["angle"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_beta=current_cfg["angle"]["ornstein_uhlenbeck"]["amplitude"],
            attraction_norm=current_cfg["speed"]["ornstein_uhlenbeck"]["attraction"],
            amplitude_norm=current_cfg["speed"]["ornstein_uhlenbeck"]["amplitude"],
            dt=self.dt,
            seed=self.seed
        )

        self.action_ = np.array([0,0,0,0])
        observation = self._get_obs()
        info = self._get_info()

        # Reset figure
        self.fig = None
        self.ax = None
        self.vessel_plot = None

        # Reset step (for plot purpose)
        self._step = 0

        # pickle.dump(self.debug, open('debug/data.pkl', 'wb'))
        
        return observation, info

    def step(self, action) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one timestep within the environment.

        action:     Action to take (normalized to [-1,1])    (6,)

        Returns:
            Tuple: (observation, reward, terminated, truncated, info)
        """
        self._step += 1
        self.action_ = action #used in phase 3 obs.
        # Step vessels
        for _ in range(self.action_repeat):
            self.own_vessel.step(self.current, self.wind, [], [], control_commands=self.map_action_to_command(action, n_active_thrusters=self.n_active_thrusters), theta=self.fault_params)
            self.wind.step()
            self.current.step()
        self.raw_meas = self.own_vessel.measurements["measurements"]
        # print("is meas available? ", self.own_vessel.measurements["measurements"][6])
        # self.debug.append([*self.own_vessel.states, *self.own_vessel.measurements["measurements"]])
        #print("ctr cmd:, ", self.map_action_to_command(action, n_active_thrusters=self.n_active_thrusters))
        # Reward result of action
        reward = self.reward()

        # Get observation
    
        observation = self._get_obs()
        # might be useful for collision avoidance but unused here
        terminated = False

        # Whether episode end was reached or not
        truncated = self._step >= self.max_steps
        
        info = self._get_info()
        info["True_states_at_measurement"] = self.own_vessel.navigation.prev["actual_states"].copy()
        self.update_target_speed()

        self.prev_states = self.own_vessel.states.copy()

        
        return observation, reward, terminated, truncated, info

    #############################################
    ##### GET OBSERVATIONS FROM ENVIRONMENT #####
    ##### (methods defined in ObservationsMixin) #
    #############################################

    def sample_new_path(self, smooth_radius: float, max_iter: int = 100, seed: Optional[int] = None) -> None:
        # Sample a new path
        valid = False
        for k in range(max_iter):
            self.straight_path: PWLPath = PWLPath.sample(
                **self.path_params,
                initial_angle=float(self.np_random.uniform(*self.initial_angle_range)),
                seed=seed+10_000*k if seed is not None else 10_000*k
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

        #print("reward, ssa", ssa(self.own_vessel.eta.neyaw[2]))
        
        # reward_path = self.reward_params["mu_path"] * np.exp(-d*self.reward_params["lambda_path"]) + 0.1 * np.exp(-d*0.05)
        # reward_speed = self.reward_params["mu_speed"] * np.exp(-se*self.reward_params["lambda_speed"])
        # #print("Path: ", reward_path, "\t  speed: ", reward_speed)
        # # TODO FIX THIS!
        # return reward_path + reward_speed
        #         #1 + self.reward_params["mu_power"] * np.exp(-p*self.reward_params["lambda_power"])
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
        
        # self.own_vessel.navigation has a __get__ function that is called here. This uses states estimates
        # To estimate eta, and nu, however, wind and current is not state estimates. 
        # They are just assumed to be known. / lowpassed filtered?
        states = self.own_vessel.navigation.prev["states"] # type: ignore
        current: Current = self.own_vessel.navigation.prev["current"] or self.current
        wind: Wind = self.own_vessel.navigation.prev["wind"] or self.wind #Adding wind as well

        self.targets = self.get_target_wpts()

        out = {}
        
        #This is the "Normal observation" rel pos. u, v, r, rel_target, etc.
        
        for obs_name in self.cfg.observation_space.keys():
            obs_range = getattr(self, obs_name + "_range")
            out = out | {
                obs_name: normalize(
                    getattr(self, "get_" + obs_name)(states=states, current=current, wind=wind, V_des=self.V_des, targets=self.targets, n_active_thrusters=self.n_active_thrusters, vessel=self.own_vessel),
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
        Compute auxiliary information for debugging.

        Returns:
            Dict: Empty info dictionary (can be extended)
        """
        #Whatever is used to compute the reward function=>
        d = self.dist_to_target()
        se = self.speed_error()
        p = self.weighted_power_consumption()
        
        ney = self.own_vessel.eta.neyaw[0:3]
        uvr = self.own_vessel.states[6:9]
        
        estimated_eta = self.own_vessel.navigation.prev["eta"] #North, East, Down, roll, pitch, yaw
        estimated_nu = self.own_vessel.navigation.prev["nu"] #u, v, r, roll_rate, pitch_rate, yaw_rate
        
        return {
            "AE" : {"d": d, "se":se, "p":p}, # Absolute error, distance and speed
            "NEY" : ney,
            "UVR" : uvr,
            "Est_ETA" : estimated_eta,
            "Est_NU": estimated_nu,
            "Raw_Meas": self.raw_meas,
            "True_states": self.own_vessel.states,
            "Current": self.own_vessel.navigation.prev["current"],
            # "MassMat": self.MassMat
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
            self.ax.set_xlim(-self.map_bounds + DEFAULT_CENTER_NE[1], self.map_bounds + DEFAULT_CENTER_NE[1]) # 351900.0, 6.212e6
            self.ax.set_ylim(-self.map_bounds + DEFAULT_CENTER_NE[0], self.map_bounds + DEFAULT_CENTER_NE[0])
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

        self.ax.set_title(f"Step: {self._step} | Time: {(self._step * self.action_repeat * self.dt):.1f} | V_des: {self.V_des[0]:.1f} | V: {np.linalg.norm(self.own_vessel.states[6:8]):.1f}")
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
