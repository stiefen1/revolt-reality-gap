from src.rl.env import TrajTrackingEnv
import gymnasium as gym, numpy as np, numpy.typing as npt, os, json
from python_vehicle_simulator.lib.weather import Wind, Current
from src.utils.normalize import normalize
from typing import Dict, LiteralString, Optional, Tuple, List, Literal
from src.PHASE3.fifo import Fifo
from src.PHASE2.scale import scale3, calculate_input_data, calculate_input_data_2, calculate_input_data_hw_5

# Added to the phase 1 seed, so that phase 3 does not replay the scenarios phase 1 was trained on
PHASE3_SEED_OFFSET = 10_000_000

class Phase3TrajTrackingEnv(TrajTrackingEnv):
    def __init__(self, cfg, history_width, render_mode = None, map_bounds = 25, initial_angle_range = (-180, 180), fault_params = (1, 1, 1, 1, 1, 1), input_type = None, use_true_states = True, min_ = None, max_ = None):
        self.history_width = history_width
        #From the phase 2 checkpoint. input_type None keeps the old hardcoded scaling below.
        self.input_type, self.use_true_states, self.min_, self.max_ = input_type, use_true_states, np.array(min_), np.array(max_)
        self.new_episode = False
        super().__init__(cfg, render_mode, map_bounds, initial_angle_range, fault_params)
    
    
    def reset(self, seed = None, options = None):
        self.h = Fifo(self.history_width, 50)
        self.new_episode = True
        return super().reset(seed, options)
    
    # def _get_obs(self):
    #     mother_obs = super()._get_obs()
    #     return mother_obs
    
    def init_observation_space(self):
        print("Loading here first")
        super().init_observation_space()
        print("this is the space ", self.observation_space)
        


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
        self.observation_space["history"] = gym.spaces.Box(-1.0, 1.0, shape=(self.history_width, 50))
        print(self.observation_space)
        self.load_ranges_from_cfg()
        
    
    def _get_obs(self) -> Dict:
        """
        Convert internal state to normalized observation format.
        
        Returns:
            Dict: Normalized observations 
        """
        # info = self._get_info()
        at_reset = self.new_episode
        if self.new_episode:
            # No step has been taken yet: measure the initial state instead of reusing the last measurement of the previous episode
            self.raw_meas = self.own_vessel.navigation.measure_states(self.own_vessel.states)
            self.new_episode = False
        rm = self.raw_meas
        ts = self.own_vessel.states
        ee = self.own_vessel.navigation.prev["eta"]
        en = self.own_vessel.navigation.prev["nu"]
        curr = self.own_vessel.navigation.prev["current"]        
        angles = np.take(ts, [12, 13])
        thruster_speeds = np.take(ts, [15, 16]) #TODO Be aware that we uses tru states for thrust and angles
        if(curr is None):
            rel_current = np.array(self.current.uv0(ee[5])) - en[0:2] #TODO, be aware that we uses estimated uvr to get current.
        else:
            rel_current = np.array(curr.uv0(ee[5])) - en[0:2]

        
        a = np.array([*np.take(ts, [6, 7, 11]).copy(), *np.take(rm, [3, 4, 5]).copy(),  *thruster_speeds, *angles, *rel_current, *self.action_])
        max_ = np.array([2.37515754,  1.94355429,  1.36492537,  2.37515754,  1.94355429,  1.36492537, 96.22498976, 96.22493067,  1.57079633,  1.57079633,  0.42234111,  0.23623232, 1., 1., 1., 1.])
        min_ = np.array([-1.72400878e+00, -1.89889861e+00,-1.33589213e+00, -1.72400878e+00, -1.89889861e+00,-1.33589213e+00,  0.0,  0.0, -1.57079633e+00, -1.57079633e+00, -1.02688303e+00, -2.36685901e-01, -1., -1., -1., -1.])
        if self.input_type is not None:
            if not at_reset: #sample_data.py stores no row for the reset observation either
                #Same row as sample_data.py stores: the lagging measurement and the true states at that measurement
                ts = self.own_vessel.navigation.prev["actual_states"]
                row = np.hstack([np.take(ts, [6, 7, 11]), np.take(rm, [3, 4, 5]), np.take(ts, [15, 16]), np.take(ts, [12, 13]), curr.uv0(0.0), self.action_, [ts[5], ee[5], rm[2]], np.take(en, [0, 1, 5])])
                self.h.add(scale3(calculate_input_data(row[None], self.input_type, self.use_true_states)[0], self.min_, self.max_))
        elif(self.history_width == 5):
            self.h.add(calculate_input_data_hw_5(scale3(a, min_, max_)).T)
        elif(self.history_width == 7):
            self.h.add(calculate_input_data_2(scale3(a, min_, max_)).T)
        elif(self.history_width == 13):
            self.h.add(scale3(a, min_, max_)[3:].T)     

        # print("done!", self.h.get())
        states = self.own_vessel.navigation.prev["states"] # type: ignore
        current: Current = self.own_vessel.navigation.prev["current"] or self.current
        wind: Wind = self.own_vessel.navigation.prev["wind"] or self.wind #Adding wind as well

        self.targets = self.get_target_wpts()

        out = {}
        
        for obs_name in self.cfg.observation_space.keys():          
            obs_range = getattr(self, obs_name + "_range")
            out = out | {
                obs_name: normalize(
                    getattr(self, "get_" + obs_name)(states=states, current=current, wind=wind, V_des=self.V_des, targets=self.targets, n_active_thrusters=self.n_active_thrusters, vessel=self.own_vessel),
                    obs_range["min"],
                    obs_range["max"]
                ).astype(np.float32)
            }
            
        out = out | {"history": np.flipud(self.h.get()).T} #This is flipped to align with phase 2 training.
        return out