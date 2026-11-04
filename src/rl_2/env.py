import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.rl.configs import EnvCfg
from stable_baselines3.sac import SAC
import os, pathlib, argparse
from src.rl.env import TrajTrackingEnv
from pathlib import Path
import torch as th
from src.utils.normalize import normalize
import pickle
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3, RevoltThrusterParameters, RevoltParameters3DOF
from python_vehicle_simulator.lib.weather import Wind, Current

class CustomEnv(gym.Env):
    """Custom Environment that follows gym interface."""
    max_steps: int = 500
    path_to_weights = "models/models_13_okt/models/coriolis_mass/SAC/2026_10_13_12_14_02_task0/coriolis_mass.zip"
    path_to_cfg_override = "configs/bench/benchmark_dummy.yaml"
    history_length = 10
    metadata = {"render_modes": ["human"], "render_fps": 30}
    mhistory_length = 10
    def __init__(self):
        super().__init__()
        # Define action and observation space
        # They must be gym.spaces objects
        # Example when using discrete actions:

        # self.action_space = gym.spaces.Box(-1, 1, shape=(10,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        # action space is -1, +1
        # Example for using image as input (channel-first; channel-last also works):
        #self.observation_space = spaces.Box(low=-1, high=1,
        #                                    shape=(N_CHANNELS, HEIGHT, WIDTH), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(
            {
                #"model": gym.spaces.Box(-1, 1, shape=(5,), dtype=np.float32),
                # "a_latent_space": gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32),   # [x, y] coordinates
                "history": gym.spaces.Box(-1, 1, shape=(2,self.history_length), dtype=np.float32)
                # "thrust": gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32),
                # "current_state": gym.spaces.Box(-1, 1, shape=(9,), dtype=np.float32),   # uvr + thrusters
                # "last_state": gym.spaces.Box(-1, 1, shape=(9,), dtype=np.float32),   # [x, y] coordinates
                #"last_action": gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32),   # what braught the ship to this position
                # "delta_eta": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
                # "last_uvr": gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
                # "last_last_uvr": gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32), 
                # "current_uvr": gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
                # "model_uvr": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
                # "ref_model_uvr": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
                # "delta_uvr": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
                # "old_azimuth_angles": gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32),
                #"old_thruster_speeds": gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
            }
        )
        self.device = th.device(th.accelerator.current_accelerator().type if th.accelerator.is_available() else 'cpu')
        path_to_cfg = self.path_to_weights.replace("zip", "yaml")
        original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
        override_config = EnvCfg.from_yaml(self.path_to_cfg_override).as_dict()
        cfg = original_config | override_config
        cfg["max_steps"] = 4000 #such that reset of vessel is only induced in the CustomEnv reset.
        cfg["overwrite_mass_mat"] = 1
        env = TrajTrackingEnv(
            cfg,
            render_mode="human",
        )
        
        self.model = SAC.load(os.path.join(Path.cwd(), self.path_to_weights), device=self.device)
        self.env = gym.wrappers.FlattenObservation(env)
        self.feature_extractor = self.model.actor.features_extractor
        self.feature_extractor.phase = 1 #Set the phase to 2. i.e the controller use the predicted latent space
        self.obs_, self.info_ = self.env.reset()
        
        
        self.rng = np.random.default_rng()
        self._agent_latent_space = np.random.uniform(-1, 1, size=7).astype(np.float32)
        self._agent_last_latent_space = np.random.uniform(-1, 1, size=10).astype(np.float32)
        self._agent_current_state = np.random.uniform(-1, 1, size=9).astype(np.float32) #uvr + thrusters
        self._agent_last_state = np.random.uniform(-1, 1, size=9).astype(np.float32)    #uvr + thrusters
        self._agent_last_action = np.random.uniform(-1, 1, size=4).astype(np.float32)  #dim = latent space, nudge up or down the latent space
        self._agent_current_action = np.random.uniform(-1, 1, size=10).astype(np.float32)
        
        self._agent_old_eta = np.random.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_current_eta = np.random.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_delta_eta = np.random.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_old_uvr = np.random.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_current_uvr = np.random.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_old_azimuth_angles = np.random.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_current_azimuth_angles = np.random.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_old_thruster_speeds = np.random.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_current_thruster_speeds = np.random.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_raw_meas_uvr = np.random.uniform(-1, 1, size=3).astype(np.float32)
        self.action = np.array([0])
        self.history = np.zeros((self.history_length, 2))
        self.debug2 = []
        
        # self._agent_latent_space = np.zeros(10, dtype=np.float32)
        # self._agent_last_latent_space = np.zeros(10, dtype=np.float32)
        # self._agent_current_state = np.zeros(7, dtype=np.float32) #uvr + thrusters
        # self._agent_last_state = np.zeros(7, dtype=np.float32)    #uvr + thrusters
        # self._agent_last_action = np.zeros(4, dtype=np.float32)  #dim = latent space, nudge up or down the latent space
        # self._agent_current_action = np.zeros(10, dtype=np.float32)
        
        self._step = 0

    def step(self, action):
        self._step += 1
        
        self.last_action = self.action.copy()
        self.action = action
        #normalize the action
        action = action
        

        
        self._agent_last_latent_space = self._agent_latent_space.copy()
        #First things first, we are updating the latent space
        self._agent_latent_space[2] = np.clip((0.1*action[0] + self._agent_latent_space[2]), a_min=-1, a_max=1)
        # print("in step function ", self._agent_latent_space[2])
        # print("latent space ", self._agent_latent_space[1])
        #Then we are using this new predicted latent space
        # MASS_MATRIX_ENTRIES = 
        MASS_MATRIX_ENTRIES = np.array([((self._agent_latent_space[2]*0.5+0.5)*58+235), 306.50094, 7.00485, 321.7518894])
        mvp = RevoltParameters3DOF(MASS_MATRIX_ENTRIES=MASS_MATRIX_ENTRIES)
        self.nominal_vessel = ReVolt3(dt=0.2, dp_mode=False, vessel_params=mvp) #TODO Make this nicer.
        
        
        
        self.feature_extractor.set_predicted_enc_prv_info(th.tensor(np.stack([self._agent_latent_space])))
        
        #Now the controll system, this will now take this pred. latent space into account.
        # _action, _states = self.model.predict(self._obs, deterministic=True)
        # _action = np.array([np.sin(0.01*self._step) + np.sin(0.05*self._step), #alphas
        #                     np.sin(0.04*self._step) + np.sin(0.07*self._step), #alphas
        #                     np.sin(0.001*self._step) + np.sin(0.0012*self._step), #thrust
        #                     np.sin(0.005*self._step)+ np.sin(0.0013*self._step)]) #thrust
        _action = np.array([0, #alphas
                            0, #alphas
                            np.sin(0.01*self._step) + np.sin(0.012*self._step), #thrust
                            np.sin(0.05*self._step)+ np.sin(0.013*self._step)]) #thrust
        #Then the boat is stepping forward.
        
        
        #Update the states of the nominal boat.
        uvr = self._agent_current_uvr
        azimuth_angles = 3.14159*self._agent_current_azimuth_angles #map the azimuth angles back to normal
        thruster_speeds = self._agent_current_thruster_speeds * 96.225 #map this also to normal
        self.agent_true_state = self.info_["True_states"]
        self.true_state_history[1:, :] = self.true_state_history[0:self.mhistory_length-1, :]
        self.true_state_history[0, :] = self.agent_true_state
        self.action_history[1:, :] = self.action_history[0:self.mhistory_length-1, :]
        self.action_history[0, :] = _action
        
        self.true_uvr = np.take(self.agent_true_state, [6, 7, 11])

        # if(self._step % 15):
        #     self.nominal_vessel.states = np.array((0, 0, 0, 0, 0, 0, self.true_uvr[0], self.true_uvr[1], 0, 0, 0, self.true_uvr[2], *azimuth_angles,0, *thruster_speeds, 0))
        self.nominal_vessel.states = np.array(self.agent_true_state)
        # print("before stepping OG boat", self.true_uvr[0], " before stepping nominal boat ", self.true_state_history[self.mhistory_length-1, :][6])
                
        self._obs, _reward, _terminated, _truncated, self.info_ = self.env.step(_action)
        if(self._step >= self.mhistory_length):
            # print("ok")
            self.nominal_vessel.states = self.true_state_history[self.mhistory_length-1, :]
            # print("setting nominal state" , self.nominal_vessel.states[6])
            self.model_history = np.zeros((10, 3))
            self.model_history[0] = np.take(self.nominal_vessel.states, [6, 7, 11])
            i = 1
            for a in np.flipud(self.action_history):
                command = np.zeros((6,))
                command[0:2] = a[0:2]*3.14159
                command[3:3+2] = (a[2:2*2]+1)*0.5 * 96.225
                for _ in range(5): #repeated action
                    self.nominal_vessel.step(Current(beta=0, v=0), Wind(beta=0, v=0), [], [], control_commands=command, theta=np.array([1, 1, 1, 1, 1, 1]))
                self.model_history[i] = np.take(self.nominal_vessel.states, [6, 7, 11])        
        else:
            command = np.zeros((6,))
            command[0:2] = _action[0:2]*3.14159
            command[3:3+2] = (_action[2:2*2]+1)*0.5 * 96.225
            for _ in range(5): #repeated action
                self.nominal_vessel.step(Current(beta=0, v=0), Wind(beta=0, v=0), [], [], control_commands=command, theta=np.array([1, 1, 1, 1, 1, 1]))

        # print("After stepping OG boat", self.info_["True_states"][6], " after stepping nominal boat ", self.nominal_vessel.states[6])
                
        #Now update the observations, that the agent will use to estimate the latent space.
        self._agent_last_state = self._agent_current_state


        self._agent_old_uvr = self._agent_current_uvr #Observed uvr => KF estimated
        self._agent_old_eta = self._agent_current_eta
        self._agent_old_azimuth_angles = self._agent_current_azimuth_angles
        self._agent_old_thruster_speeds = self._agent_current_thruster_speeds
        
        self._agent_current_eta = np.take(self.info_["Est_ETA"], [0, 1, 5]) #Taking the north east yaw.
        self._agent_current_azimuth_angles = self.info_["OBS"]["azimuth_angles"]
        self._agent_current_thruster_speeds = self.info_["OBS"]["thruster_speeds"]
        # self._agent_current_uvr = normalize(info["OBS"]["uvr"], np.array([-0.2, -0.2, -0.1]), np.array([0.2, 0.2, 0.1])) #Observed uvr => KF estimated
        self._agent_current_uvr = np.take(self.info_["Est_NU"], [0, 1, 5])
        self._agent_raw_meas_uvr = np.take(self.info_["Raw_Meas"], [3, 4, 5]) #N, E, D, u, v, r, ....
        # print("eta angle ", self._agent_current_eta)
        #Computing delta's
        self._agent_delta_eta = self._agent_current_eta - self._agent_old_eta
        self._agent_delta_uvr = self._agent_current_uvr - self._agent_old_uvr
        # print("HOPING THIS: M_tot[0]", (self._true_latent_space[2]*0.5+0.5)*58+235)
        
        # print("Est nu: ", self._agent_current_uvr[0], " nominal nu ", self.nominal_vessel.states[6])
        self._agent_last_action = _action

            
        observation = self._get_obs()
        info = self._get_info()
        reward = self._get_reward()
        
        # print("Step ", self._step)
        truncated = self._step >= self.max_steps
        terminated = False
        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # print("Resetting")
        #Create the world
        
  
        self._obs, self.info_ = self.env.reset()
        # print("obs", self._obs)
        #Get access to the true latent space. What the agent is trying to predict. This is only changing, when the world is changing.
        obs_tensor = th.tensor(np.array([self._obs])).to(self.device)
        self._true_latent_space = self.feature_extractor.get_prv_info(obs_tensor).numpy(force=True)[0] #t.detach().cpu().resolve_conj().resolve_neg().numpy()
        # print("Trying to predict this f.", (self._true_latent_space[2]*0.5+0.5)*58+235)
        # print("This is what to predict. ", (self._true_latent_space*0.5+0.5)*65+275)
        # print("This is what to predict. ", (self._true_latent_space*0.5+0.5)*30.5+6)
        # print("This is what to predict. ", (self._true_latent_space*0.5+0.5)*126.37+266.43)
        
        self._agent_latent_space = self.rng.uniform(-1, 1, size=7).astype(np.float32)
        self._agent_last_latent_space = self.rng.uniform(-1, 1, size=10).astype(np.float32)
        self._agent_current_state = self.rng.uniform(-1, 1, size=9).astype(np.float32) #uvr + thrusters
        self._agent_last_state = self.rng.uniform(-1, 1, size=9).astype(np.float32)    #uvr + thrusters
        self._agent_last_action = self.rng.uniform(-1, 1, size=4).astype(np.float32)  #dim = latent space, nudge up or down the latent space

        self._agent_old_eta = self.rng.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_current_eta = self.rng.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_delta_eta = self.rng.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_old_uvr = self.rng.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_current_uvr = self.rng.uniform(-1, 1, size=3).astype(np.float32)
        self._agent_old_azimuth_angles = self.rng.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_current_azimuth_angles = self.rng.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_old_thruster_speeds = self.rng.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_current_thruster_speeds = self.rng.uniform(-1, 1, size=2).astype(np.float32)
        self._agent_raw_meas_uvr = self.rng.uniform(-1, 1, size=3).astype(np.float32)
        self.last_action = 0
        self.history = np.zeros((self.history_length, 2))
        
        self.agent_true_state = self.info_["True_states"]
        self.true_state_history = np.zeros(shape=(self.mhistory_length, len(self.agent_true_state)))
        self.action_history = np.zeros(shape=(self.mhistory_length, 4))
        self.true_state_history[0] = self.agent_true_state
        
        self.true_uvr = np.take(self.agent_true_state, [6,7,11])
        self.old_true_uvr = self.true_uvr
        self.delta = np.array([0,0,0])
        self.old_delta = np.array([0,0,0])
        
        self.nominal_vessel = ReVolt3(dt=0.2, dp_mode=False) #TODO Make this nicer.
        
        self.nominal_vessel.states = np.array(self.agent_true_state)
        self.model_history = np.zeros((10, 3))
        
        self.acc_rew = []
        observation = self._get_obs()
        info = self._get_info()

        self._agent_yaw = 0
        self._step = 0
        pickle.dump(self.debug2, open('debug/data2.pkl', 'wb'))
        return observation, info

    def _get_reward(self):
        
        #Cosine norm:
        # A = self._agent_latent_space[2]
        # B = self._true_latent_space[2]
        # #print("A", A, " B", B)
        # r = 1 - np.clip(np.dot(A, B) / max(np.linalg.norm(A) * np.linalg.norm(B), 1e-8), -1, 1) #r is betw. 0 and 2
        # r = (-1*r + 2)/2 #Flip it, loss => reward. Now similar vec. return 1. And dissimilar return 0.
        
        dist = np.abs(self._true_latent_space[2] - self._agent_latent_space[2]) 
        # print(dist)  
        # if(dist < 0.1):    
        r = np.sum(np.exp(-3*dist))
        r2 = np.abs(self.action[0])
        # else: r = 0
        # r2 = 0.1*np.sum(np.abs(self.action))

        return max(r-r2, 0.0)
        
        
    
    def cart2pol(self,x, y):
        rho = np.sqrt(x**2 + y**2)
        phi = np.arctan2(y, x)
        return(rho, phi)
    def linear_scaling(self, x, min, max):
        # print("x", x, "min", min, "max", max, "res", (x*0.5 + 0.5)*(max-min) + min)
        return (x*0.5 + 0.5)*(max-min) + min #-1, 1 => min, max
    def _get_obs(self):
        """Convert internal state to observation format.
        """



    

        thrust = np.array([np.sum(np.cos(3.14159*self._agent_old_azimuth_angles)*abs(self._agent_old_thruster_speeds+1)**2), np.sum(np.sin(3.14159*self._agent_old_azimuth_angles)*abs(self._agent_old_thruster_speeds+1)**2)], dtype=np.float32)

        
        # # print("rho ", rho, " phi ", phi, " rho1 ", rho1, " phi1 ", phi1, " rho2 ", rho2, " phi2 ", phi2)
        # print("Current u ", self._agent_current_uvr, "model u ", self.nominal_vessel.states[6])
        self.oold_true_uvr = self.old_true_uvr
        self.old_true_uvr = self.true_uvr
        new_true_uvr = np.take(self.info_["True_states"], [6, 7, 11])
        curvature = np.clip(np.array([10, 20, 20])*(new_true_uvr + self.oold_true_uvr - 2*self.oold_true_uvr), -1, 1) #Basic estimation for ACC in the old sample
        model_uvr = np.take(self.nominal_vessel.states, [6, 7, 11])
        self.old_delta = self.delta
        self.delta = new_true_uvr - model_uvr
        self.ddelta = np.clip(np.array([100, 280, 100])*(self.delta - self.old_delta), -1, 1)
        de = np.clip((new_true_uvr - model_uvr) * np.array([40, 400, 400]), -1, 1)
        # self.debug2.append([*self.old_true_uvr, *new_true_uvr, *model_uvr, *thrust, *self._true_latent_space[2:6], *curvature, *self.delta, *self.ddelta])
        # print("delta ", delta, " last thrust ", thrust)
        # print("in obs function: ", self._agent_latent_space[2])
        # print("HOPING THIS: M_tot[0]", (self._true_latent_space[2]*0.5+0.5)*58+235)
        self.debug2.append([self._agent_latent_space[2], self.ddelta[0], curvature[0], self._true_latent_space[2], self.action[0], *new_true_uvr, *model_uvr, *self.delta, *thrust])
        self.history[1:, :] = self.history[0:self.history_length - 1, :]
        self.history[0, :] = np.array([new_true_uvr[0], model_uvr[0]])
        self.history[:, 1] = self.model_history[:, 0]
        # print("First??", self._agent_latent_space[2])
        # print("second??", self.history.T)
        # print("Trying to predict this f.", (self._true_latent_space[2]*0.5+0.5)*58+235)
        # print("delta ", self.delta[0])
        self.delta[0] = np.clip(self.delta[0]*10, -1, 1)
        return {
                # "model": [l1, l2, l3, rhs[0], rhs[1]],
                # "a_latent_space": self._agent_latent_space[2],
                "history": self.history.T,
                # "last_last_uvr": self.delta[0],
                # "last_uvr": curvature[0],
                # "current_uvr": de[0],
                # "model_uvr":model_uvr,
                # "ref_model_uvr": np.take(self.nominal_vessel.states, [6, 7, 11])
                # "thrust": thrust,
                # "current_state": self._agent_current_state, 
                # "last_state": self._agent_last_state,,
                #"last_action": self._agent_last_action
                # "delta_eta": self._agent_current_eta - self._agent_old_eta,
                # "delta_uvr": self._agent_current_uvr - self._agent_old_uvr,
                # "old_azimuth_angles": np.array([*np.cos(3.14159*self._agent_old_azimuth_angles), *np.sin(3.14159*self._agent_old_azimuth_angles)]),
                #"old_thruster_speeds": thrust
                
            }
        
    

        
    def _get_info(self):
        A = self._agent_latent_space
        B = self._true_latent_space
        """Compute auxiliary information for debugging."""
        return {"pred_latent_space":A, "true_latent_space":B}
        
        
    def render(self):
        self.env.render()

    def close(self):
        pass