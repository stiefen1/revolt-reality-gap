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


class CustomEnv(gym.Env):
    """Custom Environment that follows gym interface."""
    max_steps: int = 500
    N_DISCRETE_ACTIONS = 30
    path_to_weights = "models/models_13_okt/models/coriolis_mass/SAC/2026_10_13_12_14_02_task0/coriolis_mass.zip"
    path_to_cfg_override = "configs/bench/benchmark_dummy.yaml"
    
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(self):
        super().__init__()
        # Define action and observation space
        # They must be gym.spaces objects
        # Example when using discrete actions:

        # self.action_space = gym.spaces.Box(-1, 1, shape=(10,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        # action space is -1, +1
        # Example for using image as input (channel-first; channel-last also works):
        #self.observation_space = spaces.Box(low=-1, high=1,
        #                                    shape=(N_CHANNELS, HEIGHT, WIDTH), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(
            {
                "model": gym.spaces.Box(-1, 1, shape=(5,), dtype=np.float32),
                "latent_space": gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32),   # [x, y] coordinates
                # "current_state": gym.spaces.Box(-1, 1, shape=(9,), dtype=np.float32),   # uvr + thrusters
                # "last_state": gym.spaces.Box(-1, 1, shape=(9,), dtype=np.float32),   # [x, y] coordinates
                #"last_action": gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32),   # what braught the ship to this position
                # "delta_eta": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
                # "last_uvr": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
                # "current_uvr": gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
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
        cfg["max_steps"] = 600 #such that reset of vessel is only induced in the CustomEnv reset.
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
        self._agent_latent_space = np.random.uniform(-1, 1, size=10).astype(np.float32)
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
        self.action = np.array([0])

        self.debug = []
        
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
        action = action * 0.1
        
        
        self._agent_last_latent_space = self._agent_latent_space.copy()
        #First things first, we are updating the latent space
        self._agent_latent_space[0:4] = np.clip((self._agent_latent_space[0:4] + action), a_min=-1, a_max=1)
        # print("latent space ", self._agent_latent_space[1])
        #Then we are using this new predicted latent space
        self.feature_extractor.set_predicted_enc_prv_info(th.tensor(np.stack([self._agent_latent_space])))
        
        #Now the controll system, this will now take this pred. latent space into account.
        _action, _states = self.model.predict(self._obs, deterministic=True)
        
        #Then the boat is stepping forward.
        self._obs, _reward, _terminated, _truncated, info = self.env.step(_action)
        
        #Now update the observations, that the agent will use to estimate the latent space.
        self._agent_last_state = self._agent_current_state


        self._agent_old_uvr = self._agent_current_uvr #Observed uvr => KF estimated
        self._agent_old_eta = self._agent_current_eta
        self._agent_old_azimuth_angles = self._agent_current_azimuth_angles
        self._agent_old_thruster_speeds = self._agent_current_thruster_speeds
        
        self._agent_current_eta = np.take(info["Est_ETA"], [0, 1, 5]) #Taking the north east yaw.
        self._agent_current_azimuth_angles = info["OBS"]["azimuth_angles"]
        self._agent_current_thruster_speeds = info["OBS"]["thruster_speeds"]
        # self._agent_current_uvr = normalize(info["OBS"]["uvr"], np.array([-0.2, -0.2, -0.1]), np.array([0.2, 0.2, 0.1])) #Observed uvr => KF estimated
        self._agent_current_uvr = np.take(info["Est_NU"], [0, 1, 5])
        # print("eta angle ", self._agent_current_eta)
        #Computing delta's
        self._agent_delta_eta = self._agent_current_eta - self._agent_old_eta
        self._agent_delta_uvr = self._agent_current_uvr - self._agent_old_uvr
        
        
        # azimuth_angles = info["OBS"]["azimuth_angles"]
        # thruster_speeds = info["OBS"]["thruster_speeds"]
        #Ignoring current for now.
        # rel_current_uv = np.array(info["OBS"]["rel_current_uv"])
        # self._agent_current_state = np.array([*uvr, *azimuth_angles, *thruster_speeds])
        
        # self._agent_current_state = np.array([*self._agent_current_eta, *np.cos(azimuth_angles), *np.sin(azimuth_angles), *thruster_speeds])
        
        #Updating the last action. => what brought the boat to this current state?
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
        self._obs, self._info = self.env.reset()
        # print("obs", self._obs)
        #Get access to the true latent space. What the agent is trying to predict. This is only changing, when the world is changing.
        obs_tensor = th.tensor(np.array([self._obs])).to(self.device)
        self._true_latent_space = self.feature_extractor.get_enc_prv_info(obs_tensor).numpy(force=True)[0] #t.detach().cpu().resolve_conj().resolve_neg().numpy()
        self._true_latent_space[0:4] = self._obs[4:8] #picking the mass matrix. 
        # self._true_latent_space[4:6] = self._obs[2:4]
        # self._true_latent_space[6] = self._obs[8]
        # print("resetting ", self.env.own_vessel.vessel_params.m_tot)#vessel.vessel_params.Xudot
        
        # self._agent_latent_space = np.zeros(10, dtype=np.float32)
        # self._agent_last_latent_space = np.zeros(10, dtype=np.float32)
        # self._agent_current_state = np.zeros(7, dtype=np.float32) #uvr + thrusters
        # self._agent_last_state = np.zeros(7, dtype=np.float32)    #uvr + thrusters
        # self._agent_last_action = np.zeros(4, dtype=np.float32)  #dim = latent space, nudge up or down the latent space
        
        self._agent_latent_space = self.rng.uniform(-1, 1, size=10).astype(np.float32)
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
        self.last_action = 0
        # self._agent_current_action = np.random.uniform(10).astype(np.float32)
        #Randomly place the agent within that world
        # self._agent_latent_space = np.random.uniform(10)
        # self._agent_last_latent_space = np.random.uniform(10)
        # self._agent_current_state = np.random.uniform(7) #uvr + thrusters
        # self._agent_last_state = np.random.uniform(7)    #uvr + thrusters
        # self._agent_last_action = np.random.uniform(4)
        # self._agent_current_action = np.random.uniform(10)
        self.acc_rew = []
        observation = self._get_obs()
        info = self._get_info()
        self._agent_yaw = 0
        self._step = 0
        pickle.dump(self.debug, open('debug/data.pkl', 'wb'))
        return observation, info

    def _get_reward(self):
        
        #Cosine norm:
        # A = self._agent_latent_space
        # B = self._true_latent_space
        # #print("A", A, " B", B)
        # r = 1 - np.clip(np.dot(A, B) / max(np.linalg.norm(A) * np.linalg.norm(B), 1e-8), -1, 1) #r is betw. 0 and 2
        # r = (-1*r + 2)/2 #Flip it, loss => reward. Now similar vec. return 1. And dissimilar return 0.
        
        #r = np.exp(-0.1 * np.linalg.norm(self._agent_latent_space - self._true_latent_space), dtype=float) #Perfect estimation = 1, poor estimation = 0.
        # r_speed = 0.01*np.dot(np.exp(-0.2 * np.abs(self._agent_latent_space - self._true_latent_space)), np.exp(-0.1 * self.action)) #If we are close to target. Reward small actions made!
        # r_dist = np.exp(-0.1 * np.linalg.norm((self._agent_latent_space - self._true_latent_space), ord=1), dtype=float)
        
        
        dist = np.abs(self._true_latent_space[0:4] - self._agent_latent_space[0:4])
        correct_dir = (self._true_latent_space[0:4] - self._agent_last_latent_space[0:4]) * self.action
        vec = np.vectorize(lambda x: 1 if x>=0 else 0)
        correct_dir = vec(correct_dir)
        
        r = np.sum(np.exp(-3*dist))
        r2 = 0.1*np.sum(np.abs(self.action))

        # lhs_true, rhs_true, lhs_hat, rhs_hat = self._get_dist()
        # d1 = abs(lhs_true[0] - lhs_hat[0])
        # d2 = abs(lhs_true[1] - lhs_hat[1])
        # d3 = abs(lhs_true[2] - lhs_hat[2])
        # return -d1 -d2 -d3
        return max(0, r-r2)
        
        
    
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


        yaw = self._agent_current_eta[2]
        R_body_to_ned = np.array([[np.cos(yaw), -np.sin(yaw)], 
                         [np.sin(yaw),  np.cos(yaw)]])
        yaw_old = self._agent_old_eta[2] 
        R_body_to_ned_old = np.array([[np.cos(yaw_old), -np.sin(yaw_old)], 
                         [np.sin(yaw_old),  np.cos(yaw_old)]])
        
        R_ned_to_body = R_body_to_ned.T #Transpose
        r = self._agent_current_uvr[2]
        R_ned_to_body_dot = np.array([[-np.sin(yaw)*r, np.cos(yaw)*r], 
                         [-np.cos(yaw)*r,  -np.sin(yaw)*r]])
        uv = self._agent_current_uvr[0:2]
        uv_old = self._agent_old_uvr[0:2]
        uv_ned = np.matmul(R_body_to_ned, uv)
        uv_old_ned = np.matmul(R_body_to_ned_old, uv_old)
        uv_dot_ned = (uv_ned - uv_old_ned)*1 #due to 0.2 dt and action repeat = 5 => dt = 1
        uv_dot_body = np.matmul(R_ned_to_body_dot, uv_ned) + np.matmul(R_ned_to_body, uv_dot_ned)
        r_dot = r - self._agent_old_uvr[2]
        uvr_dot_body = np.array([*uv_dot_body, r_dot])
        

        # theta = self._true_latent_space[0:4].copy()
        theta = self._agent_latent_space[0:4].copy()
        theta[0] = self.linear_scaling(theta[0], 235, 293)
        theta[1] = self.linear_scaling(theta[1], 275, 340)
        theta[2] = self.linear_scaling(theta[2], 6, 36)
        theta[3] = self.linear_scaling(theta[3], 266.4, 392.8)
        
        delta = self._agent_current_uvr - self._agent_old_uvr
        M = np.array([[theta[0], 0, 0],
                      [0, theta[1], theta[2]],
                      [0, theta[2], theta[3]]])
        Mv_dot = np.matmul(M, uvr_dot_body)
        uvr = self._agent_current_uvr
        Cv = np.array([-theta[1]*uvr[1]*uvr[2] - theta[2]*uvr[2]**2, #-(m-Y_vdot)*v*r -(mxg-Y_rdot)*r^2
                      theta[0]*uvr[0]*uvr[2], # (m - Y_udot)*u*r
                      -theta[0]*uvr[0]*uvr[1]  + theta[2]*uvr[2]*uvr[0] + theta[1]*uvr[1]*uvr[0]]) # -(m - Y_udot)*u*v + (mxg-Y_rdot)*r*u + (m-Y_vdot)*v*u
        Xu = -50.66
        Yv = -601.45
        Yr = -83.05
        Nv = -83.10
        Nr = -268.17
        D = np.array([
                    [-Xu, 0, 0],
                    [0, -Yv, -Yr],
                    [0, -Nv, -Nr]
                ])
        Dv = np.matmul(D, uvr)

        thrust = [np.sum(np.cos(3.14159*self._agent_old_azimuth_angles)*self._agent_old_thruster_speeds*abs(self._agent_old_thruster_speeds)), np.sum(np.sin(3.14159*self._agent_old_azimuth_angles)*self._agent_old_thruster_speeds*abs(self._agent_old_thruster_speeds))]
        # print("Thrust 0", thrust[0], "cos angles ", np.cos(3.14159*self._agent_old_azimuth_angles), " thrust speed", self._agent_old_thruster_speeds)
        # C = np.array([[0, 0, ],
        #               0, 0, theta[5]],
        #              [ , ,0])
        # print()
        # print("uvr ", uvr)
        # print("uvr_dot", uvr_dot_body)
        # print("Mv_dot ", Mv_dot)
        # print("Cv ", Cv)
        # print("Dv ", Dv)
        # print(thrust)
        
        
        lhs = Mv_dot+Cv+Dv
        rhs = thrust
        l1 = np.clip(lhs[0], -20, 60)/80
        l2 = np.clip(lhs[1], -60, 60)/120
        l3 = np.clip(lhs[2], -100, 100)/200
        rhs = np.clip(rhs, -2, 2)/4
        
        # rho, phi = self.cart2pol(lhs[0], rhs[0])
        # rho1, phi1 = self.cart2pol(lhs[1], rhs[1])
        # rho2, phi2 = self.cart2pol(lhs[2], rhs[1])
        # rho = np.clip(rho, 0, 100)/100
        # rho1 = np.clip(rho1, 0, 30)/30
        # rho2 = np.clip(rho2, 0, 50)/50
        # phi = np.clip(phi, -3.14159, 3.14159)/(2*3.14159)
        # phi1 = np.clip(phi1, -3.14159, 3.14159)/(2*3.14159)
        # phi2 = np.clip(phi2, -3.14159, 3.14159)/(2*3.14159)
        
        self.debug.append([Mv_dot+Cv+Dv, thrust, self._true_latent_space[0:4]])
        # self.debug.append([rho, rho1, rho2, phi, phi1, phi2, self._true_latent_space[0:4]])
        # print("rho ", rho, " phi ", phi, " rho1 ", rho1, " phi1 ", phi1, " rho2 ", rho2, " phi2 ", phi2)
        return {
                "model": [l1, l2, l3, rhs[0], rhs[1]],
                "latent_space": self._agent_latent_space[0:4],
                # "last_uvr": self._agent_old_uvr,
                # "current_uvr": np.array([*(np.cos(self._agent_delta_eta[2]) * self._agent_current_uvr[0:2]), self._agent_current_uvr[2]]),
                # "current_state": self._agent_current_state, 
                # "last_state": self._agent_last_state,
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