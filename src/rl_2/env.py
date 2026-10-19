import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.rl.configs import EnvCfg
from stable_baselines3.sac import SAC
import os, pathlib, argparse
from src.rl.env import TrajTrackingEnv
from pathlib import Path
import torch as th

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

        self.action_space = gym.spaces.Box(-1, 1, shape=(10,), dtype=np.float32)
        # action space is -1, +1
        # Example for using image as input (channel-first; channel-last also works):
        #self.observation_space = spaces.Box(low=-1, high=1,
        #                                    shape=(N_CHANNELS, HEIGHT, WIDTH), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(
            {
                "last_latent_space": gym.spaces.Box(-1, 1, shape=(10,), dtype=np.float32),   # [x, y] coordinates
                "current_state": gym.spaces.Box(-1, 1, shape=(7,), dtype=np.float32),   # uvr + thrusters
                "last_state": gym.spaces.Box(-1, 1, shape=(7,), dtype=np.float32),   # [x, y] coordinates
                "last_action": gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32),   # what braught the ship to this position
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
        self.feature_extractor.phase = 2 #Set the phase to 2. i.e the controller use the predicted latent space
        self.obs_, self.info_ = self.env.reset()
        
        self._agent_latent_space = np.zeros(10, dtype=np.float32)
        self._agent_last_latent_space = np.zeros(10, dtype=np.float32)
        self._agent_current_state = np.zeros(7, dtype=np.float32) #uvr + thrusters
        self._agent_last_state = np.zeros(7, dtype=np.float32)    #uvr + thrusters
        self._agent_last_action = np.zeros(4, dtype=np.float32)  #dim = latent space, nudge up or down the latent space
        #self._agent_current_action = np.zeros(10, dtype=np.float32)
        self._step = 0

    def step(self, action):
        self._step += 1
        
        #normalize the action
        action = action * 0.01
        
        #First things first, we are updating the latent space
        self._agent_latent_space = np.clip(self._agent_latent_space + action, -1, 1)
        
    
        #Then we are using this new predicted latent space
        self.feature_extractor.set_predicted_enc_prv_info(th.tensor(np.stack([self._agent_latent_space])))
        
        #Now the controll system, this will now take this pred. latent space into account.
        _action, _states = self.model.predict(self._obs, deterministic=True)
        
        #Then the boat is stepping forward.
        self._obs, _reward, _terminated, _truncated, info = self.env.step(_action)
        
        #Now update the observations, that the agent will use to estimate the latent space.
        self._agent_last_state = self._agent_current_state

        uvr = info["OBS"]["uvr"] #Observed uvr => KF estimated
        azimuth_angles = info["OBS"]["azimuth_angles"]
        thruster_speeds = info["OBS"]["thruster_speeds"]
        #Ignoring current for now.
        # rel_current_uv = np.array(info["OBS"]["rel_current_uv"])
        self._agent_current_state = np.array([*uvr, *azimuth_angles, *thruster_speeds])
        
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
        
        #Get access to the true latent space. What the agent is trying to predict. This is only changing, when the world is changing.
        obs_tensor = th.tensor(np.array([self._obs])).to(self.device)
        self._true_latent_space = self.feature_extractor.get_enc_prv_info(obs_tensor).numpy(force=True)[0] #t.detach().cpu().resolve_conj().resolve_neg().numpy()
        
        #Randomly place the agent within that world
        self._agent_latent_space = np.zeros(10, dtype=np.float32)
        self._agent_last_latent_space = np.zeros(10, dtype=np.float32)
        self._agent_current_state = np.zeros(7, dtype=np.float32) #uvr + thrusters
        self._agent_last_state = np.zeros(7, dtype=np.float32)    #uvr + thrusters
        self._agent_last_action = np.zeros(4, dtype=np.float32)  #dim = latent space, nudge up or down the latent space
        
        
        observation = self._get_obs()
        info = self._get_info()
        
        self._step = 0
        return observation, info

    def _get_reward(self):
        A = self._agent_latent_space
        B = self._true_latent_space
        #print("A", A, " B", B)
        r = 1 - np.clip(np.dot(A, B) / max(np.linalg.norm(A) * np.linalg.norm(B), 1e-8), -1, 1) #r is betw. 0 and 2
        r = (-1*r + 2)/2 #Flip it, loss => reward. Now similar vec. return 1. And dissimilar return 0.
        
        #r = np.exp(-0.1 * np.linalg.norm(self._agent_latent_space - self._true_latent_space), dtype=float) #Perfect estimation = 1, poor estimation = 0.
        
        return r
    
    def _get_obs(self):
        """Convert internal state to observation format.
        """
        return {
            "last_latent_space": self._agent_last_latent_space, 
            "current_state": self._agent_current_state, 
            "last_state": self._agent_last_state,
            "last_action": self._agent_last_action
            }
    
    def _get_info(self):
        A = self._agent_latent_space
        B = self._true_latent_space
        """Compute auxiliary information for debugging."""
        return {"pred_latent_space":A, "true_latent_space":B}
        
        
    def render(self):
        pass

    def close(self):
        pass