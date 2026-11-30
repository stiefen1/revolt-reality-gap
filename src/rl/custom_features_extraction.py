import gymnasium as gym, torch as th
from torch import nn
import numpy as np
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from typing import Dict, Any
from src.PHASE3.adaptation_module import Nett


# This class should extract Priviledged information.
# Init describe how the structure of the net is. 
# Forward, concatenate the priveledged information, and the rest of the observation
#
#

#Source: https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html
#Combined with: https://marc-velay.medium.com/custom-gymnasium-envs-and-multi-input-stable-baselines3-agents-986d84a27e7d

class CustomFeatureExtraction(BaseFeaturesExtractor):
    
    def __init__(
            self, 
            observation_space: gym.spaces.Box,
            prv_info_dim: int = 12,
            latent_space_dim: int = 8,
            observation_space_ordinary_dim: int = 17, #This is the uvr wind etc.
            net_size: Dict[str, Any] = [64, 32, 32],
            observation_space_names_and_dim: Dict[str, Any] = [1, 1, 1],
            prv_info_bucket: list = [],
            device: Any = "cpu",
            phase: int = 1,
            checkpoint = "",
            load_model = True
        ):
        super().__init__(observation_space, latent_space_dim + observation_space_ordinary_dim)
        self.observation_space_ordinary_dim = observation_space_ordinary_dim
        
        
        #The flatten observation space is sorted. That is why we have to do it like this.
        self.observation_space_names_and_dim = {k: v for k, v in sorted(observation_space_names_and_dim.items(), key=lambda item: item[0])}
        print("sorted obs space ", self.observation_space_names_and_dim)
        
        self.prv_info_bucket = prv_info_bucket
        ###################################################
        #
        #           Stack layers based on input    
        #
        layers = []
        n_out = prv_info_dim

        for n_ in net_size:
            layer_ = nn.Sequential(
                nn.Linear(n_out, n_),
                nn.LeakyReLU()
            )
            layers.append(layer_)
            n_out = n_

        layers.append(nn.Linear(n_out, latent_space_dim))

        if len(net_size) > 0:
            layers.append(nn.Tanh())

        self.ann = nn.Sequential(*layers)
        
        self.phase = phase
        print("init phase", self.phase)
        self.most_recent_pred_privledged_info_encoded = th.tensor(np.stack([np.zeros(latent_space_dim)]), dtype=th.float32)
        
        
        
        
        
        if(checkpoint != ""):
            
            mhistory_length = 50
            history_width = checkpoint["history_width"]
            self.history_width = history_width
            self.mhistory_length = mhistory_length
            expected_observation_dim = sum(self.observation_space_names_and_dim.values()) + history_width * mhistory_length
            if phase == 3 and observation_space.shape != (expected_observation_dim,):
                raise ValueError(
                    f"Phase 3 observation shape {observation_space.shape} does not match "
                    f"base features plus appended history ({expected_observation_dim},)"
                )
            kernel_size = checkpoint["kernel_size"]
            stride_size = checkpoint["stride_size"]
            cnn_channel_size = checkpoint["cnn_channel_size"]
            mlp_net_size = checkpoint["mlp_net_size"]     #MLP structure
            cnn_inn_channel = 1             #For 2d is this always 1
            #phase 3 stuff
            self.adaptation_net1 = Nett(
                cnn_kernel_size = kernel_size,
                cnn_stride_size = stride_size,
                cnn_inn_channel = cnn_inn_channel,
                mlp_net_size=mlp_net_size,
                cnn_channel_size=cnn_channel_size,
                latent_space_dim = latent_space_dim, #Output of this whole module
                history_length = mhistory_length, # how many state and action sequences to use
                history_width = history_width,
            )  
            if(load_model):
                self.adaptation_net1.load_state_dict(checkpoint["model_state_dict"])
        
        

    def load_adaptation_module(self, adaptation_net_path):
        print("loading loading")
    
    def get_normal_obs(self, observations: th.Tensor) -> th.Tensor:
        
        normal_obs = th.empty((observations.shape[0], 0), dtype=th.float32).to(observations.device)
        i = 0
        for k, v in self.observation_space_names_and_dim.items():
            if k not in self.prv_info_bucket:
                normal_obs = th.cat((normal_obs, observations[:, i:i+v]), dim=1)
            else:
                pass
            i = i+v
        return normal_obs 
    
    def get_prv_info(self, observations: th.Tensor) -> th.Tensor:
        prv_obs = th.empty((observations.shape[0], 0), dtype=th.float32).to(observations.device)
        i = 0
        for k, v in self.observation_space_names_and_dim.items():
            if k not in self.prv_info_bucket:
                pass
            else:
                prv_obs = th.cat((prv_obs, observations[:, i:i+v]), dim=1)
            i = i+v
        
        #sending to cuda or cpu
        return prv_obs
    
    def get_enc_prv_info(self, observations: th.Tensor) -> th.Tensor:
        prv_obs = th.empty((observations.shape[0], 0), dtype=th.float32).to(observations.device)
        i = 0
        for k, v in self.observation_space_names_and_dim.items():
            if k not in self.prv_info_bucket:
                pass
            else:
                prv_obs = th.cat((prv_obs, observations[:, i:i+v]), dim=1)
            i = i+v
        
        #sending to cuda or cpu
        privledged_info_encoded = self.ann(prv_obs)   #This should use the last data of the observations
        return privledged_info_encoded
    
    
    def set_predicted_enc_prv_info(self, pred_privledged_info_encoded):
        self.most_recent_pred_privledged_info_encoded = pred_privledged_info_encoded


    def forward(self, observations: th.Tensor) -> th.Tensor:
        """
        
        This function passes the prv info through the neural net, and pass it on together with the rest of the obs
        To the policy and actor net.
        
        """
        normal_obs = th.empty((observations.shape[0], 0), dtype=th.float32).to(observations.device)
        prv_obs = th.empty((observations.shape[0], 0), dtype=th.float32).to(observations.device)
        i = 0
        for k, v in self.observation_space_names_and_dim.items():
            if k not in self.prv_info_bucket:
                normal_obs = th.cat((normal_obs, observations[:, i:i+v]), dim=1)
            else:
                prv_obs = th.cat((prv_obs, observations[:, i:i+v]), dim=1)
            i = i+v

            
                
        #sending to cuda or cpu
        if(self.phase == 1): 
            # print("phase1")
            # print("phase1")
            privledged_info_encoded = self.ann(prv_obs)   #This should use the last data of the observations
        elif(self.phase == 2): 
            # print("phase2")
            # print("phase2")
            #print("Custom feature ext, using phase = 2, ", self.most_recent_pred_privledged_info_encoded[0][0], " true: ", self.ann(prv_obs)[0][0])
            privledged_info_encoded = self.most_recent_pred_privledged_info_encoded #Phase = 2
        else:
            history_flat = observations[:, i:]
            expected_history_dim = self.history_width * self.mhistory_length
            if history_flat.shape[1] != expected_history_dim:
                raise ValueError(
                    f"Expected {expected_history_dim} flattened history values after "
                    f"{i} phase-1 features, got {history_flat.shape[1]}"
                )
            history_obs = history_flat.reshape(
                observations.shape[0], 1, self.history_width, self.mhistory_length
            )
            privledged_info_encoded = self.adaptation_net1(history_obs)

        
        # print("Encoded latent space" , privledged_info_encoded)
        # print("prv obs", prv_obs)
        return th.cat([normal_obs, privledged_info_encoded], dim=1)                 #Merge the enc data with the rest of the observation
        
    
    
