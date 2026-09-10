import gymnasium as gym, torch as th
from torch import nn
import numpy as np
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from typing import Dict, Any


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
            net_size: Dict[str, Any] = [64, 32, 32]
        ):
        super().__init__(observation_space, latent_space_dim + observation_space_ordinary_dim)
        self.observation_space_ordinary_dim = observation_space_ordinary_dim
        
        ###################################################
        #
        #           Stack layers based on input    
        #
        layers = []
        layer_0 = nn.Sequential(
            nn.Linear(prv_info_dim, net_size[0]),
            nn.LeakyReLU()
        )
        layers.append(layer_0)
        n_out = net_size[0]
        for n_ in net_size[1:]:
            n_in, n_out = n_out, n_
            layer_ = nn.Sequential(
                        nn.Linear(n_in, n_out),
                        nn.LeakyReLU()
                    )
            layers.append(layer_)
        
        layers.append(nn.Linear(n_out, latent_space_dim)) #truncate it down to the latent space
        layers.append(nn.Tanh())
        self.ann = nn.Sequential(*layers)
        


        
        
        
        
    # This is where we put together the information! Priveledged information (COM , Inertia ,..., ) + the rest of the observation
    def forward(self, observations: th.Tensor) -> th.Tensor:
        """
        
        This function passes the prv info through the neural net, and pass it on together with the rest of the obs
        To the policy and actor net.
        
        """
        
        
        privledged_info_encoded = self.ann(observations[:, self.observation_space_ordinary_dim:])   #This should use the last data of the observations
        ordinary_observation = observations[:, :self.observation_space_ordinary_dim]
        return th.cat([ordinary_observation, privledged_info_encoded], dim=1)                 #Merge the enc data with the rest of the observation
        
    
    
