import torch as th
import torch.nn as nn
from typing import Dict, Any


class Nett(nn.Module):
    def __init__(
        self, 
        mlp_net_size: Dict[str, Any] = [32, 32],
        mlp_input_size: int = 7,
        mlp_output_size: int = 10,
        cnn_channel_size: Dict[str, Any] = [32, 32],
        cnn_kernel_size: Dict[str, Any] = [2, 2],
        cnn_stride_size: Dict[str, Any] = [1, 1],
        cnn_inn_channel: int = 32, #number of timesteps / history length, going into the model
        latent_space_dim: int = 10, #Output of this whole module
        history_length: int = 10,
        history_width: int = 7
    ):
        super().__init__()
        
        

        ########################    MLP
        layers = []
        layer_0 = nn.Sequential(
            nn.Linear(mlp_input_size, mlp_net_size[0]),
            nn.LeakyReLU()
        )
        layers.append(layer_0)
        n_out = mlp_net_size[0]
        for n_ in mlp_net_size[1:]:
            n_in, n_out = n_out, n_
            layer_ = nn.Sequential(
                        nn.Linear(n_in, n_out),
                        nn.LeakyReLU()
                    )
            layers.append(layer_)
        
        layers.append(nn.Linear(n_out, mlp_output_size)) #truncate it down to the latent space
        layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)
        



        #########################    CNN
        layers = []
        layer_0 = nn.Sequential(
            nn.Conv2d(cnn_inn_channel, cnn_channel_size[0], kernel_size=cnn_kernel_size[0], stride=cnn_stride_size[0], padding=0),
            nn.ReLU(),
        )
        
        layers.append(layer_0)
        n_out = cnn_channel_size[0]
        i = 1
        for n_ in cnn_channel_size[1:]:
            n_in, n_out = n_out, n_
            layer_ = nn.Sequential(
                        nn.Conv2d(n_in, n_out, kernel_size = cnn_kernel_size[i], stride = cnn_stride_size[i], padding=0),
                        nn.ReLU()
                    )
            layers.append(layer_)
            i+=1
        
        cnn_out = nn.Sequential(
            nn.Flatten()
        )
        layers.append(cnn_out)
        self.cnn = nn.Sequential(*layers)
        
        
        #print(th.rand(cnn_inn_channel, history_length).shape)
        #Calculate shape, and do a linear projection
        with th.no_grad():
            n_flatten = self.cnn(
                th.rand(1, cnn_inn_channel, history_width, history_length)
            ).shape[1]

        
        #Final linear projection!
        self.linear = nn.Sequential(nn.Linear(n_flatten, latent_space_dim), nn.Tanh())

    def forward(self, x):
        return self.linear(self.cnn(x))