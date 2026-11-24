import torch as th
import torch.nn as nn
from typing import Dict, Any


class Nett(nn.Module):
    def __init__(
        self, 
        mlp_net_size: Dict[str, Any] = [64, 64],
        cnn_channel_size: Dict[str, Any] = [1, 1],
        cnn_kernel_size: Dict[str, Any] = [2, 2],
        cnn_stride_size: Dict[str, Any] = [1, 1],
        cnn_inn_channel: int = 1, #Number of channels into the model
        latent_space_dim: int = 10, #Output of this whole module
        history_length: int = 10,
        history_width: int = 7,
    ):
        super().__init__()
        

        #########################    CNN
        layers = []
        layer_0 = nn.Sequential(
            nn.Dropout2d(p=0.2),
            nn.Conv2d(cnn_inn_channel, cnn_channel_size[0], kernel_size=cnn_kernel_size[0], stride=cnn_stride_size[0], padding=0),
            nn.LeakyReLU(),
        )
        
        layers.append(layer_0)
        n_out = cnn_kernel_size[0]
        i = 1
        for n_ in cnn_kernel_size[1:]:
            n_in, n_out = n_out, n_
            layer_ = nn.Sequential(
                        nn.Conv2d(cnn_channel_size[i-1], cnn_channel_size[i], kernel_size = cnn_kernel_size[i], stride = cnn_stride_size[i], padding=0),
                        nn.LeakyReLU()
                    )
            layers.append(layer_)
            i+=1
        
        cnn_out = nn.Sequential(
            nn.Flatten()
        )
        layers.append(cnn_out)
        self.cnn = nn.Sequential(*layers)
        

        #Calculate shape of last layer, to do a linear projection
        with th.no_grad():
            n_flatten = self.cnn(
                th.rand(1, cnn_inn_channel, history_width, history_length)
            ).shape[1]


        
        ########################    MLP
        if(len(mlp_net_size) > 0):
            layers = []
            layer_0 = nn.Sequential(
                nn.Linear(n_flatten, mlp_net_size[0]),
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
            
            layers.append(nn.Sequential(nn.Linear(n_out, latent_space_dim), nn.Tanh())) #truncate it down to the latent space
            # layers.append(nn.Sequential(nn.Linear(n_out, latent_space_dim), nn.Softmax(dim=1))) 
            self.mlp = nn.Sequential(*layers)
        else: #No MLP = only one last linear            
            #Final linear projection!
            self.mlp = nn.Sequential(nn.Linear(n_flatten, latent_space_dim), nn.Tanh())
            # self.mlp = nn.Sequential(nn.Linear(n_flatten, latent_space_dim), nn.Softmax(dim=1))

    def forward(self, x):
        c = self.cnn(x)
        m = self.mlp(c)
        return m