"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
import torch as th
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from stable_baselines3.sac import SAC
import numpy as np
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg
from src.rl.adaptation_module import Nett




history_length = 5
state_and_action_dim = 7




#path_to_weights = "C:\\Users\\Syver\\OneDrive - NTNU\\høst 26\\prosjektoppgave\\Repo\\revolt-reality-gap\\models\\SAC\\2026_08_24_10_54_21_task3\\demo_cluster.zip"
path_to_weights = "models/hydro_params_and_time_consts/SAC/2026_09_22_15_20_53_task1/hydro_and_time_consts.zip"
#path_to_weights = "models/eksperiment_14_sept/models/vanilla/SAC/2026_09_14_11_06_08_task0/vanilla.zip"
path_to_cfg = path_to_weights.replace("zip", "yaml")
path_to_cfg_override = "configs/bench/benchmark_everything.yaml"
#path_to_cfg = "configs/benchmark_config.yaml"
# path_to_weights = "checkpoints/SAC/2026_08_03_16_07_28/demo_40000_steps.zip"
# path_to_cfg = "checkpoints/SAC/2026_08_03_16_07_28/demo.yaml"
original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
override_config = EnvCfg.from_yaml(path_to_cfg_override).as_dict()
cfg = original_config | override_config
env = TrajTrackingEnv(
    cfg,
    render_mode="human",
)
env = gym.wrappers.FlattenObservation(env)

# Load trained model
model = SAC.load(os.path.join(Path.cwd(), path_to_weights), device=th.device('cpu'))
feature_extractor = model.actor.features_extractor




# NN Initialization
adaptation_net = Nett(
        mlp_net_size = [32, 32],
        mlp_input_size = 7,
        mlp_output_size = 7,
        cnn_channel_size = [7, 7],
        cnn_kernel_size = [2, 2],
        cnn_stride_size = [1, 1],
        cnn_inn_channel = 7, #Number of history
        latent_space_dim = 10, #Output of this whole module
        history_length = history_length # how many state and action sequences to use
)
criterion = nn.MSELoss()
optimizer = optim.SGD(adaptation_net.parameters(), lr=0.001, momentum=0.9)
optimizer.zero_grad()

 
history = np.zeros((history_length, state_and_action_dim)) #Considering history is uvr, and actions 2x angles, 2x propeller speeds.



# Run episode using trained model and train the adaptation module
obs, info = env.reset()
for _ in range(1000):
    
    #Training Adaptation module
    obs_tensor = th.tensor([obs])
    y_true = feature_extractor.get_enc_prv_info(obs_tensor) #this is the true value the adaptation module needs to predict.

    history = history.astype(np.float32())
    
    #Transpose the history, s.t we have time series on the x-axis, and action-state on the y-axis.
    stacked = np.stack([np.transpose(history, (1, 0))]).astype(np.float32)
    t = th.from_numpy(stacked)
    y_hat = adaptation_net.forward(t)


    loss = criterion(y_hat, y_true)

    # print("pred ", y_hat.detach().numpy()[0])
    # print("true ", y_true.detach().numpy())
    # print("pred ", y_hat.detach().numpy()[0][0], ", true: ", y_true.detach().numpy()[0][0], " loss: ", loss)
    print(history)
    loss.backward()
    optimizer.step()
    action, states = model.predict(obs, deterministic=True)
    
    
    
    obs, reward, terminated, truncated, info = env.step(action)
    uvr = np.take(np.array(info["Est_NU"]), (0, 1, 5)) #this should do the trick
    history[1:, :] = history[0:history_length - 1, :]
    history[0, :] = np.array([*uvr, *action])
    env.render()
    if terminated or truncated:
        print("RESET")
        history = np.zeros((history_length, state_and_action_dim)) #Considering history is uvr, and actions 2x angles, 2x propeller speeds.
        obs, info = env.reset()











                    


