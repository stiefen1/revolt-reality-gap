"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
import torch as th
from stable_baselines3.sac import SAC
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg
import numpy as np
from src.PHASE2.fifo import Fifo
import pickle
from src.PHASE2.adaptation_module import Nett
from src.PHASE2.scale import scale
import matplotlib.pyplot as plt
import torch.nn as nn

path_to_weights = "models/wind/SAC/2026_11_13_11_23_25_task0/wind.zip"
adaptation_model_path = "models/wind/SAC/2026_11_13_11_23_25_task0/wind/phase2models/huston/checkpoint_3.th"
# path_to_weights = "models/damping/damping/SAC/2026_11_05_12_49_44_task1/damping.zip"
# adaptation_model_path = "models/damping/damping/SAC/2026_11_05_12_49_44_task1/damping/phase2models/71/checkpoint_23.th"

path_to_cfg = path_to_weights.replace("zip", "yaml")
original_config = EnvCfg.from_yaml(path_to_cfg).as_dict()
cfg = original_config
cfg["odm"]["seed"] = 504
cfg["max_steps"] = 1000
cfg["odm"]["vessel"]["target_speed"]["min"] = 0.2
print(cfg["odm"]["vessel"]["target_speed"]["min"])

#Turn of wind and current:
print(cfg["odm"]["wind"])

env = TrajTrackingEnv(
    cfg,
    render_mode="human",
)
env = gym.wrappers.FlattenObservation(env)
model = SAC.load(os.path.join(Path.cwd(), path_to_weights), device=th.device('cpu'))
extractor = model.actor.features_extractor
obs, info = env.reset()
# history = Fifo(width=5, height=50) #u, v, r, + thrust forward, sideways

mhistory_length = 50
history_width = 7
kernel_size = [(7, 5)]   #CNN structure
stride_size = [(7, 5)]
cnn_channel_size = [32]
mlp_net_size = [64, 64]     #MLP structure
cnn_inn_channel = 1             #For 2d is this always 1
latent_space_dim = 1   



adaptation_net1 = Nett(
        cnn_kernel_size = kernel_size,
        cnn_stride_size = stride_size,
        cnn_inn_channel = cnn_inn_channel,
        mlp_net_size=mlp_net_size,
        cnn_channel_size=cnn_channel_size,
        latent_space_dim = latent_space_dim, #Output of this whole module
        history_length = mhistory_length, # how many state and action sequences to use
        history_width = history_width,
)
adaptation_net1.load_state_dict(th.load(adaptation_model_path))
adaptation_net1.eval()

y = []
y_hat = []
looser = []
m = pickle.load(open("src/PHASE2/min_max.pkl", "rb"))
[min, max] = m
criterion = nn.MSELoss()
history = Fifo(10, 50)

for i in range(5000):
        
    action, states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    angles = np.take(info["True_states"], [12, 13])
    thruster_speeds = np.take(info["True_states"], [15, 16]) #TODO Be aware that we uses tru states for thrust and angles
    rel_current = np.array(info["Current"].uv0(info["Est_ETA"][5])) - info["Est_NU"][0:2] #TODO, be aware that we uses estimated uvr to get current.

    
    history.add(np.hstack([np.take(info["True_states"], [6, 7, 11]).copy(), np.take(info["Raw_Meas"], [3, 4, 5]).copy(),  np.dot(thruster_speeds, np.cos(angles)), np.dot(thruster_speeds, np.sin(angles)), *rel_current]))
    h = np.stack([[np.flipud(history.get()).T]])
    # h = np.stack([[history.get().T]])
    h, _, _ = scale(h, min, max)
    h = np.take(h, [3, 4, 5, 6, 7, 8, 9], axis=2)

    # print("shape of h", h.shape)
    # print(h[:, :10])
    # print("shape of h", h.shape)
    obs_tensor = th.tensor(np.array([obs]))
    label = extractor.get_enc_prv_info(obs_tensor).detach().numpy().copy()
    output = adaptation_net1(th.tensor(h, dtype=th.float32))
    loss = criterion(output, extractor.get_enc_prv_info(obs_tensor))
    # print("Output", output.detach().numpy())
    # print("True", label)
    y_hat.append(output.detach().numpy())
    y.append(label)
    looser.append(loss.item())
    # env.render()

    
    if terminated or truncated:
        obs, info = env.reset()
        history = Fifo(width=10, height=50)

y = np.array(y)
y_hat = np.array(y_hat)
fig, ax = plt.subplots()
fig.suptitle("Latent space dim=1, True vs Pred")
print("shape of y", y.shape)

def moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

# ax.plot(moving_average(y[:, 0, 0], n=100), label="True", c="r")
# ax.plot(moving_average(y_hat[:, 0, 0], n=100), label="Pred", c="r", linestyle="dashed")

# ax.plot(moving_average(y[:, 0, 1], n=100), label="True", c="b")
# ax.plot(moving_average(y_hat[:, 0, 1], n=100), label="Pred", c="b", linestyle="dashed")

# for i in range(latent_space_dim)
ax.plot(y[:, 0, 0], label="True", c="r")
ax.plot(y_hat[:, 0, 0], label="Pred", c="b", linestyle="dashed")

# ax.plot(y[:, 0, 1], label="True", c="b")
# ax.plot(y_hat[:, 0, 1], label="Pred", c="b", linestyle="dashed")

ax.legend()

# fig1, ax1 = plt.subplots()
# ax1.hist(y, bins=10, color="red", alpha=0.5,  label="True")
# ax1.hist(y_hat, bins=10, color="green", alpha=0.5, label="Pred")
fig2, ax2 = plt.subplots()
print("Mean looser", np.mean(looser))
ax2.plot(looser)

plt.show()



