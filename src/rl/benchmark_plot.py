# """
# Load trained weights for SAC and test
# """

# import gymnasium as gym, os
# from stable_baselines3.sac import SAC
# from pathlib import Path
# from src.rl.env import TrajTrackingEnv
# from src.rl.configs import EnvCfg
# import os
# import numpy as np
# import matplotlib.pyplot as plt

# #path_to_weights = "C:\\Users\\Syver\\OneDrive - NTNU\\høst 26\\prosjektoppgave\\Repo\\revolt-reality-gap\\models\\SAC\\2026_08_24_10_54_21_task3\\demo_cluster.zip"
# parent_folder = "models/Experiment_14_sept/"
# path_to_weights_zip = []


# def list_files_walk(start_path='.'):
#     for root, dirs, files in os.walk(start_path):
#         for file in files:
#             s = os.path.join(root, file)
#             if(s[-4:] == ".zip"):
#                 path_to_weights_zip.append(s)


    
# # Add all models to path to weights_zip
# list_files_walk(parent_folder)


# def benchmark_model(path_to_weights):
#     path_to_cfg = path_to_weights.replace(".zip", ".yaml")
#     path_to_benchmark_cfg = "configs/benchmark.yaml"

#     env_cfg_dict = EnvCfg.from_yaml(path_to_cfg).as_dict()
#     benchmark_dict = EnvCfg.from_yaml(path_to_benchmark_cfg).as_dict()
#     env_merged_dict = env_cfg_dict | benchmark_dict #Overriding whatever is specified in the benchmark yaml
        
#     env = TrajTrackingEnv( 
#             env_merged_dict,
#             render_mode="human",
#     )
#     env = gym.wrappers.FlattenObservation(env)
#     model = SAC.load(os.path.join(Path.cwd(), path_to_weights))


#     # Run episode using trained model
#     obs, info = env.reset()
#     reward_list = []
#     for _ in range(100): #number of episodes. 
#         acc_reward = 0
#         for _ in range(1000): #length of each episode
#             action, states = model.predict(obs, deterministic=True)
#             obs, reward, terminated, truncated, info = env.step(action)
#             acc_reward += reward
#             #env.render() 
#             if terminated or truncated:
#                 obs, info = env.reset()
#         reward_list.append(acc_reward)
#         acc_reward = 0
#         env.reset()
#     return np.array(reward_list)


# d = {}
# counter = 1
# for p in path_to_weights_zip: 
#     print("Going through ", counter, " out of ", len(path_to_weights_zip))
#     counter = counter + 1
#     words = p.split('\\')
#     words2 = words[-1].split('.')
#     w = words2[0]    
#     r = benchmark_model(p)
#     if w in d:
#         arr = np.concatenate((d[w], r))
#         d[w] = arr
#     else:
#         d[w] = r



# print(d)



# for k, v in d.items():
#     bins = np.linspace(np.amin(v), np.amax(v), 10)

#     plt.hist(v, bins, alpha=0.5, label=k)
#     plt.legend(loc='upper right')
    
# plt.savefig("benchmark2.png")  
# plt.show()

import pickle
d = {}
with open("geekyfile_adaptive_coriolis_mass.pkl", "rb") as file:
    d = pickle.load(file)
print(d)
