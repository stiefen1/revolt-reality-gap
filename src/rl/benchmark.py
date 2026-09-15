"""
Load trained weights for SAC and test
"""

import gymnasium as gym, os
from stable_baselines3.sac import SAC
from pathlib import Path
from src.rl.env import TrajTrackingEnv
from src.rl.configs import EnvCfg
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle

#Hyper - params
parent_folder = "models/Experiment_14_sept/"
word_of_interest = "adaptive_coriolis_mass"
path_to_benchmark_cfg = "configs/benchmark.yaml"

path_to_weights_zip = []

def list_files_walk(start_path='.'):
    for root, dirs, files in os.walk(start_path):
        for file in files:
            s = os.path.join(root, file)
            if(s[-4:] == ".zip"):
                path_to_weights_zip.append(s)


    
# Add all models to path to weights_zip
list_files_walk(parent_folder)


def benchmark_model(path_to_weights):
    path_to_cfg = path_to_weights.replace(".zip", ".yaml")
    
    env_cfg_dict = EnvCfg.from_yaml(path_to_cfg).as_dict()
    benchmark_dict = EnvCfg.from_yaml(path_to_benchmark_cfg).as_dict()
    env_merged_dict = env_cfg_dict | benchmark_dict #Overriding whatever is specified in the benchmark yaml
        
    env = TrajTrackingEnv( 
            env_merged_dict,
            render_mode="human",
    )
    env = gym.wrappers.FlattenObservation(env)
    model = SAC.load(os.path.join(Path.cwd(), path_to_weights))


    # Run episode using trained model
    obs, info = env.reset()
    reward_list = []
    for _ in range(10): #number of episodes. 
        acc_reward = 0
        for _ in range(10): #length of each episode
            action, states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            acc_reward += reward
            #env.render() 
            if terminated or truncated:
                obs, info = env.reset()
        reward_list.append(acc_reward)
        acc_reward = 0
        env.reset()
    return np.array(reward_list)


d = {}
counter = 1
for p in path_to_weights_zip: 
    #print("Going through ", counter, " out of ", len(path_to_weights_zip))
    counter = counter + 1
    words = p.split('\\')
    words2 = words[-1].split('.')
    w = words2[0]
    #adaptive_coriolis_mass, adaptive_coriolis_extended, adaptive_damping, adaptive_damping_extended, vanilla, vanilla_extended
    
    if(w != word_of_interest): continue
    r = benchmark_model(p)
    if w in d:
        d[w].append((r, words[-2]))
        break
    else:
        d[w] = [(r, words[-2])]
    

print(d)
try:
    geeky_file = open('models/benchmark/benchmarked_' + word_of_interest + '.pkl', 'wb')
    pickle.dump(d, geeky_file)
    geeky_file.close()

except:
    print("Something went wrong")





    
