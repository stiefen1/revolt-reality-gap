# """
# Load trained weights for SAC and test
# """


import os
import numpy as np
import matplotlib.pyplot as plt
import pickle

parent_folder = "models/benchmark/benchmark_test_6/benchmark/vessel_params"
path_pkl = []

def list_files_walk(start_path='.'):
    for root, dirs, files in os.walk(start_path):
        for file in files:
            s = os.path.join(root, file)
            if(s[-12:-4]=="extended"):continue #skip the extended ones
            if(s[-4:] == ".pkl"):
                path_pkl.append(s)
list_files_walk(parent_folder)
print(path_pkl)
d = {}
for p in path_pkl:
    with open(p, "rb") as file:
        t = pickle.load(file)
        d = d | t



fig, ax = plt.subplots(figsize=(10, 6))
nbins = 20

for k, v in d.items():
    array = np.array([])
    fig_, ax_ = plt.subplots(figsize=(10, 6))
    sub_array = []
    sub_legends = []
    for a in v:
        array = np.concatenate((array, a[0]))
        sub_array.append(a[0])
        sub_legends.append(a[1])
    ax_.hist(sub_array, bins=np.linspace(0, 4000, nbins), histtype='bar', label=sub_legends, stacked=True, ec=(0,0,0))
        #print("size of array / should match amount of episodes ", np.size(a[0]))
    l_ = ax_.legend(loc='upper left')
    bins = np.linspace(np.amin(array), np.amax(array), nbins)
    h = ax.hist(array, histtype='step', alpha=0.8, bins=bins, label=k, fill=True)
    ax_.set_title(k)
    fig_.savefig("figures/benchmarked_vesselparams/Different hyperparams for " + k + ".svg")
    
    



ax.set_title("Benchmarked different configs")
legend = ax.legend(loc='upper right')
fig.savefig("figures/benchmarked_vesselparams/comparing_models_wo_extended.svg")
plt.show()

