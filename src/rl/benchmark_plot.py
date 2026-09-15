# """
# Load trained weights for SAC and test
# """


import os
import numpy as np
import matplotlib.pyplot as plt
import pickle

parent_folder = "models/benchmark/benchmark_test_5/benchmark/everything"
path_pkl = []

def list_files_walk(start_path='.'):
    for root, dirs, files in os.walk(start_path):
        for file in files:
            s = os.path.join(root, file)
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
    for a in v:
        array = np.concatenate((array, a[0]))
        ax_.hist(a[0], label=a[1])
        #print("size of array / should match amount of episodes ", np.size(a[0]))
    l_ = ax_.legend(loc='upper right')
    bins = np.linspace(np.amin(array), np.amax(array), nbins)
    h = ax.hist(array, alpha=0.95, bins=bins, label=k)
    ax_.set_title(k)
    print(k)



ax.set_title("Benchmarked different configs")
legend = ax.legend(loc='upper right')
plt.show()

