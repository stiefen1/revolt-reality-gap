import pickle
import matplotlib.pyplot as plt
import os
import numpy as np

parent_folder = "logger/phase_2_loss/experiment_5/"
path_pkl = []
# path_pkl = ["benchmark/23_sept/everything.pkl"]

def list_files_walk(start_path='.'):
    for root, dirs, files in os.walk(start_path):
        for file in files:
            s = os.path.join(root, file)
            if(s[-4:] == ".pkl"):
                path_pkl.append(s)
list_files_walk(parent_folder)


fig_mse, ax_mse = plt.subplots()
fig_cos, ax_cos = plt.subplots()
fig_l1, ax_l1 = plt.subplots()
fig_mse.suptitle("MSE Loss")
fig_cos.suptitle("Cos Loss")
fig_l1.suptitle("L1 Loss")
i = 0
def moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

for p in path_pkl:
    word = p.split("\\")
    #print(word[-1][-9:-7])
    with open(p, 'rb') as file:
        loss = pickle.load(file)
    if(word[-1][-9:-6] == "cos"):
        ax_cos.plot(moving_average(loss, 3), label=str(i))
    if(word[-1][-9:-6] == "mse"):
        ax_mse.plot(moving_average(loss, 3), label=str(i))
    if(word[-1][-8:-6] == "l1"):
        ax_l1.plot(moving_average(loss, 3), label=str(i))
    print(i, " ", p)
    i+=1
# ax_mse.savefig("figures/phase_2_loss.png")
fig_mse.legend()
fig_cos.legend()
fig_l1.legend()
fig_mse.savefig("figures/phase_2_mse_loss.png")
fig_l1.savefig("figures/phase_2_l1_loss.png")
fig_cos.savefig("figures/phase_2_cos_loss.png")
plt.show()

