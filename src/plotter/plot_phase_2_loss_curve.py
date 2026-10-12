import pickle
import matplotlib.pyplot as plt
import os


parent_folder = "logger/phase_2_loss/short_session/"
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
i = 0
for p in path_pkl:
    word = p.split("\\")
    with open(p, 'rb') as file:
        loss = pickle.load(file)
    if(word[-1][-9:-6] == "cos"):
        ax_cos.plot(loss, label=str(i))
    if(word[-1][-9:-6] == "mse"):
        ax_mse.plot(loss, label=str(i))
    print(i, " ", p)
    i+=1
# ax_mse.savefig("figures/phase_2_loss.png")
fig_mse.legend()
fig_cos.legend()
fig_mse.savefig("figures/phase_2_mse_loss.png")
fig_cos.savefig("figures/phase_2_cos_loss.png")
plt.show()

