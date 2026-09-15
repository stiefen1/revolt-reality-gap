# """
# Load trained weights for SAC and test
# """


import os
import numpy as np
import matplotlib.pyplot as plt
import pickle

parent_folder = "models/benchmark/"
path_pkl = []

def list_files_walk(start_path='.'):
    for root, dirs, files in os.walk(start_path):
        for file in files:
            s = os.path.join(root, file)
            if(s[-4:] == ".pkl"):
                path_pkl.append(s)
list_files_walk(parent_folder)

d = {}
for p in path_pkl:
    with open(p, "rb") as file:
        t = pickle.load(file)
        d = d | t

print(d)

fig, ax = plt.subplots(figsize=(10, 6))
nbins = 10
for k, v in d.items():
    array = np.array([])
    for a in v:
        array = np.concatenate((array, a[0]))
        print(a[1])
    bins = np.linspace(np.amin(array), np.amax(array), nbins)
    h = ax.hist(array, bins=bins, label=k)
    
    
    
legend = ax.legend(loc='upper right')


plt.show()



# import numpy as np
# import matplotlib.pyplot as plt

# fig, ax = plt.subplots(figsize=(14, 8))

# y = np.random.randint(0, 100, size=50)
# x = np.random.choice(np.arange(len(y)), size=10)

# line, = ax.plot(y, '-', label='line')
# dot, = ax.plot(x, y[x], 'o', label='dot')

# legend = plt.legend(loc='upper right')
# line_legend, dot_legend = legend.get_lines()
# print(legend.get_lines())
# print(legend.get_lines)
# line_legend.set_picker(True)
# line_legend.set_pickradius(10)
# dot_legend.set_picker(True)
# dot_legend.set_pickradius(10)

# graphs = {}
# graphs[line_legend] = line
# graphs[dot_legend] = dot


# def on_pick(event):
#     legend = event.artist
#     isVisible = legend.get_visible()

#     graphs[legend].set_visible(not isVisible)
#     legend.set_visible(not isVisible)

#     fig.canvas.draw()

# plt.connect('pick_event', on_pick)
# plt.show()