import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
import pandas as pd

parent_folder = "logger/logger_12_nov/logger/damping"
path_csv = []
group_similar_models_by_color = False

def list_files_walk(start_path='.'):
    for root, dirs, files in os.walk(start_path):
        for file in files:
            s = os.path.join(root, file)
            if(s[-4:] == ".csv"):
                path_csv.append(s)
list_files_walk(parent_folder)
print(path_csv)

d = {}
for p in path_csv:
    df = pd.read_csv(p)
    d[p] = df


fig, ax = plt.subplots(figsize=(10, 6))
mcolors = ['b', 'r', 'c', 'y', 'k', 'w', 'aliceblue', 'g', 'antiquewhite', 'aqua', 'aquamarine', 'azure', 'beige', 'bisque', 'black', 'blanchedalmond', 'blue', 'blueviolet', 'brown', 'burlywood', 'cadetblue', 'chartreuse', 'chocolate', 'coral', 'cornflowerblue', 'cornsilk', 'crimson', 'cyan', 'darkblue', 'darkcyan', 'darkgoldenrod', 'darkgray', 'darkgreen', 'darkgrey', 'darkkhaki', 'darkmagenta', 'darkolivegreen', 'darkorange', 'darkorchid', 'darkred', 'darksalmon', 'darkseagreen', 'darkslateblue', 'darkslategray', 'darkslategrey', 'darkturquoise', 'darkviolet', 'deeppink', 'deepskyblue', 'dimgray', 'dimgrey', 'dodgerblue', 'firebrick', 'floralwhite', 'forestgreen', 'fuchsia', 'gainsboro', 'ghostwhite', 'gold', 'goldenrod', 'gray', 'green', 'greenyellow', 'grey', 'honeydew', 'hotpink', 'indianred', 'indigo', 'ivory', 'khaki', 'lavender', 'lavenderblush', 'lawngreen', 'lemonchiffon', 'lightblue', 'lightcoral', 'lightcyan', 'lightgoldenrodyellow', 'lightgray', 'lightgreen', 'lightgrey', 'lightpink', 'lightsalmon', 'lightseagreen', 'lightskyblue', 'lightslategray', 'lightslategrey', 'lightsteelblue', 'lightyellow', 'lime', 'limegreen', 'linen', 'magenta', 'maroon', 'mediumaquamarine', 'mediumblue', 'mediumorchid', 'mediumpurple', 'mediumseagreen', 'mediumslateblue', 'mediumspringgreen', 'mediumturquoise', 'mediumvioletred', 'midnightblue', 'mintcream', 'mistyrose', 'moccasin', 'navajowhite', 'navy', 'oldlace', 'olive', 'olivedrab', 'orange', 'orangered', 'orchid', 'palegoldenrod', 'palegreen', 'paleturquoise', 'palevioletred', 'papayawhip', 'peachpuff', 'peru', 'pink', 'plum', 'powderblue', 'purple', 'rebeccapurple', 'red', 'rosybrown', 'royalblue', 'saddlebrown', 'salmon', 'sandybrown', 'seagreen', 'seashell', 'sienna', 'silver', 'skyblue', 'slateblue', 'slategray', 'slategrey', 'snow', 'springgreen', 'steelblue', 'tan', 'teal', 'thistle', 'tomato', 'turquoise', 'violet', 'wheat', 'white', 'whitesmoke', 'yellow', 'yellowgreen']

import re
i = 0
previous_w = ""
i_color = -1
all_models = []
for p in path_csv:
    words = p.split('\\') #local
    # words = re.split(r'/\s', p)
    print(words)
    
    w = words[-2].split('/')[-1]
    if(w != previous_w): 
        i_color += 1
        all_models.append(w)
    previous_w = w
    if(group_similar_models_by_color):
        ax.plot(d[p]["time/total_timesteps"].to_numpy(), d[p]["rollout/ep_rew_mean"].to_numpy(), c=mcolors[i_color])
    else:
        ax.plot(d[p]["time/total_timesteps"].to_numpy(), d[p]["rollout/ep_rew_mean"].to_numpy(), label=str(i))
    print(i, " ", p)
    i += 1

if(group_similar_models_by_color):
    ax.legend(all_models, loc="upper left")
    index=0
    for _ in all_models:
        leg = ax.get_legend()
        leg.legend_handles[index].set_color(mcolors[index])
        index += 1
else:
    fig.legend(loc="upper left")
plt.show()

# print(path_csv)
# # d["rewards"] = d1         #dim = 1
# # d["rel_target"] = d2      #dim = 2
# # d["rel_yaw"] = d3         #dim = 2
# # d["speed_error"] = d4     #dim = 2



# colors = ["r", "g", "b", "c", "m", "y"]
# mcolors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'w', 'aliceblue', 'antiquewhite', 'aqua', 'aquamarine', 'azure', 'beige', 'bisque', 'black', 'blanchedalmond', 'blue', 'blueviolet', 'brown', 'burlywood', 'cadetblue', 'chartreuse', 'chocolate', 'coral', 'cornflowerblue', 'cornsilk', 'crimson', 'cyan', 'darkblue', 'darkcyan', 'darkgoldenrod', 'darkgray', 'darkgreen', 'darkgrey', 'darkkhaki', 'darkmagenta', 'darkolivegreen', 'darkorange', 'darkorchid', 'darkred', 'darksalmon', 'darkseagreen', 'darkslateblue', 'darkslategray', 'darkslategrey', 'darkturquoise', 'darkviolet', 'deeppink', 'deepskyblue', 'dimgray', 'dimgrey', 'dodgerblue', 'firebrick', 'floralwhite', 'forestgreen', 'fuchsia', 'gainsboro', 'ghostwhite', 'gold', 'goldenrod', 'gray', 'green', 'greenyellow', 'grey', 'honeydew', 'hotpink', 'indianred', 'indigo', 'ivory', 'khaki', 'lavender', 'lavenderblush', 'lawngreen', 'lemonchiffon', 'lightblue', 'lightcoral', 'lightcyan', 'lightgoldenrodyellow', 'lightgray', 'lightgreen', 'lightgrey', 'lightpink', 'lightsalmon', 'lightseagreen', 'lightskyblue', 'lightslategray', 'lightslategrey', 'lightsteelblue', 'lightyellow', 'lime', 'limegreen', 'linen', 'magenta', 'maroon', 'mediumaquamarine', 'mediumblue', 'mediumorchid', 'mediumpurple', 'mediumseagreen', 'mediumslateblue', 'mediumspringgreen', 'mediumturquoise', 'mediumvioletred', 'midnightblue', 'mintcream', 'mistyrose', 'moccasin', 'navajowhite', 'navy', 'oldlace', 'olive', 'olivedrab', 'orange', 'orangered', 'orchid', 'palegoldenrod', 'palegreen', 'paleturquoise', 'palevioletred', 'papayawhip', 'peachpuff', 'peru', 'pink', 'plum', 'powderblue', 'purple', 'rebeccapurple', 'red', 'rosybrown', 'royalblue', 'saddlebrown', 'salmon', 'sandybrown', 'seagreen', 'seashell', 'sienna', 'silver', 'skyblue', 'slateblue', 'slategray', 'slategrey', 'snow', 'springgreen', 'steelblue', 'tan', 'teal', 'thistle', 'tomato', 'turquoise', 'violet', 'wheat', 'white', 'whitesmoke', 'yellow', 'yellowgreen']

# index = 0

# fig, ax = plt.subplots()
# fig.suptitle("Reward over time")
# fig2, ax2 = plt.subplots(ncols=2, nrows=1)
# fig2.suptitle('Relative target 1, and 2')
# ax2[1].set_title('y')
# ax2[0].set_title('x')
# fig3, ax3 = plt.subplots(ncols=2, nrows=1)
# fig3.suptitle('Relative speed error 1, and 2')
# ax3[0].set_title('x')
# ax3[1].set_title('y')



# for k, v in d.items():

#     reward_values = []
#     rel_target_x_values = []
#     rel_target_y_values = []
#     rel_yaw = []
#     rel_speed_x_values = []
#     rel_speed_y_values = []
#     fig_, ax_ = plt.subplots(ncols=2, nrows=2)
#     fig_.suptitle("Different models for " + k)
#     index2 = 0
#     for task, j in v.items():
#         for metric, episodes in j.items():
#             #ax.plot(rewards["rewards"])
#             if(metric == "rewards"):
#                 for e, value in episodes.items():
#                     reward_values.append(value)
#                     ax_[0,0].semilogy(np.cumsum(np.array(value)), c=mcolors[index2])
#             if(metric == "rel_target"):
#                 for e, value in episodes.items():
#                     array_x = []
#                     array_y = []
#                     for xy in value:
#                         array_x.append(xy[0])
#                         array_y.append(xy[1])
#                     rel_target_x_values.append(array_x)
#                     rel_target_y_values.append(array_y)
                    
#             if(metric == "speed_error"):
#                 for e, value in episodes.items():
#                     array_x = []
#                     array_y = []
#                     for xy in value:
#                         array_x.append(xy[0])
#                         array_y.append(xy[1])
#                     rel_speed_x_values.append(array_x)
#                     rel_speed_y_values.append(array_y)
#         index2 += 1
#     #Accumulated IAE
#     reward_values = np.array(reward_values)
    
#     rel_target_y_values = np.absolute(np.array(rel_target_y_values))
#     rel_yaw = np.array(rel_yaw) #TODO
#     rel_speed_x_values = np.absolute(np.array(rel_speed_x_values))
#     rel_speed_y_values = np.absolute(np.array(rel_speed_y_values))
    
    
#     #Cumsum => accumulated
#     reward_values = [np.cumsum(np.absolute(np.array(r))) for r in reward_values]
#     rel_target_x_values = [np.cumsum(np.absolute(np.array(r))) for r in rel_target_x_values]
#     rel_target_y_values = [np.cumsum(np.absolute(np.array(r))) for r in rel_target_y_values]
#     rel_yaw = [np.cumsum(np.absolute(np.array(r))) for r in rel_yaw]
#     rel_speed_x_values = [np.cumsum(np.absolute(np.array(r))) for r in rel_speed_x_values]
#     rel_speed_y_values = [np.cumsum(np.absolute(np.array(r))) for r in rel_speed_y_values]


#     # for r in reward_values:
#     #     ax.plot(r, c=colors[index], alpha=0.3)
    
#     for x in rel_target_x_values:
#         ax2[0].semilogy(x, c=colors[index])
    
#     for y in rel_target_y_values:
#         ax2[1].semilogy(y, c=colors[index])

#     for x in rel_speed_x_values:
#         ax3[0].semilogy(x, c=colors[index])

#     for y in rel_speed_y_values:
#         ax3[1].semilogy(y, c=colors[index])

#     reward_values = np.array(reward_values)
#     ax.plot(np.mean(reward_values, axis=0), c=colors[index])
#     # ax.plot(np.quantile(reward_values, 0.9, axis=0), c=colors[index])
#     # ax.plot(np.quantile(reward_values, 0.1, axis=0), c=colors[index])
#     ax.fill_between(np.arange(np.size(reward_values, axis=1)), 
#                     np.quantile(reward_values, 0.3, axis=0),
#                     np.quantile(reward_values, 0.7, axis=0), color=colors[index], alpha=0.1)
#     # a=sns(x=np.arange(np.size(reward_values[0, :])), y=np.mean(reward_values, axis=0), label = 'Mean')
#     # b=sns(x=np.arange(np.size(reward_values[0, :])), y=np.percentile(reward_values, 0.9, axis=0), label='Confidence', color='r')
#     # c=sns(x=np.arange(np.size(reward_values[0, :])), y=np.percentile(reward_values, 0.1, axis=0), label='Confidence', color='r')
#     # line = c.get_lines()
#     # ax4.fill_between(line[0].get_xdata(), line[1].get_ydata(), line[2].get_ydata(), color='blue', alpha=.5)
#     index += 1
    
# index = 0
# ax.legend(list(d.keys()))
# ax2[0].legend(list(d.keys()))
# ax3[0].legend(list(d.keys()))
# for _ in list(d.keys()):
#     leg = ax.get_legend()
#     leg.legend_handles[index].set_color(colors[index])
#     leg = ax2[0].get_legend()
#     leg.legend_handles[index].set_color(colors[index])
#     leg = ax3[0].get_legend()
#     leg.legend_handles[index].set_color(colors[index])
#     index += 1
# fig.savefig("figures/benchmarked_time_series/Reward over time for different models.svg")
# plt.show()
